"""Export the three 48 kHz checkpoints used in the local DeReverb build."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from types import MethodType

import onnx
import torch
from torch import nn
from torch.nn import functional as F


PLUGIN = Path(__file__).resolve().parents[1]
TRAINING = PLUGIN.parent / 'FastEnhancerTraining'
CHECKPOINTS = {
    'a': ('mel-activity-lr-20261127/winner/mel_95k_winner', 5000, 'mcrsn_compact_110000'),
    'b': ('mel-long-context-20261205/mel_envelope_120k', 120000, 'mcrsn_wide_120000'),
    'c': ('tcn-paired-rooms-20261201/tcn_pair_local', 5000, 'tcn_paired_room'),
}

sys.path.insert(0, str(TRAINING / 'experiments/mel_wide_lookahead_20261203'))
from train_lookahead import construct, factored_decode, HOPS, mel
from lookahead import fuse
from tcn_model import TCNConfig
from tcn_complex_mask_20261107 import ComplexMaskTCN


class CausalStep(nn.Module):
    def __init__(self, model, compact=False):
        super().__init__()
        self.net = model
        self.compact = compact

    def forward(self, frame, *state):
        if self.compact:
            state = (*state, frame[:, :0])
        spectrum, following = self.net.spectrum(frame, state)
        return (spectrum, *(following[:5] if self.compact else following))


class LookaheadStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, frame, unit, log, global_h, band_h1, band_h2,
                pending_frame, pending_fine, pending_band):
        history = frame.new_zeros((1, self.net.config.taps - 1, self.net.bins, 2))
        state = (unit, log, global_h, band_h1, band_h2, history)
        fine, band, following = self.net.encode_lookahead(frame, state)
        context = fuse(self.net, pending_band[:, :1], band)
        spectrum = self.net._decode(pending_fine[:, :1], context,
                                    torch.cat((history, pending_frame[:, :1]), dim=1), None)
        pending = tuple(torch.cat((lag[:, 1:], current), dim=1) for lag, current in
                        ((pending_frame, frame), (pending_fine, fine), (pending_band, band)))
        return (spectrum, *following[:5], *pending)


def load_model(slot):
    run, step, name = CHECKPOINTS[slot]
    path = TRAINING / 'runs' / run / 'checkpoints' / f'step-{step:06d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    spec = next(arm for arm in saved['recipe']['arms'] if arm['name'] == saved['arm'])
    spec = {**spec, 'initialization': 'fresh_identity'}
    if saved['step'] != step:
        raise ValueError(f'Unexpected checkpoint at {path}')
    if slot == 'a':
        net, _ = mel.mel_training.construct(spec, 'cpu')
        net._decode = MethodType(factored_decode, net)
    elif slot == 'b':
        net, _ = construct(spec, 'cpu')
    else:
        config = {**spec['config'], 'dilations': tuple(spec['config']['dilations'])}
        net = ComplexMaskTCN(TCNConfig(**config), complex_inputs=True, max_gain=4.)
    net.load_state_dict(saved['model'], strict=True)
    return net.eval().requires_grad_(False), name


def export(slot, directory):
    net, name = load_model(slot)
    if slot == 'a':
        net.config = replace(net.config, taps=1)
        wrapper = CausalStep(net, compact=True)
        example = (torch.zeros(1, 1, net.bins, 2), *net.initial_state()[:5])
    elif slot == 'b':
        wrapper = LookaheadStep(net)
        example = (torch.zeros(1, 1, net.bins, 2), *net.initial_state()[:5],
                   torch.zeros(1, HOPS, net.bins, 2),
                   torch.zeros(1, HOPS, net.bins, net.config.fine),
                   torch.zeros(1, HOPS, net.config.bands, net.config.hidden))
    else:
        wrapper = CausalStep(net)
        example = (torch.zeros(1, net.config.fft_size // 2 + 1, 1, 2), *net.initial_state(1))
    path = directory / f'{name}.onnx'
    slots = range(len(example) - 1)
    torch.onnx.export(wrapper.eval(), example, str(path), opset_version=17, dynamo=False,
                      input_names=['spectrum', *(f'cache_{i}' for i in slots)],
                      output_names=['estimate', *(f'next_{i}' for i in slots)])
    onnx.checker.check_model(path)
    print(path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--slots', default='abc', choices=('abc', 'a', 'b', 'c'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.directory.mkdir(parents=True, exist_ok=True)
    for selected in args.slots:
        with torch.inference_mode():
            export(selected, args.directory)
