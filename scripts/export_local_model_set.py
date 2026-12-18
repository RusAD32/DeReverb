"""Reproduce the four FP32 streaming networks and the room-fit weights.

Requires the sibling FastEnhancerTraining research tree, PyTorch, ONNX and the
private checkpoints. Each exporter gets its own process because the original
experiments have different modules with the same names.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import warnings

import onnx
import torch
from torch import nn

PLUGIN = Path(__file__).resolve().parents[1]
TRAINING = PLUGIN.parent / 'FastEnhancerTraining'
SLOTS = {
    'a': ('compact_fast_20261217', 'mcrsn_compact_130000'),
    'b': ('mel_wide_lookahead_20261203', 'mcrsn_wide_120000'),
    'c': ('mel_wide_lookahead_20261203', 'mcrsn_wide_alt_115000'),
    'd': ('large_dense_20261214', 'mcrsn_large_joint_75000'),
    'filters': ('large_filter_20261217', None),
}


class LookaheadStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, frame, unit, log, global_h, band_h1, band_h2,
                pending_frame, pending_fine, pending_band):
        from lookahead import fuse
        history = frame.new_zeros((1, self.net.config.taps - 1, self.net.bins, 2))
        state = (unit, log, global_h, band_h1, band_h2, history)
        fine, band, following = self.net.encode_lookahead(frame, state)
        context = fuse(self.net, pending_band[:, :1], band)
        spectrum = self.net._decode(pending_fine[:, :1], context,
                                    torch.cat((history, pending_frame[:, :1]), dim=1), None)
        pending = tuple(torch.cat((lag[:, 1:], current), dim=1) for lag, current in
                        ((pending_frame, frame), (pending_fine, fine), (pending_band, band)))
        return (spectrum, *following[:5], *pending)


def wide(slot):
    from train_lookahead import construct, HOPS
    run, step = {
        'b': ('mel-long-context-20261205/mel_envelope_120k', 120000),
        'c': ('wide-objectives-20261212/extension/mel_wide_width_balance_125k', 115000)
    }[slot]
    path = TRAINING / 'runs' / run / 'checkpoints' / f'step-{step:06d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    spec = next(arm for arm in saved['recipe']['arms'] if arm['name'] == saved['arm'])
    if saved['step'] != step or HOPS != 8:
        raise ValueError(f'Unexpected checkpoint at {path}')
    net, _ = construct({**spec, 'initialization': 'fresh_identity'}, 'cpu')
    net.load_state_dict(saved['model'], strict=True)
    net.eval().requires_grad_(False)
    return LookaheadStep(net), (torch.zeros(1, 1, net.bins, 2), *net.initial_state()[:5],
                                torch.zeros(1, HOPS, net.bins, 2),
                                torch.zeros(1, HOPS, net.bins, net.config.fine),
                                torch.zeros(1, HOPS, net.config.bands, net.config.hidden))


def compact():
    from dataclasses import replace
    from preview_net import Step2, preview, example
    path = TRAINING / 'runs/compact-fast-20261217/stable/checkpoints/step-015000.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    net = preview(width=24, rank=4)
    net.load_state_dict(saved['models']['long'], strict=True)
    net.config = replace(net.config, taps=1)
    return Step2(net), example(net)


def filters(directory):
    from profile_native import heads_of, pack
    keys = ['phase2/5000/broad', 'phase3/5000/continue_fit', 'phase4/4274/long_fit']
    heads, _ = heads_of(keys)
    for i, (key, name) in enumerate(zip(keys, ['broad', 'delay', 'adaptive']), 2):
        kind, weights = pack(heads[key])
        assert kind == i
        weights.astype('<f4').tofile(directory / f'room_{name}.bin')


@torch.inference_mode()
def export(slot, directory):
    experiment, name = SLOTS[slot]
    sys.path.insert(0, str(TRAINING / 'experiments' / experiment))
    if slot == 'filters':
        return filters(directory)
    path = directory / f'{name}.onnx'
    if slot == 'd':
        import stream_check as s
        assert s.LOOK == 160 and s.decoder.DS == (1, 2, 4, 8, 16, 32, 17)
        s.audit('joint', 75000)
        s.export(s.load_net('joint', 75000, 'cpu'), True, graph_path=path)
        # The exporter leaves the singleton axes of the estimate symbolic.
        model = onnx.load(path)
        model.graph.output[0].type.CopyFrom(model.graph.input[0].type)
        onnx.save(model, path)
    else:
        wrapper, example = compact() if slot == 'a' else wide(slot)
        slots = range(len(example) - 1)
        torch.onnx.export(wrapper.eval(), example, str(path), opset_version=17, dynamo=False,
                          input_names=['spectrum', *(f'cache_{i}' for i in slots)],
                          output_names=['estimate', *(f'next_{i}' for i in slots)])
    onnx.checker.check_model(path)
    print(path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--slots', default='all', choices=['all', 'abc', *SLOTS])
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.slots in SLOTS:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', torch.jit.TracerWarning)
            export(args.slots, args.directory.resolve())
    else:
        for selected in (SLOTS if args.slots == 'all' else 'abc'):
            subprocess.run([sys.executable, __file__, args.directory, '--slots', selected], check=True)
