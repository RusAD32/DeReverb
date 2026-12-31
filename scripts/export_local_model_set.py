"""Reproduce the four FP32 streaming networks and the room-fit weights.

Requires the sibling FastEnhancerTraining research tree, PyTorch, ONNX and the
private checkpoints. Each exporter gets its own process because the original
experiments have different modules with the same names.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import MethodType
import subprocess
import sys
import warnings

# scripts/coverage.py must not shadow the package imported by numba.
if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)

import onnx
import torch
from torch import nn

PLUGIN = Path(__file__).resolve().parents[1]
TRAINING = PLUGIN.parent / 'FastEnhancerTraining'
SLOTS = {
    'a': ('compact_fast_20261217', 'mcrsn_compact_140000'),
    'b': ('quality_grid_20261230', 'mcrsn_wide_127500'),
    'c': ('quality_grid_20261230', 'mcrsn_wide_alt_122500'),
    'd': ('large_room_high_20261231', 'mcrsn_large_rir_77500'),
    'filters': ('large_filter_20261217', None),
}
RUN = TRAINING / 'runs'
GRID = json.loads((TRAINING / 'research/rir-spacing-20261230/grids.json').read_text())['room_high']
CHECKPOINTS = {
    'a': RUN / 'fast-grid-20261231/checkpoints/step-140000.pt',
    'b': RUN / 'quality-grid-20261230/quality_a/step-127500.pt',
    'c': RUN / 'quality-grid-20261230/quality_b/step-122500.pt',
    'd': RUN / 'large-room-high-20261231/room_high/validated-077500.pt',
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
    import grid_net
    from lookahead import HOPS
    net = grid_net.checkpoint(CHECKPOINTS[slot])
    assert HOPS == 8 and net.band_centers_hz == GRID
    assert net.config.hidden == (128 if slot == 'b' else 144)
    return LookaheadStep(net), (torch.zeros(1, 1, net.bins, 2), *net.initial_state()[:5],
                                torch.zeros(1, HOPS, net.bins, 2),
                                torch.zeros(1, HOPS, net.bins, net.config.fine),
                                torch.zeros(1, HOPS, net.config.bands, net.config.hidden))


def compact():
    from dataclasses import replace
    from preview_net import Step2, preview, example
    sys.path.insert(0, str(TRAINING / 'experiments/quality_grid_20261230'))
    import grid_net
    saved = torch.load(CHECKPOINTS['a'], map_location='cpu', weights_only=False)
    assert saved['step'] == 140000 and saved['plan']['centers_hz'] == GRID
    net = preview(width=24, rank=4)
    grid_net.remap(net, GRID, False)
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
    for arm in ('quality_a', 'quality_b'):
        source = RUN / 'quality-raif-20261231' / arm / 'extend_filter'
        data = (source / 'room_delay-10000.bin').read_bytes()
        assert hashlib.sha256(data).hexdigest() == json.loads((source / 'validation-10000.json').read_text())['head']
        (directory / f'room_delay_{arm}.bin').write_bytes(data)


def center_history(decoder, dilations, preview):
    """Encode the response to a zero-padded input as zeros in each delay ring.

    With 94 hops of preview, 66 frames of zero projected features precede
    frame zero. Deeper layers see the preceding layers' nonzero bias responses
    during that prefix. Startup and seeks must agree with the batch decoder.
    """
    silu = torch.nn.functional.silu
    padding = 2 * sum(dilations) - preview
    rest = torch.zeros(decoder.width)
    for j, (layer, dilation) in enumerate(zip(decoder.time, dilations)):
        padding -= 2 * dilation
        if padding <= 0:
            break
        rest = rest + silu(layer(rest.repeat(3)))
        decoder.register_buffer(f'prefix_{j}', rest)

    def advance(self, band, history):
        h = silu(self.project(band))
        store = [h]
        for j, layer in enumerate(self.time):
            mid, left = history[2*j:2*j+2]
            offset = getattr(self, f'prefix_{j-1}', None)
            if offset is not None:
                mid, left = mid + offset, left + offset
            h = mid + silu(layer(torch.cat([left, mid, h], -1)))
            if j < len(self.time) - 1:
                offset = getattr(self, f'prefix_{j}', None)
                store.append(h if offset is None else h - offset)
        return h, store
    decoder.advance = MethodType(advance, decoder)


@torch.inference_mode()
def export(slot, directory):
    experiment, name = SLOTS[slot]
    sys.path.insert(0, str(TRAINING / 'experiments' / experiment))
    if slot == 'filters':
        return filters(directory)
    path = directory / f'{name}.onnx'
    if slot == 'd':
        import room_high
        import stream_check as s
        net = room_high.checkpoint(CHECKPOINTS[slot])
        assert net.band_centers_hz == GRID and net.contract()['context_offsets_hops'] == [-192,-64,8,40,94]
        assert s.decoder.DS == (1, 2, 4, 8, 16, 32, 17)
        center_history(net.context_decoder, s.decoder.DS, 94)
        s.export(net, True, graph_path=path)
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
