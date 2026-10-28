"""One global STFT clock, exact emitted regions, and bounded raw-audio lookahead."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

SAMPLE_RATE = 48000
FFT_SIZE = 2048
HOP = 512
BINS = FFT_SIZE // 2 + 1
ANALYSIS_PREFIX_FRAMES = FFT_SIZE // (2*HOP)


@dataclass(frozen=True)
class ChunkLayout:
    past_frames: int = 56
    output_frames: int = 24
    lookahead_frames: int = 12

    def __post_init__(self):
        if self.past_frames < 0 or self.output_frames < 1 or self.lookahead_frames < 4:
            raise ValueError('Nonnegative past, positive output and at least four raw lookahead hops required')

    @property
    def frames(self):
        # Last analysis frame must fit within the available raw lookahead.
        return self.past_frames + self.output_frames + self.lookahead_frames - FFT_SIZE // (2*HOP) + 1

    @property
    def output_samples(self):
        return self.output_frames * HOP

    @property
    def input_samples(self):
        return FFT_SIZE // 2 + (self.past_frames+self.output_frames+self.lookahead_frames)*HOP

    @property
    def first_needed(self):
        return max(0, self.past_frames - FFT_SIZE // (2*HOP) - 1)

    @property
    def last_needed(self):
        return min(self.frames, self.past_frames+self.output_frames+FFT_SIZE//(2*HOP)+1)

    def contract(self):
        return {'past_frames': self.past_frames, 'output_frames': self.output_frames,
                'lookahead_frames': self.lookahead_frames, 'sample_rate': SAMPLE_RATE,
                'fft_size': FFT_SIZE, 'hop': HOP,
                'nominal_buffering_seconds': (self.output_frames+self.lookahead_frames)*HOP/SAMPLE_RATE,
                'padding': 'constant-zero on recording boundaries; no reflection at internal chunk boundaries'}


class ChunkFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(FFT_SIZE), persistent=False)

    def analyze_window(self, raw: torch.Tensor, layout: ChunkLayout):
        """raw contains half an FFT before the first context-frame center."""
        if raw.ndim != 2 or raw.shape[-1] != layout.input_samples:
            raise ValueError('Expected [batch, layout.input_samples] raw window')
        with torch.autocast(device_type=raw.device.type, enabled=False):
            spec = torch.stft(raw.float(), FFT_SIZE, hop_length=HOP,
                              window=self.window.float(), center=False, return_complex=True)
        return torch.view_as_real(spec).permute(0, 2, 1, 3).flatten(-2).contiguous()

    def analyze_recording(self, wave: torch.Tensor, layout: ChunkLayout):
        if wave.ndim != 2:
            raise ValueError('Expected mono [batch, samples] recording')
        tail = (layout.output_frames+layout.lookahead_frames+4)*HOP
        with torch.autocast(device_type=wave.device.type, enabled=False):
            # Include negative-center boundary frames whose Hann support reaches
            # the recording. They are needed for exact startup overlap-add.
            padded = F.pad(wave.float(), (FFT_SIZE, tail+FFT_SIZE//2))
            spec = torch.stft(padded, FFT_SIZE, hop_length=HOP,
                              window=self.window.float(), center=False, return_complex=True)
        return torch.view_as_real(spec).permute(0, 2, 1, 3).flatten(-2).contiguous()

    @staticmethod
    def spectral_window(spec: torch.Tensor, start_frame: int, layout: ChunkLayout):
        lo = start_frame-layout.past_frames+ANALYSIS_PREFIX_FRAMES
        hi = lo+layout.frames
        left, right = max(0, -lo), max(0, hi-spec.shape[1])
        selected = spec[:, max(0, lo):min(hi, spec.shape[1])]
        return F.pad(selected, (0, 0, left, right))

    @staticmethod
    def raw_window(wave: torch.Tensor, start_frame: int, layout: ChunkLayout):
        lo = (start_frame-layout.past_frames)*HOP-FFT_SIZE//2
        hi = (start_frame+layout.output_frames+layout.lookahead_frames)*HOP
        left, right = max(0, -lo), max(0, hi-wave.shape[-1])
        return F.pad(wave[:, max(0, lo):min(hi, wave.shape[-1])], (left, right))

    def synthesize(self, enhanced: torch.Tensor, layout: ChunkLayout, pruned=True):
        first = layout.first_needed if pruned else 0
        frames = enhanced.shape[-2]
        length = (frames-1)*HOP
        with torch.autocast(device_type=enhanced.device.type, enabled=False):
            spec = torch.view_as_complex(enhanced.float().contiguous())
            wave = torch.istft(spec, FFT_SIZE, hop_length=HOP,
                               window=self.window.float(), center=True, length=length)
        begin = (layout.past_frames-first)*HOP
        result = wave[:, begin:begin+layout.output_samples]
        if result.shape[-1] != layout.output_samples:
            raise RuntimeError('Insufficient synthesis-frame support')
        return result.contiguous()
