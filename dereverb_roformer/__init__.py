"""Training/CPU research prototype; independent of the current VST runtime."""
from .model import BSPrototype, ModelConfig, PredictionGraph
from .framing import ChunkLayout, ChunkFrontend

__all__ = ['BSPrototype', 'ModelConfig', 'PredictionGraph', 'ChunkLayout', 'ChunkFrontend']
