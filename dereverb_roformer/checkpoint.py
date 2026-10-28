"""Strict model contracts, resume, and explicit regular-to-hybrid initialization."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from .model import BSPrototype


def save_checkpoint(path, model: BSPrototype, *, optimizer=None, step=0, extra=None, components=None):
    # Runtime state is deliberately not resumed without its sequence/cursor.
    extra = extra or {}
    json.dumps(extra)
    payload = {'contract': model.contract(), 'model': model.state_dict(), 'step': int(step),
               'torch_rng_state': torch.get_rng_state(), 'extra': extra}
    if torch.cuda.is_available():
        payload['cuda_rng_states'] = torch.cuda.get_rng_state_all()
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    if components is not None:
        payload['components'] = {name:obj.state_dict() for name,obj in components.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model: BSPrototype, *, optimizer=None, restore_rng=False, components=None):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('contract') != model.contract():
        raise ValueError('Checkpoint contract differs; resume requires identical kind/config/framing semantics')
    model.load_state_dict(payload['model'], strict=True)
    if optimizer is not None:
        if 'optimizer' not in payload:
            raise ValueError('Checkpoint has no optimizer state')
        optimizer.load_state_dict(payload['optimizer'])
    for name,obj in (components or {}).items():
        if name not in payload.get('components', {}):
            raise ValueError(f'Checkpoint has no component state: {name}')
        obj.load_state_dict(payload['components'][name])
    if restore_rng:
        torch.set_rng_state(payload['torch_rng_state'])
        if 'cuda_rng_states' in payload and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload['cuda_rng_states'])
    return payload


def initialize_hybrid(model: BSPrototype, regular_checkpoint):
    """Load only shared weights; optimizer/step are intentionally not carried over."""
    if not model.hybrid:
        raise ValueError('Destination must be a hybrid')
    if isinstance(regular_checkpoint, BSPrototype):
        contract, weights = regular_checkpoint.contract(), regular_checkpoint.state_dict()
    else:
        payload = torch.load(regular_checkpoint, map_location='cpu', weights_only=True)
        contract, weights = payload.get('contract'), payload.get('model')
    if not contract or contract.get('kind') != 'regular':
        raise ValueError('Use a regular prototype checkpoint, not unverified external weights')
    target = model.contract()
    if any(contract.get(key) != target[key] for key in ['source_revision','sample_rate','fft_size','hop','analysis_padding']):
        raise ValueError('Incompatible shared source/frontend contract')
    shared = lambda c: {k:v for k,v in c['config'].items() if not k.startswith('memory_')}
    if shared(contract) != shared(target):
        raise ValueError('Regular and hybrid backbone configurations differ')
    prefix = 'backbone.'
    backbone = {k.removeprefix(prefix):v for k,v in weights.items() if k.startswith(prefix)}
    model.backbone.load_state_dict(backbone, strict=True)
    with torch.no_grad():
        for reader in model.memory_reads:
            reader.gate.zero_()
    return {'loaded_backbone_tensors': len(backbone), 'memory_gates': 'zero',
            'optimizer_restored': False, 'step_restored': False}
