"""Offline loader for a merged CLAP model with explicit audio similarity profiles."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


@torch.no_grad()
def select_profile(model, folder, profile='general'):
    """Switch in place. Select the same profile for the query and the gallery."""
    root = Path(folder)
    spec = json.loads((root / 'profiles.json').read_text())
    if profile not in spec['steps']:
        raise ValueError(f'Unknown CLAP profile {profile!r}')
    filename, prefix = ('model.safetensors', '') if profile == 'general' else (
        'profiles.safetensors', profile + '.')
    with safe_open(root / filename, framework='pt', device='cpu') as src:
        changes = []
        for key in spec['parameters']:
            weight = model.get_parameter(key)
            learned = src.get_tensor(prefix + key)
            if learned.shape != weight.shape or not torch.isfinite(learned).all():
                raise ValueError('Invalid profile tensor: ' + key)
            changes.append((weight, learned))
        for weight, learned in changes:
            weight.copy_(learned)
    return model.eval()


def load_clap(folder, profile='general', device='cpu'):
    """Return a Transformers ClapModel and ClapProcessor. No remote code required."""
    from transformers import ClapModel, ClapProcessor

    root = Path(folder)
    model, report = ClapModel.from_pretrained(root, local_files_only=True, use_safetensors=True,
                                             output_loading_info=True)
    if any(report.values()):
        raise ValueError('Unexpected CLAP state: ' + str(report)[:500])
    model.requires_grad_(False).eval()
    select_profile(model, root, profile)
    return model.to(device), ClapProcessor.from_pretrained(root, local_files_only=True)
