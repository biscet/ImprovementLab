"""CPU-only gradient and merge checks. No optimizer or training artifacts."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import ClapModel, RobertaTokenizerFast

from scripts.clap_data import load_prepared
from scripts.clap_learning import Objective, attach, caption_batches, features, merge, text_bank
from scripts.clap_training import load_base, restore, save


def verify(cfg):
    paths, splits, _ = load_prepared(cfg)
    model = load_base(cfg)
    tokenizer = RobertaTokenizerFast.from_pretrained(cfg['model_dir'], local_files_only=True)
    caption_count = sum(len(texts) for texts, _ in caption_batches(tokenizer, splits))
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    rows = splits['train']
    pairs = list({text: [i, text] for i, text in rows['pairs']}.values())[:4]
    subset = {'pairs': pairs, 'triplets': rows['triplets'][:6]}
    bank = text_bank(model, tokenizer, {'train': subset}, 'cpu')
    modules = attach(model, cfg['lora_rank'])
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    objective = Objective(model, modules, bank, paths, subset, 3, 'cpu')
    norms = []
    for step in (0, 2):
        model.zero_grad(set_to_none=True)
        loss = objective(step)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None for p in params.values()):
            raise RuntimeError('Missing gradients or nonfinite loss')
        norm = torch.cat([p.grad.flatten() for p in params.values()]).norm()
        if not torch.isfinite(norm) or norm.item() == 0:
            raise RuntimeError('Invalid gradient norm')
        norms.append(norm.item())
    x = features(paths, [pairs[0][0]], 'cpu')
    with TemporaryDirectory() as tmp, torch.no_grad():
        # Perturb one branch to make a no-op merge fail this check.
        modules['audio_projection.linear2'].up.weight.normal_(std=0.01)
        checkpoint = Path(tmp) / 'verify.pt'
        save(checkpoint, {k: v.detach() for k, v in params.items()})
        model.eval()
        expected = model.get_audio_features(input_features=x)
        modules['audio_projection.linear2'].up.weight.zero_()
        restore(torch.load(checkpoint, weights_only=True), params)
        merge(model, modules).save_pretrained(tmp, safe_serialization=True)
        loaded = ClapModel.from_pretrained(tmp, local_files_only=True, use_safetensors=True).eval()
        actual = loaded.get_audio_features(input_features=x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    return {'verified': True, 'captions_checked': caption_count, 'optimizer_steps': 0,
            'trainable': sum(p.numel() for p in params.values()),
            'gradient_norms': norms, 'max_reload_error': (actual - expected).abs().max().item()}
