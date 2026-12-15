"""One independently usable audio/text model with two stored vectors per passage."""

import copy
import json

import torch
import torch.nn.functional as F
from torch import nn

from scripts.band_routes import BANDS, LAGS, ROUTE, WIDTH, RouteAudio
from scripts.compact_data import MODES


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-8)


class Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.base = nn.Linear(width, 512)
        self.delta = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 1024),
            nn.GELU(),
            nn.Dropout(0.16),
            nn.Linear(1024, 512),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        return unit(self.base(x) + 0.08 * self.delta(x))


class Metric(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(512))
        self.low = nn.Linear(512, 128, bias=False)
        self.high = nn.Linear(128, 512, bias=False)
        nn.init.zeros_(self.high.weight)

    def forward(self, z):
        return unit(z * (1 + self.gate.tanh()) + self.high(self.low(z)))


class SemanticReadout(nn.Module):
    """Private temporal layers and weighted statistics for description retrieval."""

    def __init__(self, audio):
        super().__init__()
        self.time = copy.deepcopy(audio.time[2:])
        self.importance = copy.deepcopy(audio.importance)
        self.readout = copy.deepcopy(audio.readout)

    def forward(self, h):
        return RouteAudio.pool(self, self.time(h))


class Compact(nn.Module):
    def __init__(self, audio, text):
        super().__init__()
        self.audio = audio
        self.text = text
        self.tp = Projection(384)
        self.heads = nn.ModuleDict({k: Metric() for k in MODES})
        self.semantic = SemanticReadout(self.audio)

    def configure(self):
        self.audio.requires_grad_(False)
        self.heads.requires_grad_(False)
        self.text.requires_grad_(False)
        self.text.encoder.layer[-2:].requires_grad_(True)

    def training_mode(self):
        self.train()
        self.audio.eval()
        self.heads.eval()
        self.text.eval()
        self.tp.eval()

    def shared(self, mel):
        x, flux = self.audio.prepare(mel)
        h = self.audio.stem(x).permute(0, 2, 3, 1) + self.audio.pos
        for layer in self.audio.blocks:
            h = layer(h, flux)
        h = self.audio.fold(h.flatten(2))
        return self.audio.time[1](self.audio.time[0](h))

    def embed_pair(self, mel):
        h = self.shared(mel)
        music = h
        for i in range(2, len(self.audio.time)):
            music = self.audio.time[i](music)
        return self.audio.pool(music), self.semantic(h)

    def embed_audio(self, mel):
        return self.audio(mel)

    def for_text(self, mel):
        return self.semantic(self.shared(mel))

    def text_features(self, tok):
        mask = tok[:, 1]
        h = self.text(
            input_ids=tok[:, 0], attention_mask=mask
        ).last_hidden_state.float()
        return unit(
            (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        )

    def embed_text(self, tok):
        return self.tp(self.text_features(tok))

    def mode(self, z, name):
        return self.heads[name](z)


FORMAT = "oboro-sbs-routes-v2"


def spec():
    return {
        "lags": list(LAGS),
        "bands": BANDS,
        "width": WIDTH,
        "route": ROUTE,
        "dim": 512,
        "semantic_dim": 512,
        "fork_after": 2,
        "window_s": 10,
    }


def build(cfg):
    from safetensors import safe_open
    from transformers import BertConfig, BertModel

    with safe_open(cfg["init"], framework="pt", device="cpu") as src:
        meta = src.metadata()
        if not meta or meta.get("format") != "oboro-sbs-routes-v1":
            raise ValueError("Round 0 needs an oboro-sbs-routes-v1 export")
        text = BertModel(
            BertConfig.from_dict(json.loads(meta["text_config"])),
            add_pooling_layer=False,
        )
        model = Compact(RouteAudio(), text)
        weights = {k: src.get_tensor(k) for k in src.keys()}  # noqa: SIM118
        missing, extra = model.load_state_dict(weights, strict=False)
        if extra or set(missing) != {
            "semantic." + key for key in model.semantic.state_dict()
        }:
            raise ValueError("Unexpected Routes v1 checkpoint keys")
        model.semantic = SemanticReadout(model.audio)
    model.configure()
    return model, tokenizer(meta)


def tokenizer(meta):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(meta["tokenizer"]),
        pad_token="[PAD]",
        cls_token="[CLS]",
        unk_token="[UNK]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def export(model, cfg, out):
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(cfg["init"], framework="pt", device="cpu") as src:
        meta = src.metadata()
        info = {
            key: meta[key]
            for key in ("tokenizer", "tokenizer_config", "text_config", "processor")
        }
    info.update(format=FORMAT, modes=json.dumps(MODES), audio_config=json.dumps(spec()))
    data = {
        k: (v.detach().half() if v.is_floating_point() else v.detach())
        .contiguous()
        .cpu()
        for k, v in model.state_dict().items()
    }
    if not all(torch.isfinite(v).all() for v in data.values() if v.is_floating_point()):
        raise ValueError("Nonfinite FP16 export")
    tmp = out.with_suffix(".tmp")
    save_file(data, str(tmp), metadata=info)
    tmp.replace(out)


def restore(out):
    from safetensors import safe_open
    from transformers import BertConfig, BertModel, ClapFeatureExtractor

    with safe_open(out, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if (
            not meta
            or meta.get("format") != FORMAT
            or json.loads(meta["audio_config"]) != spec()
        ):
            raise ValueError("Wrong audio architecture")
        text = BertModel(
            BertConfig.from_dict(json.loads(meta["text_config"])),
            add_pooling_layer=False,
        )
        model = Compact(RouteAudio(), text)
        state = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        model.load_state_dict(state, strict=True)
    return (
        model.eval(),
        tokenizer(meta),
        ClapFeatureExtractor.from_dict(json.loads(meta["processor"])),
    )
