"""Original Oboro audio experiment. All audio weights are learned from scratch."""

import torch
import torch.nn.functional as F
from torch import nn

LAGS = (1, 3, 7, 17)
BANDS = 8
WIDTH = 128
ROUTE = 24


def conv(a, b, k=3, stride=1, pad=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, pad, bias=False), nn.GroupNorm(8, b), nn.SiLU()
    )


class Local(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return F.silu(x + 0.5 * self.net(x))


class BandRoutes(nn.Module):
    """For the same endpoints compare a direct map and two paths via complementary intermediate spectra."""

    def __init__(self, lag):
        super().__init__()
        self.lag = lag
        self.norm = nn.LayerNorm(WIDTH)
        self.route = nn.Linear(WIDTH, ROUTE * 3 + 1)
        self.bias = nn.Parameter(torch.eye(BANDS) * 1.25)
        self.out = nn.Sequential(nn.LayerNorm(ROUTE * 4), nn.Linear(ROUTE * 4, WIDTH))
        self.mix = nn.Sequential(
            nn.GroupNorm(8, WIDTH),
            nn.Conv2d(WIDTH, WIDTH, (5, 3), padding=(2, 1), groups=8, bias=False),
            nn.SiLU(),
            nn.Conv2d(WIDTH, WIDTH, 1),
        )
        self.gain = nn.Parameter(torch.full((WIDTH,), 0.25))
        self.enabled = True

    def map(self, q, k):
        return ((q @ k.transpose(-1, -2)) * (ROUTE**-0.5) + self.bias).softmax(-1)

    def paths(self, h, flux):
        # h: B,T,F,C. No circular padding, never join the end of one clip to its start.
        d = self.lag
        q, k, v, u = self.route(self.norm(h)).split((ROUTE, ROUTE, ROUTE, 1), -1)
        # Counterfactual intermediate spectra. The SAME event score with opposite signs.
        # All three interior instants are strictly between the endpoints.
        n = h.shape[1] - 4 * d

        def inside(x):
            return torch.stack([x[:, j * d : j * d + n] for j in (1, 2, 3)], dim=-2)

        score = inside(1.45 * flux + 0.7 * u.tanh())
        middle = inside(torch.cat([q, k], dim=-1))

        def via(sign):
            qi, ki = (middle * (score * sign).softmax(-2)).sum(-2).chunk(2, -1)
            return self.map(q[:, :n], ki) @ self.map(qi, k[:, 4 * d :])

        hot, cold = via(1.0), via(-1.0)
        direct = self.map(q[:, :n], k[:, 4 * d :])
        # Both signed differences annihilate a band-constant destination.
        return hot - cold, 0.5 * (hot + cold) - direct, v[:, :n], v[:, 4 * d :]

    def forward(self, h, flux):
        if self.enabled:
            diff, bend, left, right = self.paths(h, flux)
            # Pull values to the start, push their negative adjoints to the end.
            # Distinct output channels preserve direction and the two discrepancies.
            fwd = torch.cat([diff @ right, bend @ right], dim=-1)
            rev = torch.cat(
                [diff.transpose(-1, -2) @ left, bend.transpose(-1, -2) @ left], dim=-1
            )
            gap = 4 * self.lag
            msg = torch.cat(
                [F.pad(fwd, (0, 0, 0, 0, 0, gap)), F.pad(-rev, (0, 0, 0, 0, gap, 0))],
                dim=-1,
            )
            h = h + self.out(msg) * self.gain
        return h + 0.5 * self.mix(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class Temporal(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.wide = nn.Conv1d(c, c * 2, 5, padding=2 * d, dilation=d, groups=8)
        self.mix = nn.Sequential(
            nn.Linear(c, c * 2), nn.SiLU(), nn.Dropout(0.10), nn.Linear(c * 2, c)
        )

    def forward(self, x):
        v = self.wide(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + 0.4 * self.mix(F.glu(v, dim=-1))


class RouteAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv(3, 40, (9, 5), (4, 2), (4, 2)),
            conv(40, 72, (5, 3), (2, 2), (2, 1)),
            Local(72),
            conv(72, WIDTH, (3, 3), (1, 2), (1, 1)),
            Local(WIDTH),
        )
        self.pos = nn.Parameter(torch.randn(1, 1, 8, WIDTH) * 0.07)
        self.blocks = nn.ModuleList([BandRoutes(d) for d in LAGS])
        c = 512
        self.fold = nn.Sequential(
            nn.LayerNorm(BANDS * WIDTH), nn.Linear(BANDS * WIDTH, c), nn.SiLU()
        )
        self.time = nn.Sequential(
            *(Temporal(c, d) for d in (1, 2, 5, 11, 1)), nn.LayerNorm(c)
        )
        self.importance = nn.Linear(c, 8)
        self.readout = nn.Sequential(
            nn.LayerNorm(c * 2),
            nn.Linear(c * 2, 1536),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(1536, 512),
        )

    @staticmethod
    def prepare(mel):
        x = mel[:, :, :1000].float()
        dev, mu = torch.std_mean(x, dim=(-2, -1), keepdim=True, correction=0)
        x = ((x - mu) / dev.clamp_min(3.0)).clamp(-5, 5)
        dx = F.pad(x[:, :, 1:] - x[:, :, :-1], (0, 0, 1, 0))
        flux = F.avg_pool2d(dx.relu(), (8, 8)).permute(0, 2, 3, 1)
        sig, m = torch.std_mean(flux, dim=1, keepdim=True, correction=0)
        flux = ((flux - m) / sig.clamp_min(0.025)).clamp(-2.5, 2.5)
        return torch.cat([x, x - x.mean(2, keepdim=True), dx], dim=1), flux

    def events(self, mel):
        x, flux = self.prepare(mel)
        h = self.stem(x).permute(0, 2, 3, 1) + self.pos
        for layer in self.blocks:
            h = layer(h, flux)
        return self.time(self.fold(h.flatten(2)))

    def pool(self, h):
        w = self.importance(h).softmax(1).unsqueeze(-1)
        v = h.unflatten(-1, (8, -1))
        mean = (w * v).sum(1)
        std = ((w * (v - mean[:, None]) ** 2).sum(1) + 1e-5).sqrt()
        return F.normalize(
            self.readout(torch.cat([mean.flatten(1), std.flatten(1)], -1)), dim=-1
        )

    def forward(self, mel):
        return self.pool(self.events(mel))
