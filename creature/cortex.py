"""The visual cortex with fixed weights: a picture goes in, 2048 numbers come out. Nothing in this file learns.

Three layers, each written from the formulas of the paper (Journe et al. 2023, "Hebbian deep learning without
feedback"):
    x   the input, brought to mean 0 and variance 1 per channel with stored means and variances
    u   the convolution of x, padded by reflection, with the weights w (no bias)
    y   max(0, u - mean of u over the channels) ** power
    then a pooling step halves the picture
The answer is brought to mean 0 and variance 1, and 2048 of its 24576 numbers are kept, always the same ones.
data/DATA.md says where the weights come from."""

import math
import torch
import torch.nn.functional as F
from .options import DATA, OPT, dev

D_KEEP = 2048  # how many outputs are kept
D_BRAIN = 64  # how many numbers the brain gets
# per layer: the shape of the weights [out, in, kernel, kernel], the power of the activation, the pooling
LAYERS = (((96, 3, 5, 5), 0.7, "max"), ((384, 96, 3, 3), 1.4, "max"), ((1536, 384, 3, 3), 1.0, "avg"))
SIDE = 4  # the last layer's picture is SIDE x SIDE


def _projection():
    """[64, 2048] the fixed random table that brings the 2048 outputs down to 64: one entry in ten is not 0."""
    gen = torch.Generator().manual_seed(1)
    table = torch.randn(D_BRAIN, D_KEEP, generator=gen) * (torch.rand(D_BRAIN, D_KEEP, generator=gen) < 0.1)
    return (math.sqrt(D_KEEP / D_BRAIN) * table / table.norm(dim=1, keepdim=True)).to(dev)


PROJECT = _projection()
# [15, 2048] the cortex's answer to one fixed drawing, for each kind of sight: taken off every answer
REST = torch.load(DATA / "rest_view.pt", weights_only=True).to(dev).float()


def sight_kind(genes):
    """[n] 3 x how far a body sees (0-4) + how well it sees colours (0-2), read from the first two genes."""
    genes = genes.to(dev)
    far = (5 * genes[:, 0]).floor().clamp(max=4).long()
    return far * 3 + (genes[:, 1] >= 1 / 3).long() + (genes[:, 1] >= 2 / 3).long()


def kept_outputs():
    """[2048] which outputs are kept (counted channel by channel, then row, then column)."""
    count = LAYERS[-1][0][0] * SIDE * SIDE
    return torch.randperm(count, generator=torch.Generator().manual_seed(0))[:D_KEEP].to(dev)


def skip_unused_draws():
    """The program that made the published runs drew starting weights here before it loaded the fixed ones. The same
    numbers are drawn and thrown away, so that the global random stream stands where it stood then."""
    for shape, _, _ in LAYERS:
        torch.randn(shape)


def _pool(y, kind):
    """One pooling step on y [N, H, W, C]."""
    y = y.permute(0, 3, 1, 2)
    return (F.max_pool2d(y, 4, 2, 1) if kind == "max" else F.avg_pool2d(y, 2, 2, 0)).permute(0, 2, 3, 1)


def make_cortex(keep):
    """The function pictures [N, 3, 32, 32] -> [N, 2048]. Layer 1 is a convolution, layers 2 and 3 are one matrix
    product each. The sums are made in half precision, with a scale per picture that keeps them in its range."""
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    file = torch.load(DATA / "cortex.pt", map_location=dev, weights_only=True)
    for k, (shape, _, _) in enumerate(LAYERS):
        assert tuple(file[f"w{k}"].shape) == shape, "data/cortex.pt: the shape of the weights"
    norm = [(file[f"mean{k}"], (file[f"var{k}"] + 1e-5).rsqrt()) for k in range(3)]
    w0 = file["w0"].half().contiguous(memory_format=torch.channels_last)
    flat = [file[f"w{k}"].half().permute(0, 2, 3, 1).reshape(LAYERS[k][0][0], -1).contiguous() for k in (1, 2)]
    # the kept outputs, counted row by row, then column, then channel
    places = keep % SIDE**2 * LAYERS[-1][0][0] + keep // SIDE**2

    def run(x):
        mean, scale = norm[0]
        h = F.pad((x - mean[:, None, None]) * scale[:, None, None], [2] * 4, mode="reflect")
        size = h.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-12) / 256
        u = F.conv2d((h / size).half().contiguous(memory_format=torch.channels_last), w0).float() * size
        h = _pool((F.relu(u - u.mean(1, keepdim=True)) ** LAYERS[0][1]).permute(0, 2, 3, 1), LAYERS[0][2])
        for (_, power, kind), (mean, scale), w in zip(LAYERS[1:], norm[1:], flat):
            h = (h - mean) * scale
            h = torch.cat([h[:, 1:2], h, h[:, -2:-1]], 1)  # one more row on each side, by reflection
            h = torch.cat([h[:, :, 1:2], h, h[:, :, -2:-1]], 2)  # and one more column
            n, high, wide, c = h.shape
            size = h.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-12) / 256
            patches = (
                (h / size)
                .half()
                .unfold(1, 3, 1)
                .unfold(2, 3, 1)
                .permute(0, 1, 2, 4, 5, 3)
                .reshape(n * (high - 2) * (wide - 2), 9 * c)
            )
            u = (patches @ w.T).view(n, high - 2, wide - 2, -1).float() * size
            h = _pool(F.relu(u - u.mean(-1, keepdim=True)) ** power, kind)
        f = h.reshape(len(h), -1)
        f = (f - f.mean(1, keepdim=True)) / f.std(1, keepdim=True)
        return (f / math.sqrt(f.shape[1]))[:, places] * math.sqrt(f.shape[1] / len(places))

    return torch.compile(run) if int(OPT.get("compile", 0)) else run
