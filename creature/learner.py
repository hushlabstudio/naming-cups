"""The learner inside every body: a small network whose last layer gives the action values Q. It learns from one
number per step (the error of prediction) and from traces of what was active, as in AuGMEnT (Rombouts, Bohte and
Roelfsema 2015). All bodies are computed side by side; the first axis of every table is the body."""

import torch
from .options import OPT, dev

N_R, N_M = int(OPT.get("nr", 16)), int(OPT.get("nm", 8))  # hidden units: regular ones, and ones that remember
N_A = 4  # the number of actions; knobs.py sets it, and it is read whenever a method runs
BETA, LAM, GAMMA, EPS = float(OPT.get("beta", 0.15)), 0.20, 0.90, 0.025  # knobs.py sets LAM and EPS
LRNORM = float(OPT.get("lrnorm", 0))  # every step is scaled by LRNORM / |h|^2
DLAM = float(OPT.get("dlam", 0.96))  # how much of the trace of the input is left after a step
TDG = float(OPT.get("tdg", 1))  # the gain of that trace where the hidden units read it
MTA = (0.9, 0.97, 0.95, 0.99)  # four slower traces of the input: how much is left after a step
DCLIP = float(OPT.get("dclip", 0))  # the error is cut to +-DCLIP
NOISE = float(OPT.get("noise", 0))  # the noise of the senses, as a share of SIGMA
SIGMA = 0.12721510231494904
IN_SCALE = float(OPT.get("in_scale", 0.5))  # the scale of the senses


class Brain:
    """A bodies, each with weights of its own. h = [regular units, remembering units, input trace, extra inputs, 1]."""

    def __init__(self, A, d, gen, leak, n_extra=0, route=False):
        """d the size of the input, leak [A] how much the remembering units keep, n_extra inputs that Q reads directly.
        route: the extra inputs also reach the hidden units."""
        draw = lambda *shape: (torch.rand(*shape, generator=gen, device=dev) - 0.5) * 0.5  # noqa: E731
        self.dm = 2 * d  # the remembering units see what came and what went
        self.nh = N_R + N_M + d + n_extra + 1
        self.VR = draw(A, d + 1 + (n_extra if route else 0), N_R)
        self.VM, self.W = draw(A, self.dm, N_M), draw(A, self.nh, N_A)
        # the hidden units also read the trace of the input; those weights start at 0
        self.VR = torch.cat([self.VR[:, :d], torch.zeros(A, d, N_R, device=dev), self.VR[:, d:]], 1)
        # nothing but the last entry (the constant) moves Q at the start
        self.W[:, N_R + N_M : N_R + N_M + d] = 0
        if n_extra:
            self.W[:, N_R + N_M + d : N_R + N_M + d + n_extra] = 0
        self.W[:, : N_R + N_M] = 0
        self.A, self.d, self.leak, self.n_extra, self.route = A, d, leak, n_extra, route

    def start(self, E):
        """Clears the traces. E environments per body."""
        A, d = self.A, self.d
        zero = lambda *shape: torch.zeros(*shape, device=dev)  # noqa: E731
        self.aM, self.xprev, self.sTr = zero(A, E, N_M), zero(A, E, d), zero(A, E, self.dm, N_M)
        self.tW, self.tR, self.tM = (
            zero(A, E, self.nh, N_A),
            zero(A, E, self.VR.shape[1], N_R),
            zero(A, E, self.dm, N_M),
        )
        self.td = zero(A, E, d)
        self.me = zero(A, E, len(MTA), d)

    def feed(self, x, alive, extra_in=None, route=1.0):
        """One frame of the senses x [A, E, d] -> the hidden layers and the action values. alive: which of them run."""
        xt = torch.cat([(x - self.xprev).clamp(min=0), (self.xprev - x).clamp(min=0)], -1) * alive[..., None].float()
        lk = torch.where(alive, self.leak[:, None], 1.0)[..., None]
        self.aM = lk * self.aM + torch.einsum("aei,aim->aem", xt, self.VM)
        self.sTr = lk[..., None] * self.sTr + xt[..., None]
        self.xprev = torch.where(alive[..., None], x, self.xprev)
        # the hidden units read the trace as it was before this frame
        before = TDG * self.td / self.td.norm(dim=-1, keepdim=True).clamp(min=1)
        one = torch.ones_like(x[..., :1])
        xb = torch.cat([x, before] + ([extra_in * route] if self.route else []) + [one], -1)
        yR, yM = torch.sigmoid(torch.einsum("aei,aij->aej", xb, self.VR)), torch.sigmoid(self.aM)
        self.td = torch.where(alive[..., None], DLAM * self.td + x, self.td)
        rate = self.me.new_tensor(MTA)[:, None]
        self.me = torch.where(alive[..., None, None], rate * self.me + (1 - rate) * x[..., None, :], self.me)
        parts = [yR, yM, self.td / self.td.norm(dim=-1, keepdim=True).clamp(min=1)]
        h = torch.cat(parts + ([extra_in] if self.n_extra else []) + [one], -1)
        return dict(xb=xb, yR=yR, yM=yM, h=h, q=torch.einsum("aej,ajk->aek", h, self.W))

    def act(self, q, gen, learn):
        """The action with the largest value; while learning, with chance EPS a draw weighted by the values."""
        self.nact = getattr(self, "nact", 0) + 1
        if self.nact % 100 == 1:  # not at every call: the check makes the processor wait for the card
            assert bool(torch.isfinite(q).all()), "Q diverged"
        greedy = q.argmax(-1)
        if not learn:
            return greedy
        soft = torch.multinomial(q.softmax(-1).view(-1, N_A), 1, generator=gen).view(q.shape[:2])
        return torch.where(torch.rand(q.shape[:2], generator=gen, device=dev) < EPS, soft, greedy)

    def tag(self, s, a, active):
        """Adds to the traces what took part in the action a chosen on the frame s."""
        dec = LAM * GAMMA
        m = active[..., None, None].float()
        oh = torch.nn.functional.one_hot(a, N_A).float()
        wa = torch.einsum("ajk,aek->aej", self.W, oh)
        self.tW = self.tW * dec + m * s["h"][..., :, None] * oh[..., None, :]
        self.hs = (s["h"] ** 2).sum(-1)
        self.tR = self.tR * dec + m * s["xb"][..., :, None] * (s["yR"] * (1 - s["yR"]) * wa[..., :N_R])[..., None, :]
        self.tM = self.tM * dec + m * self.sTr * (s["yM"] * (1 - s["yM"]) * wa[..., N_R : N_R + N_M])[..., None, :]

    def learn(self, delta, beta):
        """Moves the weights along the traces by the error delta [A, E]; the larger the input, the smaller the step."""
        dl, b = delta.clamp(-DCLIP, DCLIP)[..., None, None], beta[:, None, None]
        dl = dl * (LRNORM / self.hs.clamp(min=1e-3))[..., None, None]
        self.W += b * (dl * self.tW).mean(1)
        self.VR += b * (dl * self.tR).mean(1)
        self.VM += b * (dl * self.tM).mean(1)
