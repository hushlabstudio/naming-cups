"""What the body senses: the picture through the fixed visual cortex, hunger and fatigue, the hue and place units, the
heard words, the novelty memory, the lookup chain (think_*) and the running errors."""

import json
import math
import torch
from . import cortex, learner
from .knobs import (
    ATT_EPS, ATT_R, BANKF, C2OR_EA, C2OR_ER, C4M_T, E_MAX, FAM_C0, FAM_KEEP, FAM_R, FOV_C, FOV_R,
    FSPA, GI, INTERO_C, KC_ON, K_BXT, MAND_T0, NM_CGREC, NM_HUEW, NM_LO, NM_PROTO, NM_Q, NM_QP, NM_UP, OPT,
    SC_D, SC_GAM, SC_NB, SC_NF, SC_NINIT, SC_NU, T2FAM, THAD, THD, THG, TK_COL, TK_GREY, TRK_D, TRK_EPS, TRK_EV,
    TRK_GB, TRK_K, TRK_L, TRK_N, TRK_PH, TRK_PW, TRK_S, TRK_SP, TRK_TG, TRK_TH, V6, V6_COLS, WKC, WKCT, dev,
    food_val
)  # fmt: skip
from .cache import _KEPT, _MEMO, _keep, _lg, _live, _ph_is
from .trial import op_rel


class Senses:
    """The eye, the frozen cortex behind it and the scale of its output, one per body."""

    def __init__(self, ph, gen):
        """ph the kind of sight of each body: how far it sees and how well it sees colours."""
        torch.manual_seed(int(OPT.get("seed", 0)))  # the global random state is left as it was found
        cortex.skip_unused_draws()
        self.keep = cortex.kept_outputs()
        self.fast = cortex.make_cortex(self.keep)
        self.Fm = cortex.REST[ph]  # [n, 2048]
        self.mu, self.sd, self.gen = None, None, gen
        self.nsd = learner.NOISE * learner.SIGMA
        self.ring, self.img = None, None

    @torch.no_grad()
    def raw(self, world):
        """One picture of the world through the cortex, before scaling. The picture stays in self.img."""
        self.img = world.render()
        u = self.feat(self.img)
        if self.nsd:
            self.noise = torch.randn(u.shape, generator=self.gen, device=dev) * self.nsd
            u = u + self.noise
        return u

    def feat(self, img):
        """The output of the cortex for the pictures img."""
        f = self.fast(img)
        return torch.einsum("nf,kf->nk", f - self.Fm, cortex.PROJECT)

    def __call__(self, world):
        """What the brain gets: the output of the cortex, centred and scaled by the body's own early experience."""
        return (self.raw(world) - self.mu) / self.sd * learner.IN_SCALE

    def ctx_raw(self):
        """Context sense [n, 11]: colour-opponent view (8) and the ground colour (mean of the 4 bottom rows, 3)."""
        return torch.cat([self.opp_view().flatten(1), self.img[:, :, 28:].mean((2, 3))], -1)

    def mouth_raw(self):
        """What is in front of the mouth, [n, 3]: the mean colour of the lower middle of the view, where a bite would
        land."""
        return self.img[:, :, 24:, 8:24].mean((2, 3))

    def opp_view(self):
        """[n, 2, 4] red-against-blue and blue-against-red peaks in four parts of the view, left to right."""
        im = self.img[:, :, 16:]
        r, g, b = im[:, 0], im[:, 1], im[:, 2]
        ch = torch.stack([r - (g + b) / 2, b - (r + g) / 2], 1).clamp(min=0)
        return ch.amax(2).view(-1, 2, 4, 8).amax(-1)


def fsense(world):
    """fsense0's answer, kept for the step."""
    if _live():
        return _keep(_KEPT.d, "fsense", (world.F,), None, lambda: fsense0(world))
    return fsense0(world)


def fsense0(world):
    """Fatigue as 8 Gaussian units (centres 0..1, width 0.15)."""
    return torch.exp(-((world.F[:, None] - torch.linspace(0, 1, 8, device=dev)) ** 2) / (2 * 0.15**2))


def intero(world):
    """Hunger as 8 Gaussian units over the energy (centres 0..E_MAX, width 0.2), times GI."""
    g = lambda v: torch.exp(-((v[:, None] - INTERO_C.to(dev)) ** 2) / (2 * 0.2**2))  # noqa: E731
    return GI * g(world.energy)


def kc_code(x, world, tin=None, bnd=None):
    """[n, KC_N] 0/1: a sparse random code: the KC_ON units most driven by x, or KC_ON random units. Kept in
    world.kcode."""
    z = x @ WKC + (tin @ WKCT if tin is not None else 0) + 0
    world.kcode = (z >= z.topk(KC_ON, -1).values[..., -1:]).float()
    return world.kcode


def trk_init(br, A=None):
    """An empty tracking map: belief, speed, last picture, still frames in a row."""
    A = br.A if A is None else A
    br.trk_b, br.trk_v, br.trk_s = (
        torch.zeros(A, 32, 32, device=dev),
        torch.zeros(A, device=dev),
        torch.zeros(A, device=dev),
    )
    br.trk_p = torch.zeros(A, 3, 32, 32, device=dev)


def trk_move(b, v, s, Ip, I):
    """One step of the tracking map: where in the picture the followed thing is now. b [A, 32, 32] a map of belief, v
    [A] its speed, two pictures one step apart. Every place of the map looks for the shift of its small patch that
    fits the new picture best, given the speed so far; the shift of the whole scene (the head turned) is taken out
    first. v moves at rate TRK_L toward the mean shift."""
    D, W = TRK_D, b.shape[-1]
    pool = lambda t: torch.nn.functional.avg_pool2d(
        t, (TRK_PH, TRK_PW), 1, (TRK_PH // 2, TRK_PW // 2), count_include_pad=False
    ).mean(1)  # noqa: E731
    ea = pool(Ip)
    va = pool(Ip * Ip) - ea * ea + TRK_EV
    Ipad = torch.nn.functional.pad(I, (D, D, 0, 0), mode="replicate")
    ds = torch.arange(-D, D + 1, device=b.device)
    # the 2D + 1 shifted pictures as one batch; the arithmetic of each pixel is the same
    J = torch.stack([Ipad[..., D + d : D + d + W] for d in range(-D, D + 1)], 1)  # [A, 2D + 1, 3, H, W]
    many = lambda t: pool(t.flatten(0, 1)).unflatten(0, (-1, 2 * D + 1))  # noqa: E731
    eb = many(J)
    nc = (many(Ip[:, None] * J) - ea[:, None] * eb) / (va[:, None] * (many(J * J) - eb * eb + TRK_EV)).sqrt()
    g = ds[(nc.mean((2, 3)) - TRK_GB * ds.abs()).argmax(1)].float()
    w = torch.softmax(
        TRK_K * nc - (ds[None, :, None, None] - g[:, None, None, None] - v[:, None, None, None]) ** 2 / (2 * TRK_S**2),
        1,
    )
    # frames in a row without motion
    s = torch.where((I - Ip).abs().mean((1, 2, 3)) > TRK_TG, torch.zeros_like(s), s + 1)
    act = (s <= TRK_N).float()
    w = (
        act[:, None, None, None] * w
        + (1 - act[:, None, None, None]) * (ds[None, :, None, None] == g[:, None, None, None]).float()
    )
    v = v * act
    out, mv = torch.zeros_like(b), []
    # products and sums once; the shifted maps are added in the same order
    c = b[:, None] * w
    mv, c = c.sum((2, 3)), torch.nn.functional.pad(c, (D, D))
    for i, d in enumerate(range(-D, D + 1)):
        out = out + c[:, i, :, D - d : D - d + W]
    m = mv.sum(1)
    return out, torch.where(m > 1e-6, (1 - TRK_L) * v + TRK_L * ((mv * ds).sum(1) / m.clamp(min=1e-6) - g), v), s


@torch.no_grad()
def trk_feed(br, img, alive):
    """Moves the map with this step's picture, writes it anew while the fruit is seen, and reads it out: [A, 32]."""
    if not hasattr(br, "trk_b"):  # a stand-in world without a map
        trk_init(br, img.shape[0])
    al, I = alive[:, 0], img.detach().float()
    f = torch.relu(I[:, 0] - (I[:, 1] + I[:, 2]) / 2 - TRK_TH)
    fs = f.sum((1, 2))
    wr = fs > TRK_EPS
    b, v, s = trk_move(br.trk_b, br.trk_v, br.trk_s, br.trk_p, I)
    # the map is sharpened while it is being written; the write below replaces it unsharpened
    q = b.clamp(min=1e-12) ** TRK_SP
    q = q * (b.sum((1, 2)) / q.sum((1, 2)).clamp(min=1e-30))[:, None, None]
    b = torch.where((s <= TRK_N)[:, None, None], q, b)
    b = torch.where(wr[:, None, None], f / fs.clamp(min=1e-6)[:, None, None], b)
    v, s = torch.where(wr, torch.zeros_like(v), v), torch.where(wr, torch.zeros_like(s), s)
    br.trk_s = torch.where(al, s, br.trk_s)
    br.trk_b, br.trk_v, br.trk_p = (
        torch.where(al[:, None, None], b, br.trk_b),
        torch.where(al, v, br.trk_v),
        torch.where(al[:, None, None, None], I, br.trk_p),
    )
    return br.trk_b.sum(1)


def lang_fov(img):
    """Innate: [n, 3, 3] the colour of three fixed patches of the view (left, middle, right) as a unit vector without
    grey: independent of brightness; 0 for a grey patch."""
    I = img.detach().float()
    p = torch.stack([I[:, :, FOV_R[0] : FOV_R[1], c0:c1].mean((2, 3)) for c0, c1 in FOV_C], 1)
    o = p - p.mean(-1, keepdim=True)
    nr = o.norm(dim=-1, keepdim=True)
    return torch.where(nr > 1e-4, o / nr.clamp(min=1e-4), torch.zeros_like(o))


def lang_att(img, fov):
    """Innate attention: the body attends to the patch above which it sees the red of the fruit. Returns the colour
    attended to [n, 3]; all 0 when no fruit is seen."""
    I = img.detach().float()
    e = torch.relu(I[:, 0] - torch.maximum(I[:, 1], I[:, 2]))
    r = torch.stack([e[:, ATT_R[0] : ATT_R[1], c0:c1].sum((1, 2)) for c0, c1 in FOV_C], 1)
    tot = r.sum(1, keepdim=True)
    r = torch.where(tot > ATT_EPS, r / tot.clamp(min=1e-6), torch.zeros_like(r))
    return (r[:, :, None] * fov).sum(1)


def lang_obj(img):
    """Innate: [n, 3] which cup stands in each patch, read from the hues of its two bands: upper hue x 5 + the rank
    of the lower hue among the other five."""
    I = img.detach().float()
    hb = []
    for r0, r1 in (NM_UP, NM_LO):
        p = torch.stack([I[:, :, r0:r1, c0:c1].mean((2, 3)) for c0, c1 in FOV_C], 1)
        o = p - p.mean(-1, keepdim=True)
        nr = o.norm(dim=-1, keepdim=True)
        hb.append(torch.where(nr > 1e-4, o / nr.clamp(min=1e-4), torch.zeros_like(o)) @ NM_PROTO.T)  # [n, 3, 6]
    up = hb[0].argmax(-1)
    lo = torch.where(torch.nn.functional.one_hot(up, 6).bool(), torch.full_like(hb[1], -float("inf")), hb[1]).argmax(-1)
    return up * 5 + lo - (lo > up).long()


def lang_hue(img):
    """lang_hue0's answer, kept for the picture."""
    if not torch.compiler.is_compiling():
        if _whole(img):  # the picture of all bodies, not a part of it
            return _keep(_KEPT.pic, "lh", (img,), None, lambda: _hue_units(img))
        return _MEMO.get(("lh", id(img)), (img,), lambda: lang_hue0(img))
    return lang_hue0(img)


def _whole(img):
    """Is img a view of all the bodies? (Parts of it are not kept.)"""
    return img.shape[0] == 4 * NM_Q


def _bands(img):
    """(opponent vector, its length, unit vector) of the upper and the lower band of each patch, kept for the
    picture; three functions read it."""

    def read():
        I, out = img.detach().float(), ()
        for r0, r1 in (NM_UP, NM_LO):
            p = torch.stack([I[:, :, r0:r1, c0:c1].mean((2, 3)) for c0, c1 in FOV_C], 1)
            o = p - p.mean(-1, keepdim=True)
            nr = o.norm(dim=-1, keepdim=True)
            out += (o, nr, torch.where(nr > 1e-4, o / nr.clamp(min=1e-4), torch.zeros_like(o)))
        return out

    return _keep(_KEPT.pic, "bands", (img,), None, read)


def _hues(img):
    """(upper hue, lower hue) of the patches, [n, 3] each, kept for the picture."""

    def read():
        b_ = _bands(img)
        hu, hl = b_[2] @ NM_PROTO.T, b_[5] @ NM_PROTO.T
        up = hu.argmax(-1)
        return up, torch.where(
            torch.nn.functional.one_hot(up, 6).bool(), torch.full_like(hl, -float("inf")), hl
        ).argmax(-1)

    return _keep(_KEPT.pic, "hues", (img,), None, read)


def _hue_units(img):
    """The hue units from what is kept."""
    b_, (up, lo) = _bands(img), _hues(img)
    return torch.cat(
        [
            torch.nn.functional.one_hot(up, 6).float() * (b_[1] > 1e-4).float(),
            torch.nn.functional.one_hot(lo, 6).float() * (b_[4] > 1e-4).float(),
        ],
        -1,
    )


def lang_hue0(img):
    """Innate: [n, 3, 12] the hue units of each patch: 6 for the upper band and 6 for the lower one, one-hot; 0 for a
    grey band. This is the picture that words get tied to."""
    I = img.detach().float()
    hb, ok = [], []
    for r0, r1 in (NM_UP, NM_LO):
        p = torch.stack([I[:, :, r0:r1, c0:c1].mean((2, 3)) for c0, c1 in FOV_C], 1)
        o = p - p.mean(-1, keepdim=True)
        nr = o.norm(dim=-1, keepdim=True)
        hb.append(torch.where(nr > 1e-4, o / nr.clamp(min=1e-4), torch.zeros_like(o)) @ NM_PROTO.T)
        ok.append((nr > 1e-4).float())
    up = hb[0].argmax(-1)
    lo = torch.where(torch.nn.functional.one_hot(up, 6).bool(), torch.full_like(hb[1], -float("inf")), hb[1]).argmax(-1)
    return torch.cat(
        [torch.nn.functional.one_hot(up, 6).float() * ok[0], torch.nn.functional.one_hot(lo, 6).float() * ok[1]], -1
    )


def sg_feat(s, feat):
    """What the call head reads: the last layer, the tracking map, or only the colour attended to."""
    v = s["col"]
    return torch.cat([v, torch.ones_like(v[:, :1])], -1)


# ---- hearing words: the units below learn only from the sound; they never see the word's label, the cups' colours or
# the fruit's place
def scat_u(world, full=False):
    """[n, 80] the part of the heard clip that has arrived by now, one frame per step; full: all four frames."""
    fr = BANKF[world.sgs.clamp(min=0)].view(world.n, SC_NF, SC_NB)
    fr = fr * (torch.arange(SC_NF, device=dev)[None, :] <= world.otc[:, None]).float()[..., None]
    return fr.reshape(world.n, SC_D)


def scat_win(u, w, p):
    """[n] the unit nearest to the sound u, with a handicap for units that win too often; ties go to the lowest
    index."""
    d = ((u[:, None, :] - w) ** 2).sum(-1) - SC_GAM * (1.0 / SC_NU - p)
    return (
        torch.where(d == d.min(1, keepdim=True).values, torch.arange(SC_NU, device=dev), SC_NU)
        .min(1)
        .values.clamp(max=SC_NU - 1)
    )


def scat_sgw(world, sgph):
    """[n, 4] the heard word as the winning unit, in the waiting phase and the choice window, once the whole clip has
    arrived."""
    win = scat_win(scat_u(world), world.scw, world.scp)
    ok = (((sgph == 2) | (sgph == 3)) & (world.otc >= 3) & (world.sgs >= 0) & (world.sch >= SC_NINIT)).float()
    return torch.nn.functional.one_hot(win, SC_NU).float() * ok[:, None]


def _hue_at(img, b):
    """The hue units of the middle patch of the bodies b."""
    return lang_hue(img)[:, 1][b] if _whole(img) else lang_hue(img[b])[:, 1]


def _obj_at(img, b):
    """The cup in the middle patch of the bodies b."""
    if not _whole(img):
        return lang_obj(img[b])[:, 1]
    up, lo = _hues(img)
    return _keep(_KEPT.pic, "obj", (img,), None, lambda: up[:, 1] * 5 + lo[:, 1] - (lo[:, 1] > up[:, 1]).long())[b]


def c4m_pick(H, words, lh, seen):
    """Innate: which of the three cups in view fits the words heard? The recalled hues of the words are compared with
    each patch; the best patch counts when it beats the others by a margin. Returns (is there one [n], its hue units
    [n, 12])."""
    rows = (
        H.gather(1, words.clamp(min=0)[..., None].expand(-1, -1, H.shape[2]))[..., :12]
        * (words >= 0).float()[..., None]
    )
    both = rows[..., :6] + rows[..., 6:]
    rows = torch.where((words[..., None] == NM_HUEW).any(-1)[..., None], torch.cat([both, both], -1), rows)
    s = (lh * rows.sum(1)[:, None]).sum(-1) * seen.float()
    v, i = s.topk(2, dim=1)
    m = C2OR_EA + C2OR_ER * v[:, 0].abs()
    return (v[:, 0] > m) & (v[:, 0] - v[:, 1] > m), lh.gather(1, i[:, :1, None].expand(-1, 1, 12))[:, 0]


def c4m_step(world, img):
    """What the body keeps of a cup that gets covered: with cups in view the choice is made anew from the words
    heard; with nothing in view it is kept for C4M_T frames; the first frame of a trial empties it."""
    up, lo = think_norms(img)
    seen = (up > TK_COL) & (lo > TK_COL)
    ok, hue = c4m_pick(world.nH, torch.where(world.nown, -1, world.nbuf), lang_hue(img), seen)
    vis = seen[:, 1] & (op_rel(world).abs() <= 1)
    old = world.c4ma
    gone = (old < 0) | (old >= C4M_T) | ((world.otc == 0) & (world.lk < 0))
    world.c4ma = torch.where(vis, torch.where(ok, 0, -1), torch.where(gone, -1, old + 1))
    world.c4mh = torch.where(vis[:, None], hue, world.c4mh) * (world.c4ma >= 0).float()[:, None]


# ---- the body's own signals: it reads its energy, its fatigue, the angle of its head, the picture and its own error
# of prediction, nothing else of the world
def v6_lp(world):
    """[n] progress: positive while the error of prediction is shrinking (slow mean minus fast mean, cut to 0..1)."""
    return (world.ems - world.emf).clamp(0, 1)


def v6_emo(world):
    """[n, 5] the running errors as inputs: the last error (its positive and its negative part), its mean (the same
    two parts), and progress. They are the values after the last step, so one step late."""
    e5 = (
        torch.stack(
            [
                torch.relu(world.emd),
                torch.relu(-world.emd),
                torch.relu(world.emm),
                torch.relu(-world.emm),
                v6_lp(world),
            ],
            -1,
        )
        * V6["emg"]
    )
    # and the expected worth and the shortfall of the last bite
    # (an observer may hold them fixed)
    ad = (
        torch.stack([world.tka, world.tkd], -1)
        if world.adfix is None
        else torch.as_tensor(world.adfix, dtype=e5.dtype, device=e5.device).expand(e5.shape[0], 2)
    )
    return torch.cat([e5, ad * V6["emg"] * float(THAD)], -1)


# the reflex and the learned choice are joined by plain wrapping: each caller finds them by name


def v6_feat(world):
    """v6_feat0's answer, kept for the step."""
    if _live():
        return _keep(_KEPT.d, "feat", (world.head, world.oh0, world.energy, world.F), None, lambda: v6_feat0(world))
    return v6_feat0(world)


def v6_feat0(world):
    """[n, 19] what the memory of names keeps beside the hues: where the head points (3), hunger (8), fatigue (8)."""
    rel = op_rel(world)
    pl = torch.nn.functional.one_hot((rel + 1).clamp(0, 2), 3).float() * (rel.abs() <= 1).float()[:, None]
    return torch.cat([pl, intero(world), fsense(world)], -1)


def v6_push(world, b, p):
    """The bodies b heard the plans p: the buffer moves one place, place 0 is the latest."""
    world.nbuf[b] = torch.cat([p[:, None], world.nbuf[b][:, :2]], 1)
    # a pushed word is somebody else's; the marks of the body's own words move with the words
    world.nown[b] = torch.cat([torch.zeros_like(world.nown[b][:, :1]), world.nown[b][:, :2]], 1)


def think_food(img):
    """Innate: [n, 3] is food seen above each patch?"""
    I = img.detach().float()
    e = torch.relu(I[:, 0] - torch.maximum(I[:, 1], I[:, 2]))
    return torch.stack([e[:, ATT_R[0] : ATT_R[1], c0:c1].sum((1, 2)) for c0, c1 in FOV_C], 1) > ATT_EPS


def think_norms(img):
    """think_norms0 from what is kept of the picture."""
    if _live() and _whole(img):
        b_ = _bands(img)
        return b_[1][..., 0], b_[4][..., 0]
    return think_norms0(img)


def think_norms0(img):
    """([n, 3], [n, 3]) how coloured the upper and the lower band of each patch are. A coloured band measures
    0.16-0.23, a grey one 0.005, no cup 0.034."""
    I = img.detach().float()
    out = []
    for r0, r1 in (NM_UP, NM_LO):
        p = torch.stack([I[:, :, r0:r1, c0:c1].mean((2, 3)) for c0, c1 in FOV_C], 1)
        out.append((p - p.mean(-1, keepdim=True)).norm(dim=-1))
    return out[0], out[1]


def think_delay(world):
    """[n] the frames on which the lookup chain goes one step further: the waiting frames of a trial. The first frame of
    a trial clears the values, the cursor and the count."""
    ph2 = (world._ophase() == 2) & (world.lk < 0)
    st = (world.otc == 0) & (world.lk < 0)
    world.tkg, world.tkgk = torch.where(st[:, None], torch.zeros_like(world.tkg), world.tkg), world.tkgk & ~st[:, None]
    world.tkci, world.tkcd, world.tkcn = (
        torch.where(st, torch.zeros_like(v_), v_) for v_ in (world.tkci, world.tkcd, world.tkcn)
    )
    # where the cursor starts is drawn at every call for every body
    world.tkci = torch.where(
        st,
        torch.randint(0, 3, world.tkci.shape, generator=world.tkrg, device=world.tkci.device)[world.sgpe],
        world.tkci,
    )
    run = ph2 if world.tkcap is None else ph2 & (world.tkcn < int(world.tkcap))
    world.tkcn = world.tkcn + run.long()
    return run


def think_step(world, img):
    """One step of the lookup chain, before the brain's feed. First what is seen is stored: this upper hue goes with
    that lower hue; this one had food above it. Then one lookup: from the patch under the cursor the chain hue -> hue is
    followed, one link a step, up to the depth THD; if it ends at food, that patch gets the value of eating now."""
    lh, fd = lang_hue(img), think_food(img)
    up, lo = lh[..., :6], lh[..., 6:]
    un, ln = think_norms(img)  # coloured or grey, by the measured limits
    upk, lok, lgr, ui = (up.sum(-1) > 0) & (un > TK_COL), (lo.sum(-1) > 0) & (ln > TK_COL), ln < TK_GREY, up.argmax(-1)
    ar = torch.arange(up.shape[0], device=up.device)
    # the store is cleared on the first frame of a trial, except right after the last look
    st = (world.otc == 0) & (world.lk < 0)
    cl = st & ~world.tklk
    world.tkn = torch.where(cl[:, None, None], torch.zeros_like(world.tkn), world.tkn)
    world.tkf = torch.where(cl[:, None], torch.zeros_like(world.tkf), world.tkf)
    world.tkfk = world.tkfk & ~cl[:, None]
    world.tklk = (world.tklk & ~st) | (world.lk >= 0)
    for p in range(3):
        w1, w2, u = upk[:, p] & lok[:, p], upk[:, p] & lgr[:, p], ui[:, p]
        world.tkn[ar, u] = torch.where(w1[:, None], lo[:, p], world.tkn[ar, u])
        world.tkf[ar, u] = torch.where(w2, fd[:, p].float(), world.tkf[ar, u])
        world.tkfk[ar, u] = world.tkfk[ar, u] | w2
    # (record)
    world.tkxw = world.tkxw + ((_ph_is(world, 3)) & (world.lk < 0) & (world.oact != K_BXT) & world.tkfk.any(-1)).sum()
    if THD < 0:
        world.tka = torch.zeros_like(world.tka)
        return
    run = think_delay(world)
    pi = world.tkci.clamp(0, 2)
    # (record)
    f1_ = run & (world.tkcn == 1)
    world.tkxf, world.tkxl = world.tkxf + f1_.sum(), world.tkxl + (f1_ & (pi == 0)).sum()
    has = upk[ar, pi]
    d0 = world.tkcd == 0
    org = torch.where(d0, ui[ar, pi], world.tkco)
    tok = torch.where(d0, ui[ar, pi], world.tkct)
    food = world.tkfk[ar, tok] & (world.tkf[ar, tok] > 0.5)
    thd_ = THD  # the depth limit of the quad
    deeper = has & ~food & (world.tkcd < thd_) & (world.tkn[ar, tok].sum(-1) > 0)
    done = has & ~deeper
    # no lookup outside the waiting frames: values and cursor stay
    deeper, done = deeper & run, done & run
    val = food_val(world.energy, FSPA == 2) * food.float()  # with a set point: hunger is measured from it
    world.tkg[ar, org] = torch.where(done, val, world.tkg[ar, org])
    world.tkgk[ar, org] = world.tkgk[ar, org] | done
    ct = torch.where(deeper, world.tkn[ar, tok].argmax(-1), tok)
    cd = torch.where(deeper, world.tkcd + 1, torch.zeros_like(world.tkcd))
    ci = torch.where(deeper, world.tkci, (world.tkci + 1) % 3)
    ct, org, cd, ci = (
        torch.where(run, a_, b_) for a_, b_ in ((ct, world.tkct), (org, world.tkco), (cd, world.tkcd), (ci, world.tkci))
    )
    world.tkct, world.tkco, world.tkcd, world.tkci = ct, org, cd, ci
    world.tka = world.tkg.gather(1, ui[:, 1:2])[:, 0] * upk[:, 1].float()  # what the cup in front promises


def think_block(world, img):
    """[n, 6] the values the lookup chain found, per patch [value, was it found], in the choice window only."""
    up = lang_hue(img)[..., :6]
    upk, ui = (up.sum(-1) > 0) & (think_norms(img)[0] > TK_COL), up.argmax(-1)
    m = (upk & (_ph_is(world, 3))[:, None]).float() * float(THD >= 0)
    # the gain of the quad
    return THG * torch.stack([world.tkg.gather(1, ui) * m, world.tkgk.gather(1, ui).float() * m], -1).flatten(1)


def v6_utter(world, a2, cl, cc_c, t, ext=None):
    """At the frame of the call: a body that chose to speak has made its call; one that chose to ask says the
    question word in its own voice. Speaking anywhere else is dropped and counted."""
    ok, fit, sp = cl & ~world.oblind, world.F < 1, a2 >= 5
    mt = bool(t >= MAND_T0)
    # speaking is heard in this kind of trial only
    say, ask = ok & (a2 == 6) & fit & mt & (world.oact == 2), ok & (a2 == 5) & fit
    u = torch.rand(world.n, generator=world.v6g, device=dev)
    rec = NM_CGREC[NM_QP, world.nvoice, 6 + (u * 48).long().clamp(max=47)] == NM_QP
    world.vsay, world.vask = say, ask
    world.v6n[:, 9] += _lg(ask)
    world.v6n[:, 10] += _lg(say)
    world.v6n[:, 11] += _lg((sp & ok & ~fit))
    # ext: taken by one of the caregiver's scenes
    world.v6n[:, 12] += _lg((sp & ~say & ~ask & ~(ok & ~fit) & (~ext if ext is not None else torch.ones_like(sp))))
    world.v6n[:, 16] += _lg((ask & rec))
    return torch.where(ok & ~say, -1, cc_c) if mt else cc_c


def v6_feed(world, fed, r):
    """The caregiver feeds the bodies fed: first the reward, which goes by the hunger before the food, then the
    energy. Returns r."""
    f = fed.float()
    r = r + f * food_val(world.energy, FSPA >= 1)  # with a set point: hunger is measured from it
    e_raw = world.energy + V6["food"] * f
    world.energy = e_raw.clamp(max=E_MAX)
    world.v6f[:, 3] += (V6["food"] * f).double()
    world.v6f[:, 4] += (e_raw - world.energy).double()
    world.v6n[:, 13] += _lg(fed)
    return r


def v6_emote(world, dlt, on):
    """The running errors after this step: the error of prediction itself, its running mean, and two running means of
    its size, which give the progress."""
    d = dlt.clamp(-learner.DCLIP, learner.DCLIP)
    ad = d.abs()
    world.emd = torch.where(on, d, world.emd)
    world.emm = torch.where(on, world.emm + V6["ema"] * (d - world.emm), world.emm)
    world.emf = torch.where(on, world.emf + V6["emf"] * (ad - world.emf), world.emf)
    world.ems = torch.where(on, world.ems + V6["emsl"] * (ad - world.ems), world.ems)
    lp, m = v6_lp(world), world.v6mm
    world.v6mm = torch.stack(
        [
            torch.minimum(m[0], world.emd.min()),
            torch.maximum(m[1], world.emd.max()),
            torch.minimum(m[2], world.emm.min()),
            torch.maximum(m[3], world.emm.max()),
            torch.minimum(m[4], lp.min()),
            torch.maximum(m[5], lp.max()),
        ]
    )


def v6_q5(v):
    """[smallest, quarter, median, three quarters, largest] of a tensor (None when empty)."""
    return (
        [
            round(float(x), 4)
            for x in torch.quantile(v.float().flatten(), torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=v.device))
        ]
        if v.numel()
        else None
    )


def v6_tick(world, t, steps, R2, a, r, dlt, lp, fed, e0, af, died, on):
    """The ledger of the rewards, and four times in a run one line about the state of the bodies (record)."""
    world.v6f[:, 6] += r.double()
    if t in [steps * k_ // 4 for k_ in (1, 2, 3, 4)]:
        c2, ca = world.v6n[R2].sum(0), world.v6n.sum(0)
        p2, pa = (
            (world.v6q[-1]["cum_r2"], world.v6q[-1]["cum_all"])
            if world.v6q
            else ([0] * len(V6_COLS), [0] * len(V6_COLS))
        )
        q = dict(
            step=t,
            cnt_r2=[int(x) - y for x, y in zip(c2.tolist(), p2)],
            cnt_all=[int(x) - y for x, y in zip(ca.tolist(), pa)],
            cum_r2=[int(x) for x in c2.tolist()],
            cum_all=[int(x) for x in ca.tolist()],
            em=[round(float(x), 5) if math.isfinite(float(x)) else None for x in world.v6mm.tolist()],
            energy_r2=v6_q5(world.energy[R2]),
            F_r2=v6_q5(world.F[R2]),
            bx=[int(x_) for x_ in world.bxn.sum(0).tolist()],
            tkk=float(world.tkgk.float().mean()),
        )
        world.v6q = world.v6q + [q]
        world.v6mm = torch.tensor([float("inf"), -float("inf")] * 3, device=dev)
        print("v6q", json.dumps(q), flush=True)


def ctx_view(senses, world):
    """[n, 8] the colours of the view, read as good or bad by what the body remembers of the rule."""
    v = senses.opp_view()
    return v.flatten(1)


def fam_feat(img):
    """fam_feat0 from what is kept of the picture."""
    if _live() and _whole(img):

        def read():
            b_ = _bands(img)
            v = torch.cat([b_[2], b_[5]], -1)
            return v, v.norm(dim=-1) > 0.5

        return _keep(_KEPT.pic, "fam", (img,), None, read)
    return fam_feat0(img)


def fam_feat0(img):
    """([n, 3, 6], [n, 3]) the colours of both bands of each patch before they are sorted into hues, and is there a
    coloured band at all. This is what novelty is judged by."""
    I = img.detach().float()
    vs = []
    for r0, r1 in (NM_UP, NM_LO):
        p = torch.stack([I[:, :, r0:r1, c0:c1].mean((2, 3)) for c0, c1 in FOV_C], 1)
        o = p - p.mean(-1, keepdim=True)
        nr = o.norm(dim=-1, keepdim=True)
        vs.append(torch.where(nr > 1e-4, o / nr.clamp(min=1e-4), torch.zeros_like(o)))
    v = torch.cat(vs, -1)
    return v, v.norm(dim=-1) > 0.5


def fam_near(v, P, C):
    """(the nearest stored pattern [n, m], how often it was seen [n, m]; 0 when none is within FAM_R)."""
    d = (v[:, :, None, :] - P[:, None, :, :]).norm(dim=-1)
    d = torch.where(C[:, None, :] > 0, d, torch.full_like(d, float("inf")))
    dm, k = d.min(-1)
    return k, torch.where(dm < FAM_R, C.gather(1, k), torch.zeros_like(dm))


def fam_pure(v, pr, P, C):
    """One look at the middle patch: all counts fade a little; a known pattern gains 1, an unknown one takes the
    place of the least seen. Returns (P, C)."""
    C = C * FAM_KEEP
    k, c = fam_near(v[:, None], P, C)
    hit = c[:, 0] > 0
    k = torch.where(hit, k[:, 0], C.argmin(1))
    oh = torch.nn.functional.one_hot(k, C.shape[1]).bool() & pr[:, None]
    return torch.where((oh & ~hit[:, None])[..., None], v[:, None, :], P), torch.where(
        oh, torch.where(hit[:, None], C + 1, torch.ones_like(C)), C
    )


def fam_block(world, img):
    """fam_block0's answer, kept for the step."""
    if _live() and _whole(img):
        return _keep(_KEPT.pic, "famb", (img, world.famP, world.famC), None, lambda: fam_block0(world, img))
    return fam_block0(world, img)


def fam_block0(world, img):
    """[n, 3] how new each patch is: 1 for a pattern never seen, near 0 for a familiar one, 0 for grey."""
    v, pr = fam_feat(img)
    c = fam_near(v, world.famP, world.famC)[1]
    return T2FAM * pr.float() * FAM_C0 / (FAM_C0 + c)


def fam_update(world, img):
    """Once per step, after the feed: what the middle patch shows enters the novelty memory."""
    v, pr = fam_feat(img)
    world.famP, world.famC = fam_pure(v[:, 1], pr[:, 1], world.famP, world.famC)
