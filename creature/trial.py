"""The small rules of one trial: which cup hides the fruit, how the cups are swapped, which kind of scene comes, what
a move costs and what a bite is worth."""

import math
import torch
from .knobs import (
    C, E_MAX, FDR, FSPA, K_A12, MAND_T0, NM_GREY, NM_PLW, NM_Q, NM_SHUF, NM_SIL, NM_T0, OP_DT, OP_KP, OP_PAIR,
    OP_RF, PLROW, TP, TPB, TPENV, TPFRZ, TPINN, TP_COLB, TP_FAM0, TP_ISD, TP_NUA0, TP_P, TP_RF, TP_RN, TP_S, TURN,
    T_SILH, V1_EDGE, V6, _namp, _nu1, _nu2, dev, food_val
)  # fmt: skip
from .cache import _KEPT, _ar, _calm, _keep, _lg, _live, _ph_is


def cg_scene(world):
    """cg_scene0's answer, kept for the step."""
    if _live() and _calm(world):
        return _keep(
            _KEPT.d,
            "scene",
            (world.oact, world.lk, world.lkk),
            bool(int(world.nt87) >= T_SILH),
            lambda: cg_scene0(world),
        )
    return cg_scene0(world)


def cg_scene0(world):
    """([n] the bodies on a frame that asks them to speak, [n] the bodies in a scene without pay). Asking: the two
    frames in which the body says which cup to take, and the two answer frames of a question. Without pay: a free
    stretch, the silence at the end, an observer's scene."""
    lk = world.lk
    off = ((world.oact == K_A12) & (lk < 0)) | bool(
        int(world.nt87) >= T_SILH or world.apo is not None or world.bso is not None
    )
    on = (((world.oact == 5) & (lk < 0)) | ((world.lkk == 5) & (lk >= 3) & (lk <= 4))) & ~off
    return on, off


def cg_rest(world, F0, rest):
    """A body the caregiver has just answered recovers more from a rest step, for a few steps. An off scene drops
    this credit."""
    off = cg_scene(world)[1]
    has = world.cgrt > 0
    g, drop = has & rest & ~off, has & off
    world.F = (world.F - (V6["fl"] * F0) * g.float()).clamp(0, 1)
    left = torch.where(g | drop, 0, (world.cgrt - 1).clamp(min=0))
    world.cgc[:, 9] += g.long()
    world.cgc[:, 10] += drop.long()
    world.cgc[:, 11] += (has & ~g & ~drop & (left == 0)).long()
    world.cgrt = left


def plw_word(fs, arm, hs):
    """The place word the caregiver says for slot fs (left, middle, right). arm: arm 1 hears a random slot's word hs,
    arm 2 hears nothing."""
    w = torch.where((arm == 1) | bool(NM_SHUF), NM_PLW[hs], NM_PLW[fs])
    return torch.where((arm == 2) | bool(NM_SIL), -1, w)


def plw_trial(world, b, lf, ds, fs, c, arm, clp):
    """Some name trials become place trials: the caregiver says where the fruit is, not what the cup is called. b the
    bodies that start a trial, fs the fruit's slot, c the quad's count. No reward is added."""
    rw = sum(int(int(world.nt87) >= e_) for e_ in V1_EDGE)
    el = lf & ~ds & (world.oact[b] == 3) & torch.full_like(lf, bool(world.nmon) and rw >= PLROW)
    sel = el & world.PLW_SEL[b % NM_Q, c]
    off = cg_scene(world)[1][b]
    pl = sel & ~off
    w = plw_word(fs, arm, world.PLW_W[b % NM_Q, c])
    world.plwc[b, 0] += pl.long()
    world.plwc[b, 1] += (pl & (w >= 0)).long()
    world.plwc[b, 2] += (sel & off).long()
    world.plwc[b, 3] += (pl & (w == NM_PLW[fs])).long()
    for k_ in range(3):
        world.plwc[b, 4 + k_] += (pl & (w == NM_PLW[k_])).long()
    world.plwf[b] = pl
    return torch.where(pl, w, clp)


def plw_qd(world, p_, c_):
    """The check that a quad heard the same clip must not count place trials, where the arms hear different words by
    design: those are held against the clips expected of each arm. Returns (p_, c_, misses)."""
    nq = NM_Q
    pf = world.plwf.view(4, nq)
    arm = torch.arange(4, device=dev)[:, None].expand(4, nq)
    hs = world.PLW_W[torch.arange(nq, device=dev), (world.nlc.view(4, nq)[0] - 1).clamp(min=0)][None].expand(4, nq)
    exp = plw_word(world.ofs.view(4, nq)[0][None].expand(4, nq), arm, hs)
    bad = (pf != pf[0:1]).sum() + (pf & (c_ != exp)).sum() + (pf[2] & (p_[2] != -1)).sum()
    return (
        torch.where(pf & ((arm == 1) | (arm == 2)), p_[0:1].expand(4, nq), p_),
        torch.where(pf, c_[0:1].expand(4, nq), c_),
        bad,
    )


def v6_act(world, a_raw, a, owin):
    """What a chosen action costs. A body at full fatigue cannot turn or bite; skipping ends the trial; moving and
    speaking take effort and raise fatigue, everything else rests. Returns the action the world carries out."""
    F0, ar = world.F, torch.arange(world.n, device=dev)
    exh = F0 >= 1
    acc = ((a >= 1) & (a <= 3)) | world.c6tn  # a turn during a look costs as a move
    drop = acc & exh
    acc = acc & ~exh
    a = torch.where(drop, torch.full_like(a, 4), a)
    # a free stretch takes no skip
    world.v6sk = owin & (a_raw == 4) & ~world.odone & (world.oact != K_A12) & ~torch.as_tensor(world.nopass, device=dev)
    utt = world.vsay | world.vask
    eff = acc | drop  # a move dropped by exhaustion pays its effort and is no rest
    rest = ~eff & ~utt
    world.v6ea = (
        (V6["ca"] * eff.float() + V6["cs"] * utt.float()) * (1 + V6["fk"] * F0) * float(world.nt87 > V6["care"])
    )
    # recovery is a share of the fatigue itself on every rest step; the cost of fatigue is the change of its square
    f_int = (
        F0
        + V6["ft"] * acc.float()
        + V6["fs"] * utt.float()
        - (V6["fl"] * F0) * rest.float()
        - V6["fq"] * F0 * world.v6sk.float()
    ).clamp(min=0)
    world.v6fd = FDR * (f_int * f_int - F0 * F0)
    world.F = (
        F0
        + V6["ft"] * acc.float()
        + V6["fs"] * utt.float()
        - (V6["fl"] * F0) * rest.float()
        - V6["fq"] * F0 * world.v6sk.float()
    ).clamp(0, 1)
    # the extra recovery after an answer
    cg_rest(world, F0, rest)
    world.v6st = torch.stack([F0, acc.float(), utt.float(), drop.float()], -1)
    world.v6n[ar, a_raw.clamp(0, 6)] += 1
    world.v6n[:, 7] += acc.long()
    world.v6n[:, 8] += world.v6sk.long()
    world.v6n[:, 11] += drop.long()
    world.v6n[:, 15] += exh.long()
    world.vsay, world.vask = torch.zeros_like(world.vsay), torch.zeros_like(world.vask)
    world.c6tn = torch.zeros_like(world.c6tn)
    return a


def op_draw(u, kind=None, d=None):
    """[n, 8] trial specs from uniforms u [n, 8]: kind (0 no swap, 1 the fruit's cup is swapped, 2 the other two are,
    3 two swaps), delay, the fruit's slot, the two pairs, the arc of each cup, flip, no cue."""
    ix = lambda v, m: (v * m).long().clamp(max=m - 1)  # noqa: E731
    k = (
        (u[:, 0] >= OP_KP[0]).long() + (u[:, 0] >= OP_KP[1]).long() + (u[:, 0] >= OP_KP[2]).long()
        if kind is None
        else kind
    )
    dd = OP_DT[ix(u[:, 1], 4)]
    a = ix(u[:, 2], 3)
    o = (a + 1 + ix(u[:, 3], 2)) % 3
    p1 = torch.where(k == 1, 2 - (3 - a - o), torch.where(k == 2, 2 - a, torch.where(k == 3, ix(u[:, 3], 3), 0)))
    p2 = torch.where(k == 3, (p1 + 1 + ix(u[:, 4], 2)) % 3, 0)
    inb = (u[:, 5] < 0.5).long() + 2 * (u[:, 6] < 0.5).long()
    z = torch.zeros_like(a)
    return torch.stack([k, dd, a, p1, p2, inb, z, z], -1)


def op_rel(world):
    """op_rel0's answer, kept for the step."""
    if _live():
        return _keep(_KEPT.d, "rel", (world.head, world.oh0), None, lambda: op_rel0(world))
    return op_rel0(world)


def op_rel0(world):
    """[n] where the head points relative to the start of the trial, in turns; slot k is faced at k - 1."""
    return torch.remainder(torch.round((world.head - world.oh0) / TURN).long() + 8, 16) - 8


def op_swap1(s, p):
    """[n] slot s after the swap of pair p (unmoved if s is not in it)."""
    s0, s1 = OP_PAIR[p, 0], OP_PAIR[p, 1]
    return torch.where(s == s0, s1, torch.where(s == s1, s0, s))


def bearing(world, arr=None):
    """[n, K] the signed bearing of every fruit (+ = the side action 1 turns to) and its distance. For the records
    only; it ignores what stands in between."""
    fwd = torch.stack([torch.sin(world.head), torch.cos(world.head)], -1)
    right = torch.stack([torch.cos(world.head), -torch.sin(world.head)], -1)
    v = world.fruit - world.pos[:, None]
    return torch.atan2((v * right[:, None]).sum(-1), (v * fwd[:, None]).sum(-1)), v.norm(dim=-1)


@torch.no_grad()
def name90_seg(world, t):
    """Counts breaches of the schedule: names before their time, calls before theirs, babbling after its end, a name
    trial with a colour clip. All must stay 0."""
    if t == MAND_T0:
        world.nsegb = world.bbn.sum()
    z90_ = torch.zeros((), dtype=torch.long, device=dev)
    world.nseg += torch.stack(
        [
            (world.nmtr | (world.lk >= 0)).sum() if t < NM_T0 else z90_,
            (world.mda >= 0).sum() if t < MAND_T0 else z90_,
            # a small share of trials still babbles after MAND_T0
            z90_,
            (world.nmtr & (world.sgs >= 0)).sum(),
        ]
    )


def nov_hues():
    """[6, 3] six hues that lie between the run's own, for an observer's new cups."""
    return torch.stack(
        [
            NM_GREY
            + _namp * (math.cos(math.radians(30 + 60 * k_)) * _nu1 + math.sin(math.radians(30 + 60 * k_)) * _nu2)
            for k_ in range(6)
        ]
    ).to(dev)


# taste: two kinds of fruit, and a preference for each that is partly innate and partly learned
def tp_balance(p, inn):
    """The innate likings are swapped among the bodies of the first arm until they do not correlate with the kind of
    food each body will be given. The set of values stays the same."""
    m_ = p.shape[0] // 4
    if m_ < 3:
        return inn
    rp_ = p[:m_].double().argsort(stable=True).argsort().double() - (m_ - 1) / 2
    rd_ = (inn[:m_, 1].double() - inn[:m_, 0].double()).argsort(stable=True).argsort().double() - (m_ - 1) / 2
    perm_, den_ = torch.arange(m_), float((rp_ * rp_).sum())
    for _ in range(m_):
        sum_ = float((rp_ * rd_[perm_]).sum())
        if abs(sum_) <= 0.005 * den_:
            break
        cur_ = rd_[perm_]
        # the sum after swapping bodies i, j
        new_ = (sum_ - (rp_[:, None] - rp_[None, :]) * (cur_[:, None] - cur_[None, :])).abs()
        at_ = int(new_.argmin())
        if float(new_.view(-1)[at_]) >= abs(sum_):
            break
        i_, j_ = divmod(at_, m_)
        perm_[[i_, j_]] = perm_[[j_, i_]]
    out_ = inn.clone()
    out_[:m_] = inn[:m_][perm_]
    assert m_ < 64 or abs(float((rp_ * rd_[perm_]).sum())) <= 0.005 * den_, (
        "tpbal: the arm's labels could not be balanced"
    )
    return out_


def tp_labels(seed, n):
    """From the seed alone: p [n] the share of kind B in the caregiver's food of each body, inn [n, 2] its innate
    preference for the kinds A and B."""
    g_ = torch.Generator().manual_seed(int(seed) * 7919 + 61)
    # the same two draws, then balanced
    p_ = TP_P[0] + (TP_P[1] - TP_P[0]) * torch.rand(n, generator=g_)
    return p_, tp_balance(p_, TP_ISD * torch.randn(n, 2, generator=g_))


def tp_u(seed, t, n):
    """[n, 4] the draws of run step t (kind and size of the fruit, kind and size of the caregiver's food), from a
    generator made anew for each step."""
    return torch.rand(n, 4, generator=torch.Generator().manual_seed(int(seed) * 7919 + 1000003 + int(t)))


def tp_init(world, seed):
    """At the start of the run: the labels, the taste memory, the food now shown and the counters."""
    p_, inn_ = tp_labels(seed, world.n)
    world.tplp, world.tpli = p_.to(dev), inn_.to(dev)
    world.tpp = world.tplp.clone()
    world.tpi = world.tpli.clone()
    world.tpfam, world.tpnua = (
        torch.full((world.n, 2), TP_FAM0, device=dev),
        torch.full((world.n, 2), TP_NUA0, device=dev),
    )
    world.tpk, world.tps, world.tpo = (
        torch.zeros(world.n, dtype=torch.long, device=dev),
        torch.ones(world.n, device=dev),
        torch.full((world.n,), -1, dtype=torch.long, device=dev),
    )
    world.tpn, world.tpr, world.tpx = (
        torch.zeros(world.n, 2, 2, dtype=torch.long, device=dev),
        torch.zeros(world.n, 4, dtype=torch.float64, device=dev),
        torch.zeros(world.n, dtype=torch.long, device=dev),
    )


def _colb():
    """The colours of the two kinds on the run's device, made once (read only)."""
    _KEPT.cst["colb"] = torch.tensor(TP_COLB, device=dev)
    return _KEPT.cst["colb"]


def tp_view(world):
    """What the picture of this frame needs to know about the fruit: who sees it, its colour, its radius."""
    m_ = (_ph_is(world, 0)) & (world.lk < 0) & ~world.oblind
    world.tpr[:, 3] += m_.double()
    return m_, torch.where((world.tpk == 1)[:, None], _colb(), C("fruit")), OP_RF * (0.6 + 0.4 * world.tps)


def tp_eat(world, ate, kind, size, unit, e0, r, route):
    """The bodies in ate have just eaten a food of kind [n] and size [n] (route 0 the fruit, 1 the caregiver's food).
    Energy and reward go by size, the preference is added, and the taste memory learns: preference grows with having
    eaten the kind and with how much it fed. Returns r."""
    ar_, f_ = _ar(world.n), ate.float()
    tv_ = (world.tpi + world.tpfam + world.tpnua)[ar_, kind]
    dr_ = f_ * food_val(e0, FSPA >= (1 if route else 2)) * (size - 1)
    rr_ = f_ * TPB * food_val(torch.full_like(e0, E_MAX / 2), FSPA == 2) * tv_
    de_ = f_ * unit * (size - 1)
    r = torch.where(ate, r + dr_ + rr_, r)
    world.energy = torch.where(ate, (world.energy + de_).clamp(max=E_MAX), world.energy)
    world.tpfam = torch.where(
        ate[:, None], world.tpfam + TP_RF * (torch.nn.functional.one_hot(kind, 2).float() - world.tpfam), world.tpfam
    )
    nua_ = world.tpnua.clone()
    nua_[ar_, kind] = nua_[ar_, kind] + TP_RN * (size - nua_[ar_, kind])
    world.tpnua = torch.where(ate[:, None], nua_, world.tpnua)
    world.tpn[ar_, kind, route] += _lg(ate)
    world.tpr[:, :3] += torch.stack([rr_, dr_, de_], -1).double()
    return r


def tp_out(world):
    """The taste part of the end file."""
    return dict(
        knobs=dict(tp=TP, tpenv=TPENV, tpinn=TPINN, tpfrz=TPFRZ, tpb=TPB),
        const=dict(
            rf=TP_RF, rn=TP_RN, isd=TP_ISD, p=list(TP_P), s=list(TP_S), colb=list(TP_COLB), fam0=TP_FAM0, nua0=TP_NUA0
        ),
        p_lab=world.tplp.tolist(),
        inn_lab=world.tpli.tolist(),
        p_used=world.tpp.tolist(),
        inn_used=world.tpi.tolist(),
        fam=world.tpfam.tolist(),
        nua=world.tpnua.tolist(),
        tv=(world.tpi + world.tpfam + world.tpnua).tolist(),
        eats=world.tpn.tolist(),
        sums=world.tpr.tolist(),
        cg_look_left_out=world.tpx.tolist(),
    )
