"""The caregiver: which looks and questions it gives, what it hears, when it feeds, praises or answers, and the
judging of what was said."""

import torch
from .knobs import (
    A11MIX, A12_LEN, A3P, A3Q, A3U, ACW_ACT_T, ATT_EPS, ATT_R, C4BQ, C6, C6_CI, C6_CLS, C6_QD_KEYS, C6_QPL, C6_VAL,
    CGASK, CGCAPN, CGSW, CGXR, CGX_COL, CG_RW, E_MAX, FOV_C, FSPA, K_A12, LK_A11Q, NM87_QD_KEYS, NM88_QD_KEYS,
    NM_ACW, NM_BNAMES, NM_CAPW, NM_CGREC, NM_CGZ, NM_DROPM, NM_HUEW, NM_ISB, NM_ISH, NM_ISU, NM_KEEPM, NM_NAMES,
    NM_PAIRS, NM_PERM, NM_PLW, NM_Q, NM_QP, NM_SHUF, NM_SIL, NM_STW, NM_T0, OP_PRES, PAY11, RSKF, S4HAB_ETA,
    S4HAB_KEEP, S4K, S4ML, TRK_EPS, TRK_TH, T_SILH, UCGX, V1_EDGE, V1_LKN_T, V6, V6_COLS, WHPR, dev, food_val
)  # fmt: skip
from .cache import _BATCH, _KEPT, _ar, _keep, _lg, _live, _looks, _on, _ph_is, _qd_bad, _then
from .trial import cg_scene, plw_qd
from .body import _hue_at, _obj_at, c4m_step, v6_feat, v6_feed, v6_push, v6_q5
from .brain import say2_state, v1c_accept
from .words import (
    _assoc, _clips, _tally, name_hear, nm_cap, nm_kth, say2_hear, say2_pick, v1c_clip, v1c_cls, wh_a3b, wh_told,
    wt_learn, wt_live
)  # fmt: skip


@torch.no_grad()
def cgx_step(world, r):
    """In a free stretch: pays the words of the last frame and sets the pay for the words said on this one. The pay
    goes by the kind of stretch: alone, with the caregiver near, or with a new pattern (none). Never in the silence
    or in an observer's scene. Returns r."""
    ar = _ar(world.n)
    f = world.l3gp.float() * world.cgxpm / (A12_LEN - 1)
    r = r + f * food_val(world.energy, FSPA >= 1).clamp(min=0)
    e_raw = world.energy + V6["food"] * f
    world.energy = e_raw.clamp(max=E_MAX)
    world.v6f[:, 3] += (V6["food"] * f).double()
    world.v6f[:, 4] += (e_raw - world.energy).double()
    world.l3c[:, 2] += _lg(world.l3gp)
    world.cgxn[ar, world.cgxpk.clamp(min=0), 2] += _lg(world.l3gp)
    world.l3gp = torch.zeros_like(world.l3gp)
    world.cgxab = None
    if world.apo is not None or world.bso is not None or int(world.nt87) + 1 >= T_SILH:
        return r
    wall = (world.oact == K_A12) & (world.lk < 0) & (_ph_is(world, 3)) & (world.cgxk >= 0)
    k = world.cgxk.clamp(min=0)
    world.cgxn[ar, k, 0] += _lg(wall)
    world.cgxn[ar, k, 1] += _lg((wall & world.vsay))
    w12 = wall & ~world.t2am.any(1) & (world.cgxk != 2)  # a stretch with a new pattern stays free of pay
    world.l3n = torch.where(w12, world.l3n, 0)
    b = torch.nonzero(w12 & world.vsay)[:, 0]
    if len(b):
        cl = v1c_cls(v1c_hear(world, b, world.s2own[b], torch.rand(world.n, generator=world.l3g).to(dev)[b]))[0]
        ok = cl <= 2
        # understood, but this stretch has had its share
        und_, ok = ok, ok & (world.l3n[b] < CGCAPN)
        world.l3gp[b] = ok
        world.cgxpm[b] = torch.where(world.cgxk[b] == 1, CGXR, 1.0)
        # every paid word, alone and with the caregiver near
        world.cgxpm[b] = UCGX * world.cgxpm[b]
        world.cgxpk[b] = world.cgxk[b]
        world.cgxw[b, world.cgxk[b], CGX_COL.to(dev)[cl.clamp(min=0, max=5)]] += _lg((cl < 5))
        world.l3n[b] += _lg(ok)
        world.l3c[b, 0] += 1
        world.l3c[b, 1] += _lg(ok)
        # understood and not paid
        world.l3c[b, 1] += _lg((und_ & ~ok))
        assert int(world.l3n.max()) <= A12_LEN - 1, "cgx: more than A12_LEN - 1 paid words in a stretch"
    ab = torch.nonzero(wall & world.vsay & (world.cgxk == 1))[:, 0]
    world.cgxab = ab if len(ab) else None
    return r


@torch.no_grad()
def cgx_answer(world, img):
    """When the caregiver sits near and a body has just said a word, the caregiver says the name of the cup in view, or
    nothing if none is."""
    uu = torch.rand(world.n, 8, generator=world.cgxg).to(dev)
    world.cgxcl = torch.zeros_like(world.cgn)
    b = world.cgxab
    world.cgxab = None
    if b is None:
        return
    ref = _obj_at(img, b)
    w = torch.where(
        (world.nref[b] == ref[:, None]).any(1), v1c_name(world, b, ref, uu[b, 5], expo=True), torch.full_like(ref, -1)
    )
    v1c_clip(world, b, w, img, uu, assoc=False)
    world.cgxa[b] += _lg((w >= 0))
    world.cgxcl[b] = (w >= 0).long()  # the hearing has counted it already


@torch.no_grad()
def l3s_step(world, r):
    """Small foods for words in a free stretch: pays those set on the last frame, then sets the ones for the words
    said on this frame. Returns r."""
    # the version by the kind of stretch
    return cgx_step(world, r)


def name_ear_acc(world, rows=None):
    """[n] the share of the caregiver's clips the body's ear takes for the right plan (record). In parts, for memory."""
    x = NM_CGZ[NM_NAMES][:, :, 6:16].reshape(-1, NM_CGZ.shape[-1])
    lab = NM_NAMES[:, None].expand(-1, 50).reshape(-1)
    out = []
    for b0 in range(0, world.n, 64):
        M64 = world.bbm[b0 : b0 + 64].double()
        d = (
            (x.double() ** 2).sum(-1)[None, :, None]
            - 2 * torch.einsum("cd,kpd->kcp", x.double(), M64)
            + (M64**2).sum(-1)[:, None, :]
        )
        ok = ((world.bbc[b0 : b0 + 64] > 0) & NM_KEEPM)[:, None, :]
        p = torch.where(ok, d, torch.full_like(d, float("inf"))).argmin(-1)
        out.append(((p == lab[None]) & ok.any(-1)).float().mean(1))
    return torch.cat(out)


def name87_ear(world):
    """At the last waiting frame of a name trial the clip reaches the body, and its own ear says which plan it was
    (world.nph; -1 nothing). Returns None or (b, plan, heard, voice, repeat, p_hat)."""
    e2_ = OP_PRES + 4 * world._onsw() + world.otd
    # in a covered-cup trial the words come before the cups are covered
    e2_ = torch.where(world.a11k > 0, OP_PRES, e2_)
    last_ = world.nmtr & (world.otc == e2_ - 1)
    frst_ = world.nmtr & world.ndsc & (world.otc == e2_ - 2)  # the first word of a description trial
    arr = last_ | frst_
    if not bool(arr.any()):
        return None
    b = torch.nonzero(arr)[:, 0]
    pl = torch.where(frst_[b], world.nclp0[b], world.nclp[b])
    hear = pl >= 0
    vv, rr = world.nj[b] // 10, 6 + world.nj[b] % 10
    x = NM_CGZ[pl.clamp(min=0), vv, rr]
    if world.npo is not None:
        q, pm = world.ocur[b].clamp(min=0), world.ocur[b] >= 0
        x, hear = torch.where(pm[:, None], world.npo[2][b, q], x), torch.where(pm, world.npo[3][b, q], hear)
    ph_ = torch.where(hear, name_hear(x, world.bbm[b], world.bbc[b]), -1)
    # a clip reached the ear
    world.cgn[b] += _lg(hear)
    world.nph[b] = ph_
    # a clip through the ear moves the buffer one place
    v6_push(world, b[hear], ph_[hear])
    return b, pl, hear, vv, rr, ph_, frst_[b]


@torch.no_grad()
def name87_step(world, img, t):
    """One step of the name trials: babbling, hearing (name87_ear), and the counters, among them how many bodies
    differ from the first of their quad in what the quad must share."""
    if t == NM_T0:  # how good the body's ear is when the names begin (record)
        world.nacc0 = name_ear_acc(world)
    I = img.detach().float()
    e_ = torch.relu(I[:, 0] - torch.maximum(I[:, 1], I[:, 2]))
    tot = torch.stack([e_[:, ATT_R[0] : ATT_R[1], c0:c1].sum((1, 2)) for c0, c1 in FOV_C], 1).sum(1)
    world.natt += ((world.nmtr | (world.lk >= 0)) & (tot > ATT_EPS)).sum()
    # does this picture write to the tracking map?
    tw_ = torch.relu(I[:, 0] - (I[:, 1] + I[:, 2]) / 2 - TRK_TH).sum((1, 2)) > TRK_EPS
    km_ = (world.nmtr, ~world.nmtr & world.oblind, ~world.nmtr & ~world.oblind)
    # look frames count apart
    km_ = tuple(m_ & (world.lk < 0) for m_ in km_) + (world.lk >= 0,)
    world.ntw += torch.stack([(m_ & tw_).sum() for m_ in km_])
    got = name87_ear(world)
    if got is not None:
        b, pl, hear, vv, rr, ph_, fr_ = got
        ds_ = world.ndsc[b]
        world.nnm[b] += _lg((hear & ~ds_))
        world.nbx[b] += _lg((hear & ~ds_ & (ph_ < 0)))
        # the words of a description trial, and the babbling on its first frame (record)
        world.dnm[b] += _lg((hear & ds_))
        world.dbx[b] += _lg((hear & ds_ & (ph_ < 0)))
        lf_, tg_ = (world.ocur[b] < 0) & ~torch.full_like(ds_, bool(NM_SIL)), world.ntgt[b].clamp(min=0)
        world.aseg[7] += (
            lf_ & ((fr_ & (pl != NM_HUEW[NM_PAIRS[tg_, 0]])) | (~fr_ & ds_ & (pl != NM_HUEW[NM_PAIRS[tg_, 1]])))
        ).sum()
        world.dcnt[2] += (fr_ & world.obab[b] & (world.otc[b] == OP_PRES + 4 * world._onsw()[b])).sum()
        # voices 0-4 and repeats 6-15 are those of the run; the rest is kept for tests
        world.nlkho += (hear & ((vv >= 5) | (rr < 6) | (rr > 15))).sum()
        world.noov += (hear & NM_DROPM[pl.clamp(min=0)]).sum()
    if world.nrim is not None:
        sb = world.nrsb
        wf = (
            world.nmtr[sb]
            & (world.otc[sb] == OP_PRES + 4 * world._onsw()[sb] + world.otd[sb])
            & ((world.nlc[sb] - 1) % 100 == 0)
        )
        if bool(wf.any()):
            world.nrim.append(
                (
                    t,
                    sb[wf].cpu(),
                    (world.nlc[sb[wf]] - 1).cpu(),
                    (I[sb[wf]].clamp(0, 1) * 255).round().to(torch.uint8).cpu(),
                )
            )
    nd = _qd_bad(world, NM87_QD_KEYS, NM_Q)
    p_, c_ = world.nph.view(4, NM_Q), world.nclp.view(4, NM_Q)
    world.nqd += nd + (p_[3] != p_[0]).sum() + (c_[3] != c_[0]).sum()


@torch.no_grad()
def name88_look(world, img, t):
    """The look: between trials the caregiver points at one of three cups and names it. Frame 0 shows the cups, on frame
    1 the caregiver picks one, on frame 2 the head turns to it, on frame 3 the name is heard and enters the memory of
    names, frame 4 is rest. The arms: a random name for some cups in arm Hs, silence in arm N. The [n, 4] draw is made
    at every call."""
    u = torch.rand(world.n, 4, generator=world.nlg, device=dev)[world.sgpe]
    lk, Q = world.lk, NM_Q
    world.nlp4 += ((lk >= 0) & (world._ophase() != 4)).sum()
    lv6_ = world.lkk <= 3  # the question looks are handled in v1c_step
    lks_ = _looks(world)
    if any(k_ * 16 + 1 in lks_ for k_ in range(4)) if lks_ is not None else bool(((lk == 1) & lv6_).any()):
        b = torch.nonzero((lk == 1) & lv6_)[:, 0]
        arm = b // Q
        # only a cup whose colours can be described; none: a silent look
        kk6_ = world.lkk[b]
        d7_ = kk6_ == 3
        sl, _, none6_ = nm_cap(world, b, u[b, 0], allow=~NM_ISH[world.nref[b]] | ~d7_[:, None])
        ref = world.nref[b].gather(1, sl[:, None])[:, 0]
        isb = NM_ISB[ref]
        right, rnd = NM_PERM[ref], NM_BNAMES[(u[b, 2] * 12).long().clamp(max=11)]
        hs = (arm == 1) | bool(NM_SHUF)
        clp = torch.where(hs & isb, rnd, right)
        clp = torch.where((arm == 2) | bool(NM_SIL), -1, clp)
        m6_, m56_ = torch.ones_like(isb), torch.ones_like(isb)  # the looks the counters below count
        # a cup that must not be learned gets a random wrong name; a describing look says the upper then the lower
        # colour; a silent look keeps the head on the middle cup
        sil7_ = d7_ & none6_
        iu_ = NM_ISU[ref] & ~d7_
        rr6_ = (u[b, 3] * 29).long().clamp(max=28)
        rr6_ = rr6_ + _lg((rr6_ >= ref))
        clp = torch.where(iu_ & (clp >= 0), NM_PERM[rr6_], clp)
        hue6_ = NM_HUEW[NM_PAIRS[ref]]
        sh6_ = ((arm == 1) | bool(NM_SHUF))[:, None]
        w7_ = torch.where(sh6_, NM_HUEW[(u[b, 2:4] * 6).long().clamp(max=5)], hue6_)
        w7_ = torch.where(((arm == 2) | bool(NM_SIL) | sil7_)[:, None], -1, w7_)
        clp, clp1_ = torch.where(d7_, w7_[:, 0], clp), torch.where(d7_, w7_[:, 1], -1)
        world.nlclp1[b] = clp1_
        world.ndue[b] += (clp >= 0).long() + (clp1_ >= 0).long()
        world.dcnt[0] += sil7_.sum()
        world.dcnt[1] += (d7_ & sh6_[:, 0] & (w7_ == hue6_).all(1)).sum()
        world.dcnt[5] += (iu_ & (clp >= 0)).sum()
        world.aseg[6] += (iu_ & (clp == right) & (clp >= 0)).sum()
        world.aseg[0] += (d7_ & NM_ISH[ref] & (clp >= 0)).sum()
        m6_, m56_ = ~d7_ & ~iu_, ~d7_
        world.nlj[b] = (world.nlj[b] + 1 + (u[b, 1] * 49).long().clamp(max=48)) % 50
        # the caregiver names without pointing, or says nothing: the head stays on the middle cup
        world.nT[b], world.nhd[b], world.nlclp[b] = sl, torch.where((kk6_ == 2) | sil7_, 1, sl), clp
        world.nhist[b, world.nhn[b] % NM_CAPW] = ref
        world.nhn[b] += 1
        world.nlkB[b] += _lg((isb & m56_))
        world.nhsame[b] += _lg((hs & isb & m56_ & (clp == right)))
        world.nhsb += (
            (clp >= 0) & m6_ & ((~isb & (clp != right)) | (isb & ~(clp[:, None] == NM_BNAMES[None]).any(1)))
        ).sum()
    for fr6_ in (3, 4):  # the second word of a describing look goes the same way
        if lks_ is not None and not (any(k_ * 16 + 3 in lks_ for k_ in range(4)) if fr6_ == 3 else 3 * 16 + 4 in lks_):
            continue
        b = torch.nonzero(((lk == 3) & lv6_) if fr6_ == 3 else ((lk == 4) & (world.lkk == 3) & (world.nlclp1 >= 0)))[
            :, 0
        ]
        if len(b) == 0:
            continue
        pl = world.nlclp[b] if fr6_ == 3 else world.nlclp1[b]
        hear = pl >= 0
        vv, rr = world.nlj[b] // 10, 6 + world.nlj[b] % 10
        x = NM_CGZ[pl.clamp(min=0), vv, rr]
        ph_ = torch.where(hear, name_hear(x, world.bbm[b], world.bbc[b]), -1)
        # a clip reached the ear
        world.cgn[b] += _lg(hear)
        ha89_, ca89_ = _assoc(world.nH[b], world.nHc[b], ph_, torch.cat([_hue_at(img, b), v6_feat(world)[b]], -1))
        world.nH[b], world.nHc[b] = ha89_, ca89_
        ref = world.nref[b].gather(1, world.nT[b][:, None])[:, 0]
        if fr6_ == 3:
            world.nlph[b] = ph_
        else:
            world.nlph1[b] = ph_
        # a look's clip goes through the same ear
        v6_push(world, b[hear], ph_[hear])
        world.nlnm[b] += _lg(hear)
        world.nlbx[b] += _lg((hear & (ph_ < 0)))
        k6l_ = world.lkk[b]
        if fr6_ == 3:
            world.nlkn[b, ref] += (hear & (k6l_ <= 2)).long()
        # how often the cup in view was not the named one; silent looks count apart
        if fr6_ == 3:
            mid6_ = _obj_at(img, b) == ref
            world.nmis[b] += _lg((hear & (k6l_ != 2) & ~mid6_))
            world.dcnt[3] += (hear & (k6l_ == 2) & mid6_).sum()
            world.dcnt[4] += (k6l_ == 2).sum()
        # voices 0-4 and repeats 6-15 are those of the run; the rest is kept for tests
        world.nlkho += (hear & ((vv >= 5) | (rr < 6) | (rr > 15))).sum()
        world.noov += (hear & NM_DROPM[pl.clamp(min=0)]).sum()
        # the looks of the sample bodies (record)
        if fr6_ == 3 and world.nrlk is not None and bool((lk[world.nrsb] == 3).any()):
            sb = world.nrsb[lk[world.nrsb] == 3]
            world.nrlk.append(
                (
                    t,
                    sb.cpu(),
                    world.nref[sb].gather(1, world.nT[sb][:, None])[:, 0].cpu(),
                    world.nlclp[sb].cpu(),
                    world.nlph[sb].cpu(),
                )
            )
    nd = _qd_bad(world, tuple(k_ for k_ in NM88_QD_KEYS if k_ != "nhd"), Q)
    for k_ in ("nhd",):
        x_ = getattr(world, k_).reshape(4, Q, -1)
        if k_ == "nhd":  # in the look where the body asks, every body turns its own head
            x_ = torch.where((world.lkk == 6).view(4, Q, 1), x_[0:1].expand_as(x_), x_)
        nd = nd + (x_ != x_[0:1]).any(-1).sum()
    p_, c_, lp_, lc_ = world.nph.view(4, Q), world.nclp.view(4, Q), world.nlph.view(4, Q), world.nlclp.view(4, Q)
    # a place trial is held against the clips expected of each arm
    p_, c_, nd_pl_ = plw_qd(world, p_, c_)
    nd = nd + nd_pl_
    world.nqd += (
        nd + (p_ != p_[0:1]).sum() + (c_ != c_[0:1]).sum() + (lp_[3] != lp_[0]).sum() + (lc_[3] != lc_[0]).sum()
    )
    # the second word of a describing look
    world.nqd += (world.nlph1.view(4, Q)[3] != world.nlph1.view(4, Q)[0]).sum() + (
        world.nlclp1.view(4, Q)[3] != world.nlclp1.view(4, Q)[0]
    ).sum()


def v1c_hear(world, b, sp, u):
    """[k] the plan the caregiver's ear hears when body b says plan sp (sp < 0: -1)."""
    return torch.where(sp >= 0, NM_CGREC[sp.clamp(min=0), world.nvoice[b], 6 + (u * 48).long().clamp(max=47)], -1)


def v1c_parse(h):
    """What the caregiver understands of the two words h [k, 2]: nm the cup named, c1 and c2 the colours said, pl the
    place, st the state word, nq the number of question words (-1 where there is none)."""
    cl, va = v1c_cls(h)

    def first(m):
        return torch.where(m.any(1), va.gather(1, m.long().argmax(1)[:, None])[:, 0], -1)

    mc = cl == 1
    return dict(
        nm=first(cl == 0),
        c1=first(mc),
        c2=torch.where(mc.all(1), va[:, 1], -1),
        pl=first(cl == 2),
        st=first(cl == 3),
        nq=(cl == 4).sum(1),
    )


def v1c_name(world, b, ref, u, expo):
    """[k] the name the caregiver says for cup ref to the bodies b (-1 silent). A cup that must not be learned gets a
    wrong name; with expo the arms differ as in a look; else the right name."""
    arm = b // NM_Q
    rr = (u * 29).long().clamp(max=28)
    p = torch.where(NM_ISU[ref], NM_PERM[rr + (rr >= ref).long()], NM_PERM[ref])
    if expo:
        p = torch.where(((arm == 1) | bool(NM_SHUF)) & NM_ISB[ref], NM_BNAMES[(u * 12).long().clamp(max=11)], p)
        p = torch.where(arm == 2, -1, p)
    return torch.where(torch.full_like(p, bool(NM_SIL), dtype=torch.bool), -1, p)


def v1c_give(world, m, src):
    """Food for the bodies m, given at the next v1c_step, so the reward follows the word. src: 1 asked for a cup, 2
    what, 3 where, 4 how, 5 the covered cup."""
    assert not bool((world.c6gp & m).any()), "a pending food set twice"
    okf = ((world.oact == 5) & (_ph_is(world, 0)) & (world.otc == 1) & (world.lk < 0)) | (
        ((world.lkk == 5) | (world.lkk == LK_A11Q)) & (world.lk == 4)
    )
    world.c6v[0] += (m & ~okf).sum()
    world.c6gp = world.c6gp | m
    world.c6gv[:, src] += _lg(m)


def v1c_state(world):
    """v1c_state0's answer, kept for the step."""
    if _live():
        return _keep(_KEPT.d, "state", (world.energy, world.F), None, lambda: v1c_state0(world))
    return v1c_state0(world)


def v1c_state0(world):
    """[n, 4] what the caregiver sees of a body: hungry, full, tired, fresh. The only place where the caregiver reads
    its energy and fatigue."""
    e, F = world.energy, world.F
    return torch.stack([e < C6["eh"], e > C6["ef"], F > C6["ft"], F < C6["ff"]], -1)


def v1c_stw(el, ax):
    """[k] the state word the caregiver uses (0-3, -1 none): the first axis ax if it is clear, else the other."""
    we = torch.where(el[:, 0], 0, torch.where(el[:, 1], 1, -1))
    wf = torch.where(el[:, 2], 2, torch.where(el[:, 3], 3, -1))
    return torch.where(ax, torch.where(we >= 0, we, wf), torch.where(wf >= 0, wf, we))


def v1c_pick3b(P, nref, u):
    """The body said which cup to take: the caregiver takes a cup that fits the words (a name, or one or two colours), a
    random fitting one if several do, any cup if none does."""
    hu = NM_PAIRS[nref]
    nm, c1, c2 = P["nm"], P["c1"], P["c2"]
    mc = (hu[..., 0] == c1[:, None]) & ((c2 < 0)[:, None] | (hu[..., 1] == c2[:, None]))
    M = torch.where((nm >= 0)[:, None], nref == nm[:, None], mc & (c1 >= 0)[:, None])
    has = M.any(1)
    return torch.where(
        has, nm_kth(torch.where(has[:, None], M, torch.ones_like(M)), u), (u * 3).long().clamp(max=2)
    ), ~has


def v1c_judge9(q, P, refT, T, el):
    """[k] is the answer right? what: a name must be the cup's, else the colours must be; where: the place word; how:
    the state word must hold now."""
    hu = NM_PAIRS[refT]
    what = torch.where(
        P["nm"] >= 0, P["nm"] == refT, (P["c1"] >= 0) & (P["c1"] == hu[:, 0]) & ((P["c2"] < 0) | (P["c2"] == hu[:, 1]))
    )
    how = (P["st"] >= 0) & el.gather(1, P["st"].clamp(min=0)[:, None])[:, 0]
    return torch.where(q == 0, what, torch.where(q == 1, P["pl"] == T, how))


def pay11_set(world, b, st, ok, spent):
    """The pay for the answer to 'how are you' at a covered cup: right, "I do not know", silence and wrong are paid
    differently. Counted by the true state and the word said."""
    el, mute = v1c_state(world)[b], world.c6ns[b] == 0
    c_ = torch.where(ok, 0, torch.where(mute, 1, torch.where(st < 0, 2, 3)))
    c_ = torch.where(~el.any(1), 4, torch.where(mute & spent, 5, c_))
    world.pay11p[b] = torch.tensor(PAY11 + (0.0, 0.0), device=b.device)[c_]
    world.pay11c[b, c_] += 1
    world.pay11w[b] += el[:, :, None].long() * torch.nn.functional.one_hot(torch.where(st >= 0, st, 4), 5)[:, None]


def plain_v1c_say(world, go, k, img, u):
    """The bodies go say their word: the word is chosen, the caregiver's ear hears it, the body hears itself."""
    return v1c_say1(world, go, k, img, u)


def v1c_say1(world, go, k, img, u):
    """The bodies go say their word; those that really said one are found once."""
    said = torch.zeros_like(go)
    b = torch.nonzero(go)[:, 0]
    if len(b) == 0:
        return said
    sp = say2_pick(world, b, img)
    sd = sp >= 0
    at = torch.nonzero(sd)[:, 0]
    bs, ps, kb = b[at], sp[at], k[b][at]
    world.c6n[b, C6_CI["sil"]] += ~sd
    world.vsay[bs] = True
    world.v6n[bs, 10] += 1
    world.c6h[bs, kb] = v1c_hear(world, bs, ps, u[bs, 4])
    world.c6ns[bs] += 1
    world.c6clp[bs] = ps
    said[bs] = True
    say2_hear(world, bs, ps)
    cg_respond(world, bs, ps, k, img, u)
    return said


def cg_respond(world, b, sp, k, img, u):
    """The caregiver answers the bodies b."""
    return cg_respond1(world, b, sp, k, img, u)


def cg_respond1(world, b, sp, k, img, u):
    """The caregiver answers what a body said: the caregiver repeats the right word after a right answer, corrects a
    wrong one, and answers a question."""
    fr_ = ~world.cgdn[b]
    world.cgdup = world.cgdup + (~fr_).sum()
    at = torch.nonzero(fr_)[:, 0]
    b, sp = b[at], sp[at]
    if len(b) == 0:
        return
    world.cgdn[b] = True
    on, off = cg_scene(world)
    m, arm, kb = on[b], b // NM_Q, k[b]
    el_, oa_, lk_, kk_, q_, sy_ = (
        v1c_state(world)[b],
        world.oact[b],
        world.lk[b],
        world.lkk[b],
        world.c6q[b],
        world.sysl[b],
    )
    hd = world.c6h[b, kb]
    hdc, got = hd.clamp(min=0), hd >= 0
    hcl = C6_CLS[hdc]
    hs = m & got & (hcl == 3)
    cols, adds = [0, 1], [m, ~m]
    w = torch.full_like(b, -1)
    ans_ = (kk_ == 5) & (lk_ >= 3) & (lk_ <= 4)
    pay = world.v2bp[b, 0]
    w = torch.where(hs, hd, w)
    hun, tir = hs & (hd == NM_STW[0]), hs & (hd == NM_STW[2])
    hun, tir = hun & el_[:, 0], tir & el_[:, 2]
    a3f_ = (oa_ == 5) & (lk_ < 0)
    a3f_ = a3f_ | ans_
    hun, tir = hun & ~a3f_, tir & ~a3f_
    world.cgfp[b] = world.cgfp[b] | hun
    world.cgrt[b] = torch.where(tir, CG_RW, world.cgrt[b])
    cols, adds = cols + [5, 8], adds + [hun, tir]
    wi_ = (hd[:, None] == NM_STW[None]).long().argmax(1)
    ok_ = hs & el_.gather(1, wi_[:, None])[:, 0]
    ok_ = ok_ & ~a3f_
    pay = pay + CGSW * ok_.float()
    world.v2bc[b, 0] += ok_
    a9h_ = ans_ & (q_ == 2)
    el4_ = world.s4el[b]
    ok4_ = hs & a9h_ & el4_.gather(1, wi_[:, None])[:, 0]
    h0f_ = world.c6h[b, 0]
    ok4_ = ok4_ & ~((lk_ == 4) & (h0f_ >= 0) & (C6_CLS[h0f_.clamp(min=0)] == 3))
    hb4_ = world.s4hab[b, wi_]
    pay = pay + S4K * ok4_.float() * (1 - hb4_)
    world.s4hab[b, wi_] = torch.where(ok4_, hb4_ + S4HAB_ETA * (1 - hb4_), hb4_)
    world.s4kc[b] += ok4_
    tg_ = world.ntgt[b]
    col_, pair_ = m & (oa_ == 5) & (lk_ < 0) & got & (tg_ >= 0) & (hcl == 1), NM_PAIRS[tg_.clamp(min=0)]
    val_ = C6_VAL[hdc]
    pay = pay + A3P * (col_ & (kb == 0) & (val_ == pair_[:, 0])).float()
    pay = pay + A3Q * (col_ & (kb == 1) & (val_ == pair_[:, 1])).float()
    world.v2bp[b, 0] = pay
    rc = torch.zeros_like(m)
    st_ = m & (sy_ >= 4)
    sw = v1c_stw(el_, sy_ < 6)
    rc = st_ & (sw >= 0)
    wr = NM_STW[sw.clamp(min=0)]
    w = torch.where(rc, wr, w)
    cols, adds = cols + [3, 4], adds + [rc, st_ & (sw < 0)]
    cols, adds = cols + [2], adds + [hs & ~rc]
    _tally(world.cgc, b, tuple(cols), adds)
    w = torch.where((w >= 0) & ((arm == 1) | bool(NM_SHUF)), NM_STW[(u[b, 5] * 4).long().clamp(max=3)], w)
    w = torch.where((arm == 2) | bool(NM_SIL), -1, w)
    hear = w >= 0
    world.s4pc[b] += rc & hear & ~hs & (kk_ == 5) & (lk_ == 3) & (q_ == 2)
    assert not bool((hear & (off[b] | (C6_CLS[w.clamp(min=0)] != 3))).any()), (
        "an answer in an off scene, or not a state word"
    )
    at = torch.nonzero(hear)[:, 0]
    if len(at) == 0:
        return
    bh, ra_, wh_ = b[at], rc[at], w[at]
    stc = say2_state(world.nH[bh], world.nHc[bh])[0].flatten(1)
    if _BATCH.on:  # the corrected bodies as a mask
        ph = v1c_clip(world, bh, wh_, img, u, assoc=ra_)
    else:
        ph = torch.full_like(bh, -1)
        for as_ in (False, True):
            s_ = torch.nonzero(ra_ == as_)[:, 0]
            if len(s_):
                ph[s_] = v1c_clip(world, bh[s_], wh_[s_], img, u, assoc=as_)

    def heard(ph):
        world.cgw[bh] = ph
        mt = (stc == ph[:, None]) & (ph >= 0)[:, None] & ra_[:, None]
        ok = mt.any(1)
        world.rcpk[bh] = torch.where(ok, 10 + mt.long().argmax(1), -1)
        world.cgc[bh, 13] += ra_ & ~ok

    _then(ph, heard)


def cg_feed(world):
    """[n] who gets the food set on the last step, now; dropped in a scene without pay."""
    off = cg_scene(world)[1]
    g = world.cgfp & ~off
    world.cgc[:, 6] += _lg(g)
    world.cgc[:, 7] += _lg((world.cgfp & off))
    world.cgfp = torch.zeros_like(world.cgfp)
    return g


def v2b_gain(world, e0=None):
    """[n] small rewards besides food: a skip the world took is paid a share of what a right bite would bring, and
    what the caregiver still owes for a state word or a question is paid now. Dropped in a scene without pay."""
    off = cg_scene(world)[1]
    c, p = world.v2bc, world.v2bp
    g = torch.zeros(world.n, device=dev)
    # a skip may be worth a share of a right bite
    sk = world.v6sk & ~off
    g = g + RSKF * (V6["rd0"] + V6["rd1"] * (1 - e0 / E_MAX).clamp(0, 1)) * sk.float()
    c[:, 6] += _lg(sk)
    c[:, 7] += _lg((world.v6sk & off))
    for j_, (pc_, dc_) in enumerate(((1, 2), (4, 5))):
        has = p[:, j_] > 0
        g = g + p[:, j_] * (has & ~off).float()
        c[:, pc_] += _lg((has & ~off))
        c[:, dc_] += _lg((has & off))
    world.v2bp = torch.zeros_like(p)
    return g


def v2b_ask(world):
    """A body that asked for a name, and was heard, gets a small reward on the next step (once per look)."""
    got = world.vask & (world.lkk == 6) & (world.lk >= 0) & (world.c6as == world.lk) & ~cg_scene(world)[1]
    world.v2bp[:, 1] = world.v2bp[:, 1] + CGASK * got.float()
    world.v2bc[:, 3] += _lg(got)


# action words: the caregiver says "left", "right", "bite" or "skip" and the body does it
def acw_fed(world, gp):
    """The foods for action words set on the last step are among those just given: counts them as fed or lost."""
    b = torch.nonzero(world.acwp >= 0)[:, 0]
    if len(b):
        got, ri = gp[b], world.acwp[b]
        world.acwn[b, ri, 5] += _lg(got)
        world.acwn[b, ri, 6] += _lg((~got))
        world.acwp[b] = -1


def acw_step(world, img, a2, u):
    """Action-word trials. Frame 0: the caregiver says one of four action words (arm Hs a random one, arm N none).
    Frame 1: the body did it: one food, set for the next step. Nothing is written to the memory of names."""
    Q = NM_Q
    off = world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH
    on = world.acwf & (world.lk < 0) & torch.full_like(world.acwf, not off)
    f0, f1 = on & (world.otc == 0), on & (world.otc == 1)
    if bool(f0.any()):
        b = torch.nonzero(f0)[:, 0]
        arm, ri = b // Q, world.acwr[b] - 3
        j = (u[b, 3] * 4).long().clamp(max=3)
        jh = torch.where((arm == 1) | bool(NM_SHUF), (u[b, 5] * 4).long().clamp(max=3), j)
        w = torch.where((arm == 2) | bool(NM_SIL), -1, NM_ACW[jh])
        ph = v1c_clip(world, b, w, img, u, assoc=False)
        world.acwj[b] = j
        world.acwn[b, ri, 0] += 1
        world.acwn[b, ri, 1] += _lg((w >= 0))

        def heard(ph, b=b, ri=ri, w=w):
            world.acwn[b, ri, 2] += _lg(((ph == w) & (w >= 0)))  # the ear heard the right plan

        _then(ph, heard)
    if bool(f1.any()):
        b = torch.nonzero(f1)[:, 0]
        j, ri = world.acwj[b], world.acwr[b] - 3
        assert bool((j >= 0).all()) and bool((ri >= 0).all() and (ri <= 2).all()), (
            "a pair trial's decision frame without its word frame"
        )
        ac = a2[b].clamp(0, 6)
        did = ac == ACW_ACT_T[j]
        world.acwn[b, ri, 3] += 1
        world.acwn[b, ri, 4] += _lg(did)
        world.acwa[b, ri, j, ac] += 1
        m = torch.zeros_like(f1)
        m[b] = did
        assert not bool((world.c6gp & m).any()), "a pending food set twice"
        world.c6gp = world.c6gp | m
        world.acwp[b] = torch.where(did, ri, -1)
        world.nbuf[b] = -1
    for k_ in ("acwf", "acwj"):  # a quad shares the kind of the trial and the word
        x_ = getattr(world, k_).view(4, Q)
        world.nqd += (x_ != x_[0:1]).sum()


@torch.no_grad()
def plain_v1c_step(world, img, t, a2, r):
    """The turn of the caregiver, after the body has chosen its action a2 on the picture img. First the food the
    caregiver set on the last step is given; then come the scenes: the body says which cup to take, the caregiver names
    places and states, the caregiver asks (what, where, how), the body asks, the caregiver asks about a covered cup.
    Returns (r, the fed bodies)."""
    n, Q, C, ci = world.n, NM_Q, world.c6n, C6_CI
    _BATCH.on, _BATCH.pick, _BATCH.clips = world.alog is None, None, []
    # keep, choose or empty the memory of the covered cup before anybody speaks
    c4m_step(world, img)
    # nobody has been answered on this step yet
    world.cgdn = torch.zeros_like(world.cgdn)
    # the body's state before the first answer frame of a question: nothing has been paid yet
    s4f_ = (world.lkk == 5) & (world.lk == 3)
    world.s4el = torch.where(s4f_[:, None], v1c_state(world), world.s4el)
    # (record)
    world.s4ec = torch.where(s4f_[:, None], torch.stack([world.energy, world.F], -1), world.s4ec)
    # the caregiver's habit toward each state word fades (halved every S4HAB_HALF steps)
    world.s4hab = world.s4hab * S4HAB_KEEP
    gp = world.c6gp
    r = v6_feed(world, gp, r)
    world.c6gp = torch.zeros_like(gp)
    # the pay for the last 'how' answer, once
    r = r + world.pay11p
    world.pay11p = torch.zeros_like(world.pay11p)
    # the foods for action words
    acw_fed(world, gp)
    # the food for the last answer
    gq_ = cg_feed(world)
    r = v6_feed(world, gq_, r)
    gp = gp | gq_
    u = torch.rand(n, 8, generator=world.c6g, device=dev)
    u = torch.cat([u[world.sgpe][:, :4], u[:, 4:]], 1)  # columns 0-3 are the quad's, 4-7 the body's
    fit, ph, lk, kk, arm = world.F < 1, world._ophase(), world.lk, world.lkk, _ar(n) // Q
    tu_ok, ak_ok, sy_ok = v1c_accept(world)
    wa_ = (ph == 0) & (world.otc == OP_PRES - 1) & ~world.oblind & (lk < 0)  # the frame of the call for food
    f0 = (kk >= 4) & (kk <= 7) & (lk == 0)
    world.c6hn = torch.where(f0, world.nhn, world.c6hn)
    world.c6h = torch.where(f0[:, None], -1, world.c6h)
    world.c6ns, world.c6ok = torch.where(f0, 0, world.c6ns), world.c6ok & ~f0
    # ---- the body says which cup to take, and the caregiver takes one that fits
    m3 = sy_ok & (world.oact == 5)
    if bool(m3.any()):
        go = m3 & (a2 == 6)
        # only on the frames of this trial, not during a look
        go = go & (world.lk < 0)
        said = v1c_say(world, go & fit, world.otc.clamp(0, 1), img, u)
        world.v6n[:, 11] += _lg((go & ~fit & ~wa_))
        C[:, ci["b3_s1"]] += _lg((said & (world.otc == 0)))
        C[:, ci["b3_s2"]] += _lg((said & (world.otc == 1)))
        bm = torch.nonzero(m3)[:, 0]
        C[bm, ci["b3_mis"]] += _lg(_obj_at(img, bm) != world.ntgt[bm])
        f1 = m3 & (world.otc == 1)
        C[:, ci["b3_tr"]] += _lg(f1)
        dec = f1 & (world.c6ns > 0)
        if bool(dec.any()):
            b = torch.nonzero(dec)[:, 0]
            P = v1c_parse(world.c6h[b])
            pick, rnd = v1c_pick3b(P, world.nref[b], u[b, 6])
            hit = pick == world.ofs[b]
            m = torch.zeros_like(dec)
            m[b] = hit
            # food only for words with a colour in them and no name
            if not (world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH):
                fc_ = m[b] & (P["c1"] >= 0) & (P["nm"] < 0)
                world.a3cc[b] += torch.stack([torch.ones_like(fc_).long(), (m[b] & ~fc_).long()], 1)
                m[b] = fc_
            v1c_give(world, m, 1)
            C[b, ci["b3_nm"]] += _lg((P["nm"] >= 0))
            C[b, ci["b3_c1"]] += _lg(((P["nm"] < 0) & (P["c1"] >= 0)))
            C[b, ci["b3_c2"]] += _lg(((P["nm"] < 0) & (P["c2"] >= 0)))
            C[b, ci["b3_rnd"]] += _lg(rnd)
            C[b, ci["b3_hit"]] += _lg(hit)
            k0, k1 = v1c_cls(world.c6h[b, 0])[0], v1c_cls(world.c6h[b, 1])[0]
            world.c6t9[3].index_put_((k0, k1, torch.zeros_like(k0)), torch.ones_like(k0), accumulate=True)
            world.c6t9[3].index_put_((k0, k1, torch.ones_like(k0)), hit.long(), accumulate=True)
    # action-word trials
    acw_step(world, img, a2, u)
    # ---- the caregiver says words for places and for the body's state
    f = _on(world, kk, lk, 4, 1)
    if f is not None:
        b = torch.nonzero(f)[:, 0]
        T = (u[b, 1] * 3).long().clamp(max=2)
        world.c6sub[b], world.c6ax[b], world.nT[b], world.nhd[b] = (u[b, 0] >= 1 - C6["p8"]).long(), u[b, 2] < 0.5, T, T
    f = _on(world, kk, lk, 4, 3)
    if f is not None:
        b = torch.nonzero(f)[:, 0]
        assert bool((world.nhd[b] == world.nT[b]).all()), "A8 frame 3 head"
        T, sub, el = world.nT[b], world.c6sub[b], v1c_state(world)[b]
        st = v1c_stw(el, world.c6ax[b])
        fb = (sub == 1) & (st < 0)
        sw = (sub == 1) & ~fb
        right = torch.where(sw, NM_STW[st.clamp(min=0)], NM_PLW[T])
        shr = torch.where(sw, NM_STW[(u[b, 5] * 4).long().clamp(max=3)], NM_PLW[(u[b, 5] * 3).long().clamp(max=2)])
        w = torch.where((arm[b] == 1) | bool(NM_SHUF), shr, right)
        w = torch.where((arm[b] == 2) | bool(NM_SIL), -1, w)
        ph8 = v1c_clip(world, b, w, img, u, assoc=True)
        C[b, ci["a8_pl"]] += _lg((~sw))
        C[b, ci["a8_st"]] += _lg(sw)
        C[b, ci["a8_fb"]] += _lg(fb)
        C[b, ci["a8_clip"]] += _lg((w >= 0))

        def heard(ph8, b=b, w=w):
            C[b, ci["a8_bx"]] += _lg(((w >= 0) & (ph8 < 0)))

        _then(ph8, heard)
    # ---- the caregiver asks: what is it, where is it, how are you
    f = _on(world, kk, lk, 5, 0)
    if f is not None:
        b = torch.nonzero(f)[:, 0]
        nr, q9 = world.nref[b], C6["q9"]
        q = torch.where(u[b, 0] < q9[0], 0, torch.where(u[b, 0] < q9[0] + q9[1], 1, 2))
        if C4BQ is not None:
            q = torch.where(C4BQ[b] >= 0, C4BQ[b], q)
        okw = ~NM_ISH[nr]
        chg = (q == 0) & ~okw.any(1)
        q = torch.where(chg, 1, q)
        Tw = nm_kth(torch.where(okw.any(1)[:, None], okw, torch.ones_like(okw)), u[b, 1])
        T = torch.where(
            q == 0, Tw, torch.where(q == 1, nm_kth(~NM_ISU[nr], u[b, 1]), (u[b, 1] * 3).long().clamp(max=2))
        )
        world.c6q[b], world.nT[b], world.c6ax[b] = q, T, u[b, 2] < 0.5
        world.nhd[b] = torch.where(q == 0, T, world.nhd[b])
        # before some 'how' looks the body is fed first, so that its state varies (no reward)
        if not (world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH):
            ml_ = (q == 2) & (u[b, 6] < S4ML)
            world.energy[b] = torch.where(ml_, world.energy[b].clamp(min=1.3), world.energy[b])
            world.s4mlc[b, 0] += _lg((q == 2))
            world.s4mlc[b, 1] += _lg(ml_)
        C[b, ci["a9_what"]] += _lg((q == 0))
        C[b, ci["a9_where"]] += _lg((q == 1))
        C[b, ci["a9_how"]] += _lg((q == 2))
    # the question word; for 'where' also the name of the cup the caregiver means; neither enters the memory of names
    for fr_ in (1, 2):
        f = _on(world, kk, lk, 5, fr_)
        if f is not None and fr_ == 2:
            f = f & (world.c6q == 1)
            f = f if bool(f.any()) else None
        if f is not None:
            b = torch.nonzero(f)[:, 0]
            h0 = None if _BATCH.on else world.nH[b].sum()
            w = (
                C6_QPL[world.c6q[b]]
                if fr_ == 1
                else v1c_name(world, b, world.nref[b].gather(1, world.nT[b][:, None])[:, 0], u[b, 5], expo=False)
            )
            php = v1c_clip(world, b, w, img, u, assoc=False, quad=True)
            if h0 is not None:
                world.c6v[2] += _lg((world.nH[b].sum() != h0))
    go = sy_ok & (kk == 5) & (a2 == 6)
    # only on the answer frames of this look
    go = go & (lk >= 3) & (lk <= 4)
    if bool(go.any()):
        said = v1c_say(world, go & fit, (lk - 3).clamp(0, 1), img, u)
        world.v6n[:, 11] += _lg((go & ~fit))
        C[:, ci["a9_s1"]] += _lg((said & (lk == 3)))
        C[:, ci["a9_s2"]] += _lg((said & (lk == 4)))
    f = _on(world, kk, lk, 5, 4)
    if f is not None:
        b = torch.nonzero(f)[:, 0]
        q, T, el = world.c6q[b], world.nT[b], world.s4el[b]  # the state before the answer
        refT = world.nref[b].gather(1, T[:, None])[:, 0]
        P = v1c_parse(world.c6h[b])
        ok = v1c_judge9(q, P, refT, T, el)
        world.c6ok[b] = ok
        # the record of 'how' answers: the state held and the first state word said
        hw_ = q == 2
        if bool(hw_.any()):  # earlier answers are not recorded
            row_ = sum(int(int(world.nt87) >= e_) for e_ in V1_EDGE)
            assert row_ >= 4, "an A9 judge frame before age row 4"
            bh_, elh_, sth_ = b[hw_], el[hw_], P["st"][hw_]
            said_ = torch.where(sth_ >= 0, sth_, 4)
            for ax_ in range(2):
                held_ = torch.where(elh_[:, 2 * ax_], 0, torch.where(elh_[:, 2 * ax_ + 1], 1, 2))
                world.s4t.index_put_(
                    (bh_, torch.full_like(bh_, min(row_, 6) - 4), torch.full_like(bh_, ax_), held_, said_),
                    torch.ones_like(bh_),
                    accumulate=True,
                )
            # the same answer by hunger and fatigue together (record)
            hh_ = torch.where(elh_[:, 0], 0, torch.where(elh_[:, 1], 1, 2))
            hf_ = torch.where(elh_[:, 2], 0, torch.where(elh_[:, 3], 1, 2))
            world.s4j.index_put_(
                (bh_, torch.full_like(bh_, min(row_, 6) - 4), hh_, hf_, said_), torch.ones_like(bh_), accumulate=True
            )
            # one row per 'how' answer (record)
            h0r_ = world.c6h[bh_, 0]
            frr_ = torch.where(sth_ < 0, -1, torch.where((h0r_ >= 0) & (C6_CLS[h0r_.clamp(min=0)] == 3), 3, 4))
            world.s4rb.append(
                torch.cat(
                    [
                        torch.stack([torch.full_like(bh_, int(t)), bh_], 1).float(),
                        world.s4ec[bh_],
                        torch.stack([sth_, frr_], 1).float(),
                    ],
                    1,
                )
            )
        for qq_ in range(3):
            m = torch.zeros_like(f)
            m[b] = ok & (q == qq_)
            # a right 'how' answer brings no food here
            if qq_ == 2 and not (world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH):
                world.s4mlc[:, 2] += _lg(m)
                m = torch.zeros_like(f)
            if bool(m.any()):
                v1c_give(world, m, 2 + qq_)
        world.nhd[b] = torch.where(q >= 1, T, world.nhd[b])
        C[b, ci["a9_ok_what"]] += _lg((ok & (q == 0)))
        C[b, ci["a9_ok_where"]] += _lg((ok & (q == 1)))
        C[b, ci["a9_ok_how"]] += _lg((ok & (q == 2)))
        C[b, ci["a9_noel"]] += _lg(((q == 2) & ~el.any(1)))
        k0, k1 = v1c_cls(world.c6h[b, 0])[0], v1c_cls(world.c6h[b, 1])[0]
        world.c6t9.index_put_((q, k0, k1, torch.zeros_like(q)), torch.ones_like(q), accumulate=True)
        world.c6t9.index_put_((q, k0, k1, torch.ones_like(q)), ok.long(), accumulate=True)
    f = _on(world, kk, lk, 5, 5)
    if f is not None:
        f = f & ~world.c6ok
    if f is not None and bool(f.any()):
        b = torch.nonzero(f)[:, 0]
        assert bool((world.nhd[b] == world.nT[b]).all()), "A9 frame 5 head"
        q, T, el = world.c6q[b], world.nT[b], v1c_state(world)[b]
        refT = world.nref[b].gather(1, T[:, None])[:, 0]
        sh = (arm[b] == 1) | bool(NM_SHUF)
        st = v1c_stw(el, world.c6ax[b])
        wp = torch.where(sh, NM_PLW[(u[b, 5] * 3).long().clamp(max=2)], NM_PLW[T])
        ws = torch.where(
            st >= 0, torch.where(sh, NM_STW[(u[b, 5] * 4).long().clamp(max=3)], NM_STW[st.clamp(min=0)]), -1
        )
        w = torch.where(q == 0, v1c_name(world, b, refT, u[b, 5], expo=True), torch.where(q == 1, wp, ws))
        w = torch.where((arm[b] == 2) | bool(NM_SIL), -1, w)
        ph9 = v1c_clip(world, b, w, img, u, assoc=True)
        C[b, ci["a9_fb"]] += _lg((w >= 0))
    # ---- the body asks: the caregiver answers the question of the last frame, then the body turns or asks
    f = (
        (kk == 6) & (lk >= 1) & (lk <= 4) & (world.c6as == lk - 1)
        if any(6 * 16 + k_ in _looks(world) for k_ in (1, 2, 3, 4))
        else None
    )
    if f is not None and bool(f.any()):
        b = torch.nonzero(f)[:, 0]
        aT = world.c6aT[b]
        assert bool((world.nhd[b] == aT).all()), "A10 answer head"
        ref = world.nref[b].gather(1, aT[:, None])[:, 0]
        w = v1c_name(world, b, ref, u[b, 5], expo=True)
        world.aseg[6] += (NM_ISU[ref] & (w == NM_PERM[ref])).sum()
        ph10 = v1c_clip(world, b, w, img, u, assoc=True)
        world.c6as[b] = 9
        C[b, ci["a10_ans"]] += _lg((w >= 0))
        C[b, ci["a10_ansB"]] += _lg(((w >= 0) & NM_ISB[ref]))
        C[b, ci["a10_unl"]] += _lg(NM_ISU[ref])
    C[:, ci["a10_lk"]] += _lg(((kk == 6) & (lk == 0)))
    tn = tu_ok & (kk == 6) & (lk >= 0) & ((a2 == 1) | (a2 == 2)) & fit
    if bool(tn.any()):
        world.nhd = torch.where(tn, (world.nhd + (a2 == 1).long() - (a2 == 2).long()).clamp(0, 2), world.nhd)
        world.c6tn = world.c6tn | tn
        C[:, ci["a10_turn"]] += _lg(tn)
    a12w = (world.oact == K_A12) & (lk < 0) & (ph == 3)
    # in a free stretch asking and speaking cost effort, and nobody answers
    if bool((a12w & ((a2 == 5) | (a2 == 6))).any()):
        ak12 = a12w & ak_ok & (a2 == 5) & fit
        world.vask = world.vask | ak12
        world.v6n[:, 9] += _lg(ak12)
        b = torch.nonzero(a12w & sy_ok & (a2 == 6) & fit)[:, 0]
        if len(b):
            sp12 = say2_pick(world, b, img)
            world.vsay[b[sp12 >= 0]] = True
            world.v6n[b[sp12 >= 0], 10] += 1
            # the body's own words enter the buffer
            say2_hear(world, b[sp12 >= 0], sp12[sp12 >= 0])
            C[b[sp12 < 0], ci["sil"]] += 1
        world.v6n[:, 11] += _lg((a12w & (((a2 == 5) & ak_ok) | ((a2 == 6) & sy_ok)) & ~fit))
    ak = ak_ok & (a2 == 5) & fit & (kk == 6) & (lk >= 0)
    if bool(ak.any()):
        world.vask = world.vask | ak
        world.v6n[:, 9] += _lg(ak)
        rec = ak & (NM_CGREC[NM_QP, world.nvoice, 6 + (u[:, 4] * 48).long().clamp(max=47)] == NM_QP)
        world.v6n[:, 16] += _lg(rec)
        world.c6as, world.c6aT = torch.where(rec, lk, world.c6as), torch.where(rec, world.nhd, world.c6aT)
        C[:, ci["a10_ask"]] += _lg(ak)
        C[:, ci["a10_rec"]] += _lg(rec)
        b = torch.nonzero(ak)[:, 0]
    world.v6n[:, 11] += (
        (tu_ok & (kk == 6) & (lk >= 0) & ((a2 == 1) | (a2 == 2))) | (ak_ok & (kk == 6) & (lk >= 0) & (a2 == 5))
    ).long() * (~fit).long()
    C[:, ci["drop_lk"]] += _lg(((lk >= 0) & ((a2 == 1) | (a2 == 2)) & ~tu_ok))
    # ---- the caregiver asks about the cup that was just covered (nobody points, nothing enters the memory of names)
    f = _on(world, kk, lk, LK_A11Q, 0)
    if f is not None:
        b = torch.nonzero(f)[:, 0]
        world.c6q[b], world.nhd[b] = 0, 1
        # some of these looks ask 'how are you' instead
        if world.apo is None and world.bso is None and int(world.nt87) < T_SILH:
            mx_ = torch.rand(world.n, generator=world.a11mg).to(dev)[world.sgpe][b] < A11MIX
            world.c6q[b] = torch.where(mx_, 2, 0)
            world.a11mc[b, 0] += _lg(mx_)
        world.a11q[b, 0] += 1
    for fr_ in (1, 2):  # the word 'before', then the question
        f = _on(world, kk, lk, LK_A11Q, fr_)
        if f is not None:
            b = torch.nonzero(f)[:, 0]
            h0 = None if _BATCH.on else world.nH[b].sum()
            w = C6_QPL[torch.full_like(b, 3 if fr_ == 1 else 0)]
            if fr_ == 2:  # frame 2 says the question of this look
                w = C6_QPL[world.c6q[b]]
            phq = v1c_clip(world, b, w, img, u, assoc=False, quad=True)
            if h0 is not None:
                world.a11bad[3] += _lg((world.nH[b].sum() != h0))
    go = sy_ok & (kk == LK_A11Q) & (a2 == 6)
    # only on the answer frames of this look
    go = go & (lk >= 3) & (lk <= 4)
    if bool(go.any()):
        v1c_say(world, go & fit, (lk - 3).clamp(0, 1), img, u)
        world.v6n[:, 11] += _lg((go & ~fit))
    f = _on(world, kk, lk, LK_A11Q, 4)
    if f is not None:
        b = torch.nonzero(f)[:, 0]
        refT = world.ntgt[b]
        P = v1c_parse(world.c6h[b])
        hld = NM_ISH[refT]  # a cup held out for tests: its colours do not count as an answer
        P["c1"], P["c2"] = torch.where(hld, -1, P["c1"]), torch.where(hld, -1, P["c2"])
        ok = v1c_judge9(torch.zeros_like(refT), P, refT, torch.zeros_like(refT), v1c_state(world)[b])
        # a 'how' look is judged as every 'how' question
        hw_ = world.c6q[b] == 2
        ok = torch.where(
            hw_, v1c_judge9(torch.full_like(refT, 2), P, refT, torch.zeros_like(refT), v1c_state(world)[b]), ok
        )
        world.a11mc[b, 1] += _lg(hw_)
        world.a11mc[b, 2] += _lg((hw_ & ok))
        # in the run, before the silence
        if bool(hw_.any()) and not (world.apo is not None or world.bso is not None or int(world.nt87) + 1 >= T_SILH):
            pay11_set(world, b[hw_], P["st"][hw_], ok[hw_], ~fit[b[hw_]])
            wh_pay11(world, b[hw_], ok[hw_])
        world.c6ok[b] = ok
        m = torch.zeros_like(f)
        m[b] = ok
        # food for a name; the 'how' looks follow below
        m[b] = ok & (world.c6q[b] != 2)
        if bool(m.any()):
            v1c_give(world, m, 5)
        # a right 'how' answer is fed, or only counted
        mh_ = torch.zeros_like(f)
        mh_[b] = ok & (world.c6q[b] == 2)
        if not (world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH):
            world.s4mlc[:, 2] += _lg(mh_)
            mh_ = torch.zeros_like(f)
        if bool(mh_.any()):
            v1c_give(world, mh_, 4)
        world.a11q[b, 1] += _lg((world.c6h[b] >= 0).any(1))
        world.a11q[b, 2] += _lg(ok)
        world.a11q[b, 3] += _lg(ok)
    # a 'how' look has no frame that repeats the name (c6ok is put back below)
    ok5_ = world.c6ok
    world.c6ok = world.c6ok | ((kk == LK_A11Q) & (world.c6q == 2))
    f = _on(world, kk, lk, LK_A11Q, 5)
    if f is not None:
        f = f & ~world.c6ok
    if f is not None and bool(f.any()):
        b = torch.nonzero(f)[:, 0]
        w = v1c_name(world, b, world.ntgt[b], u[b, 5], expo=True)
        h0 = None if _BATCH.on else world.nH[b].sum()
        phq = v1c_clip(world, b, w, img, u, assoc=False)
        if h0 is not None:
            world.a11bad[3] += _lg((world.nH[b].sum() != h0))
        world.a11q[b, 4] += _lg((w >= 0))
    # c6ok put back
    world.c6ok = ok5_
    if _BATCH.on:
        _clips(world, img, u)
    wh_praise(world, kk, lk)
    lastf = (kk >= 4) & (kk <= 7) & (lk == V1_LKN_T[kk] - 1)
    world.c6v[4] += (lastf & (world.nhn != world.c6hn)).sum()
    endA10 = lastf & (kk == 6)
    world.c6as, world.c6aT = torch.where(endA10, -1, world.c6as), torch.where(endA10, -1, world.c6aT)
    # ---- checks: nobody speaks on a frame nobody listens to, and a quad shares what it must
    world.aseg[4] += ((world.vsay | world.vask | world.c6tn) & ~(wa_ | tu_ok | ak_ok | sy_ok)).sum()
    nd = _qd_bad(world, C6_QD_KEYS, Q)
    world.nqd += nd
    return r, gp


@torch.no_grad()
def v1d_seg(world, t, a, steps):
    """After the step: checks of the covered-cup trials and the free stretches (no clip, no food where none may be),
    the counts of what the bodies do in a free stretch, and the snapshot at the start of the silence."""
    n, Q = world.n, NM_Q
    ar = _ar(n)
    arm = ar // Q
    fed = world.v6n[:, V6_COLS.index("fed")]
    if t == 1:  # what happened before the first step of the run is not this step's
        world.cpb0, world.fd0 = world.cgn.clone(), fed.clone()
    newclip = world.cgn != world.cpb0
    # the name the caregiver says near a body in a free stretch is the only clip allowed there
    cgxok_ = (world.cgn - world.cpb0 == world.cgxcl) & (world.cgxk == 1)
    world.cpb0 = world.cgn.clone()
    newfed = fed != world.fd0
    world.fd0 = fed.clone()
    ph = world._ophase()
    a11 = (world.a11k > 0) & (world.lk < 0)
    world.a11bad[0] += (a11 & (ph == 3) & (world.ocs[ar, world.ofc] != world.ofs)).sum()
    world.a11bad[1] += (a11 & (world.nref[ar, world.ofc] != world.ntgt)).sum()
    world.a11bad[2] += (
        ((world.a11k > 0) & ((world.otk != world.a11k) | ~world.nmtr)) | ((world.a11k == 0) & (world.otk != 0))
    ).sum()
    a12 = (world.oact == K_A12) & (world.lk < 0)  # the stretch itself, not the look after it
    world.a12bad[0] += (newclip & a12).sum()
    # that answer is meant; any other clip counts as a breach
    world.a12bad[0] -= (newclip & a12 & cgxok_).sum()
    world.a12bad[1] += (((newfed & ~world.sgfin) | world.c6gp) & a12).sum()
    world.a12bad[2] += (a12 & (world.nmtr | (world.sgs >= 0) | (world.sgh >= 0) | world.oblind)).sum()
    kn_ = [
        world.apo is not None,
        bool(torch.as_tensor(world.nopass).any()),
        world.npo is not None,
        world.bso is not None,
        not world.nmon,
    ]
    if any(kn_):
        world.nknob += torch.tensor(kn_, dtype=torch.long, device=dev)
    w12 = a12 & (world.lk < 0) & (ph == 3)
    if bool(w12.any()):
        row = sum(int(t >= e_) for e_ in V1_EDGE)
        b = torch.nonzero(w12)[:, 0]
        world.a12a.index_put_((arm[b], torch.full_like(b, row), a[b].clamp(0, 6)), torch.ones_like(b), accumulate=True)
        world.a12u[:, row] += torch.stack(
            [
                torch.zeros(4, dtype=torch.long, device=dev).index_add_(0, arm[b], v_[b].long())
                for v_ in (world.vsay, world.vask)
            ],
            -1,
        )
    if t == V6["care"]:
        world.aseg[3] += ((world.v6f[:, 0] != 0) | (world.v6f[:, 1] != 0)).sum()
    if t == T_SILH:
        world.silb, world.sil0 = world.bbn.sum(), world.v6n.clone()
    if t in (T_SILH, steps):
        world.sile.append(
            dict(
                t=t,
                energy=[v6_q5(world.energy[arm == k_]) for k_ in range(4)],
                F=[v6_q5(world.F[arm == k_]) for k_ in range(4)],
            )
        )
    if t >= T_SILH:
        sv = world.silv
        sv[0] += newclip.sum()
        world.aseg[2] += newclip.sum()
        sv[1] += (~a12).sum()
        sv[2] += (world.lk >= 0).sum()
        sv[3] = (fed - world.sil0[:, V6_COLS.index("fed")]).sum() + world.c6gp.sum()
        sv[4] += _lg((world.bbn.sum() != world.silb))
        sv[5] += (world.nhd != 1).sum()
        sv[6] += (world.mda >= 0).sum()
        sv[7] += world.nmtr.sum()


def wh_soft(late):
    """1 while the body is never right, going to 0 as its share of right answers reaches 0.7."""
    return (1 - late / 0.7).clamp(0, 1)


def wh_praise(world, kk, lk):
    """Praise for trying: an answer that was not right still brings a little while the body is rarely right. Then the
    running share of right moves."""
    if world.apo is not None or world.bso is not None or int(world.nt87) + 1 >= T_SILH:
        return
    said = (lk == 4) & (((kk == 5) & (world.c6q <= 1)) | ((kk == LK_A11Q) & (world.c6q == 0))) & (world.c6ns > 0)
    world.whpp = WHPR * wh_soft(world.whlt) * (said & ~world.c6ok)
    world.whpc[:, :2] += torch.stack([(world.whpp > 0).float(), world.whpp], 1)
    world.whlt = torch.where(said, world.whlt + 0.1 * (world.c6ok.float() - world.whlt), world.whlt)


def wh_pay11(world, b, ok):
    """Softens the penalty for a wrong 'how' answer while the body is rarely right, then moves its share of right."""
    said = (world.c6ns[b] > 0) & v1c_state(world)[b].any(1)
    world.whlh[b] = torch.where(said, world.whlh[b] + 0.1 * (ok.float() - world.whlh[b]), world.whlh[b])


def wh_late(world):
    """The running shares by arm and what was praised or softened so far (record)."""
    return dict(
        late=[round(v_, 4) for v_ in world.whlt.view(4, -1).mean(1).tolist()],
        late_h=[round(v_, 4) for v_ in world.whlh.view(4, -1).mean(1).tolist()],
        paid=[round(v_, 4) for v_ in world.whpc.double().sum(0).tolist()],
    )

    # with a covered cup the kept hue units are read, as the reflex does


def v1c_say(world, go, k, img, u):
    """The bodies say their word (v1c_say) and the word waits in answer slot k for its food. Words of a free stretch
    do not wait: nobody judges them."""
    world.wtcur.fill_(-1)
    said = plain_v1c_say(world, go, k, img, u)
    bs = torch.nonzero(said & (world.wtcur >= 0))[:, 0]
    if len(bs):
        world.wtr[bs, k[bs]] = world.wtcur[bs]
        world.whx[bs, k[bs]] = world.whv[bs]
    return said


def wt_judge(world, s3, lk, kk, g0):
    """After v1c_step: which answers were judged on this step and which of them were fed. Answers whose food says
    nothing about the word ('how', an observer's scene, the silence) are dropped."""
    dg = world.c6gv - g0
    j3 = s3 & (world.c6ns > 0)
    j9 = (kk == 5) & (lk == 4)
    j11 = (kk == LK_A11Q) & (lk == 4)
    el = (j3 & bool(A3U)) | (j9 & (world.c6q <= 1)) | (j11 & (world.c6q == 0))
    # the scene where the body says which cup to take
    el = el | j3
    if not wt_live(world):
        el = torch.zeros_like(el)
    py = (j3 & (dg[:, 1] > 0)) | (j9 & ((dg[:, 2] > 0) | (dg[:, 3] > 0))) | (j11 & (dg[:, 5] > 0))
    world.wtr[(j3 | j9 | j11) & ~el] = -1
    wh_a3b(world, j3)
    world.wtfl, world.wtpy = el, py & el


def v1c_step(world, img, t, a2, r):
    """One step of the caregiver with learning around it: the last answers learn from their food, the caregiver acts,
    the new answers are judged."""
    wt_learn(world)
    lk, kk = world.lk.clone(), world.lkk.clone()
    s3 = v1c_accept(world)[2] & (world.oact == 5) & (world.otc == 1)
    world.wtr[((kk >= 4) & (kk <= 7) & (lk == 0)) | ((world.oact == 5) & (world.otc == 0) & (lk < 0))] = -1
    g0 = world.c6gv.clone()
    out = plain_v1c_step(world, img, t, a2, r)
    wt_judge(world, s3, lk, kk, g0)
    wh_told(world, img, lk, kk)
    return out
