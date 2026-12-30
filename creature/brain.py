"""From the senses to the action values, and the learning that is not in learner.py: the extra inputs, the reflexes
added to Q, which actions are shut, the heads for novelty and for the question, the night's replay."""

import torch
from . import learner, state
from .knobs import (
    BILG, BILK, BIL_N, BSM_GF, BSM_GH, C2SM_K, C2SM_M, C6_QPL, E_MAX, FRX, GAMMA_W, GCO, GHID, HZG, HZT,
    INTERO_C, KC_N, K_A12, LK_A11Q, LORG, LRNORM_, MAND_T0, NM_G, NM_HUEW, NM_NP, NM_NX, NM_STW, NV_EPS, NV_LR,
    OP_PRES, QH_EPS, QH_LR, RCP, RPK0, RPKS, S4DG, S4MM, SAY_CMIN, SAY_TIE, SIGG, STB, T2B_B, T2B_N, T2B_TH,
    T2FAM, TRK_G, T_SILH, V1_EDGE, V6, V6_NF, WBP, dev
)  # fmt: skip
from .cache import _KEPT, _ar, _calm, _keep, _lg, _live, _ph_is
from .body import (
    ctx_view, fam_block, fsense, intero, kc_code, lang_att, lang_fov, lang_hue, scat_sgw, think_block, think_step,
    trk_feed, v6_emo, v6_feat
)  # fmt: skip
from .recorder import VREC


# a stretch with a new pattern stays free
# the reflex below is off after a meal and acts only while a cup can be chosen


def frx_add(world, q):
    """Innate: after a bite that should have brought food and did not, the body holds back on the next choice. [n, 1,
    A] added to Q: up for skip, down for bite."""
    d_ = (
        world.tkd
        if world.adfix is None
        else torch.as_tensor(world.adfix, dtype=q.dtype, device=q.device).expand(q.shape[0], 2)[:, 1]
    )
    g_ = FRX * torch.relu(-d_.to(q.dtype))
    # in the choice window only, and not after a meal
    g_ = g_ * ((_ph_is(world, 3)) & (world.lk < 0) & ~world.frat).to(q.dtype)
    z_ = torch.zeros_like(g_)
    return torch.stack([z_, z_, z_, -g_, g_] + [z_] * (q.shape[-1] - 5), -1)[:, None]


def hz_add(world, q):
    """Innate hesitation: when the best action and the next best are nearly equal, skip gets a little more. [n, 1, A]
    added to Q."""
    m_ = say2_mask(world, q)[:, 0]  # what can be chosen now (a shut action is at -1e30)
    bite_, rest_ = m_[:, 3], m_.clone()
    rest_[:, 3:5] = -1e30
    gap_ = bite_ - rest_.amax(1)
    g_ = HZG * (bite_.clamp(min=0) - gap_ / HZT).clamp(min=0)
    on_ = (_ph_is(world, 3)) & (world.lk < 0) & ~world.odone & (world.oact != K_A12) & (bite_ > -1e29) & (gap_ >= 0)
    out = torch.zeros_like(q)
    out[:, 0, 4] = torch.where(on_, g_.to(q.dtype), 0.0)  # a body the reflex does not touch gets exactly 0
    return out


def say2_split(world, a):
    """The brain's action (0-13) -> (the world's action, the brain's action). The world knows only one "speak" (6);
    6-13 say what about."""
    world.sysl = torch.where(a >= 6, a - 6, -1)
    return a.clamp(max=6), a


def say2_state(H, cnt):
    """The state-word reflex proposes, the learned values choose: per axis (hunger, fatigue) the two words that can
    be said. Returns ([k, 2, 2] plans, [k, 2] is the pair complete)."""
    # a fixed pair of words per axis, each only once it was heard often enough
    pr = NM_STW.view(2, 2)  # [axis, candidate]
    # one heard word is enough to open the axis; the unheard one is -1
    hc_ = cnt[:, pr] >= SAY_CMIN  # [k, axis, candidate]
    return torch.where(hc_, pr[None], -1), hc_.any(-1)


def acwo_ans(world):
    """[n] the bodies whose next action is the answer to an action word."""
    at = (world.lk < 0) & (world.otc == 1)
    if getattr(world, "acwsc", False):
        assert world.apo == (1, 0) and world.bso is None and world.npo is None, (
            "acwo: world.acwsc is set outside the action scene"
        )
        return at & (world.oact == 1) & (world.ocur >= 0)
    if world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH:
        return torch.zeros_like(at)
    return at & world.acwf


def c2av_shut(world):
    """c2av_shut0's answer, kept for the step."""
    if _live() and _calm(world) and not getattr(world, "acwsc", False):
        return _keep(
            _KEPT.d,
            "shut",
            (world._ophase(), world.odone, world.oact, world.lk, world.otc, v1c_accept(world)[0]) + (world.acwf,),
            bool(int(world.nt87) >= T_SILH),
            lambda: c2av_shut0(world),
        )
    return c2av_shut0(world)


def c2av_shut0(world):
    """[n, N_A] the actions the world would ignore on the frame shown now: a bite or a turn outside the choice window
    (turns are free in the look where the body asks)."""
    free = (world._ophase() == 3) & ~world.odone
    out = torch.zeros(world.n, learner.N_A, dtype=torch.bool, device=dev)
    out[:, 3] = ~free
    out[:, 1:3] = ~(free | v1c_accept(world)[0])[:, None]
    # the answer to an action word may be any of 1-4
    out[:, 1:5] &= ~acwo_ans(world)[:, None]
    return out


def say2_mask(world, q):
    """q with the state-word actions that have no word yet at -1e30: never chosen."""
    # an action the world would ignore is never chosen
    q = q.masked_fill(c2av_shut(world)[:, None, :], -1e30)
    # the state-word reflex is added before the mask, so a shut action stays shut
    q = q + s4dg_bias(world)[:, None, :]

    # shut each state action without a word
    def shut_():
        pl_ = say2_state(world.nH, world.nHc)[0].flatten(1)  # [n, 4]: the plans of actions 10-13
        return torch.cat([torch.zeros(pl_.shape[0], 10, dtype=torch.bool, device=pl_.device), pl_ < 0], 1)

    m_ = _keep(_KEPT.d, "say2o", (world.nH, world.nHc), None, shut_) if _live() else shut_()  # kept for the step
    return q.masked_fill(m_[:, None, :], -1e30)


def say2_tie(world, q, a):
    """A tie between the two state words of an axis is broken by an even draw (one draw per body at every call)."""
    qq = q[:, 0]
    u = torch.randint(0, 2, a.shape, generator=world.say_tie_gen, device=a.device)
    row = sum(int(world.nt87) >= e_ for e_ in V1_EDGE)
    for c0 in (10, 12):
        tie = ((a == c0) | (a == c0 + 1)) & ((qq[:, c0] - qq[:, c0 + 1]).abs() <= SAY_TIE)
        a = torch.where(tie, c0 + u, a)
        world.s2tie[:, row] += _lg(tie)
    return a


def say2_idblock(world):
    """[n, 3 x NM_NP] which words were heard last, one-hot per place, so that Q can see the question word."""
    nb = world.nbuf
    world.s2n[:, 12] += _lg((nb[:, 0] >= 0))
    # the body's own words are in c2ow_block, not here
    nb = torch.where(world.nown, -1, nb)
    return NM_G * (torch.nn.functional.one_hot(nb.clamp(min=0), NM_NP).float() * (nb >= 0).float()[..., None]).flatten(
        1
    )


def v1c_accept(world):
    """v1c_accept0's answer, kept for the step."""
    if _live():
        return _keep(
            _KEPT.d,
            "accept",
            (world.lk, world.lkk, world.oact, world.otc, world.oblind, world.ocur, world.c6as, world._ophase()),
            bool(world.nt87 >= MAND_T0),
            lambda: v1c_accept0(world),
        )
    return v1c_accept0(world)


def v1c_accept0(world):
    """(turn, ask, say) [n] each: what a look or a trial takes from the body on this frame."""
    lk, kk = world.lk, world.lkk
    s3 = (world.oact == 5) & (lk < 0) & (world._ophase() == 0) & (world.otc <= 1) & ~world.oblind & (world.ocur < 0)
    # the covered-cup question takes its answer on the same frames
    s9 = ((kk == 5) | (kk == LK_A11Q)) & ((lk == 3) | (lk == 4))
    t10 = (kk == 6) & (lk >= 0) & (lk <= 3) & (world.c6as < 0)
    # a free stretch takes asking, and speaking from MAND_T0 on
    a12w = (world.oact == K_A12) & (lk < 0) & (world._ophase() == 3)
    return t10, t10 | a12w, s3 | s9 | (a12w & (world.nt87 >= MAND_T0))


def v1c_ext(world, a2):
    """[n] speaking or asking that the caregiver's scenes take on this frame."""
    tu_, ak_, sy_ = v1c_accept(world)
    return (ak_ & (a2 == 5)) | (sy_ & (a2 == 6))


def stb_block(world):
    """[n, 16] hunger (8 units) and fatigue (8 units) once more, only on the frame of the call and in a free stretch."""
    lk = world.lk
    on = ((world.oact == 5) & (lk < 0)) | ((world.lkk == 5) & (lk >= 3) & (lk <= 4))
    # not on the frames of the caregiver's questions
    on = torch.zeros_like(on)
    # on the frame of the call and in a free stretch
    ph = world._ophase()
    on = (
        on
        | ((ph == 0) & (world.otc == OP_PRES - 1) & ~world.oblind & (lk < 0) & (world.oact == 2))
        | ((world.oact == K_A12) & (lk < 0) & (ph == 3))
    )
    g = torch.exp(-((world.energy[:, None] - INTERO_C) ** 2) / (2 * 0.2**2))
    return STB * on.float()[:, None] * torch.cat([g, fsense(world)], -1)


def c2la_add(h, W, on):
    """Innate look-ahead: turning toward a side patch is worth what a bite there would be worth, judged by the words
    heard and the bite weights of the middle patch. [n, N_A] added to Q; h the brain's last layer, W its weights, on
    [n] the choice frames."""
    e0 = h.shape[1] - 1 - NM_NX
    f = h[:, e0 : e0 + 108].view(-1, 3, 3, 12)
    b = W[:, e0 : e0 + 108, 3].view(-1, 3, 3, 12)[:, :, 1]
    out = torch.zeros(h.shape[0], W.shape[2], dtype=h.dtype, device=h.device)
    out[:, 1] = GAMMA_W * (f[:, :, 2] * b).sum((1, 2)) * on
    out[:, 2] = GAMMA_W * (f[:, :, 0] * b).sum((1, 2)) * on
    # the same look-ahead with the values the lookup chain found (think_step)
    tb_ = e0 + 108 + 57 * V6["u8q"]
    bv_ = GAMMA_W * W[:, tb_ + 2, 3] * on
    out[:, 1] += h[:, tb_ + 4] * bv_
    out[:, 2] += h[:, tb_] * bv_
    return out


def rpk_put(s):
    """The parts of the last layer that the memory of the day keeps (see RPK0 in knobs.py)."""
    h = s["h"][:, 0]
    return (
        torch.cat([h[:, :RPK0], h[:, RPK0 + KC_N + BIL_N :]], 1),
        h[:, RPK0 : RPK0 + KC_N].to(torch.uint8),
        s["bla"],
        s["blv"],
    )


def rpk_new(n, m, nh, dt):
    """Empty places for these parts."""
    return tuple(
        torch.zeros(n, m, w_, dtype=d_, device=dev)
        for w_, d_ in (
            (nh - KC_N - BIL_N, dt),
            (KC_N, torch.uint8),
            (BILK, torch.float32),
            (BIL_N // BILK, torch.float32),
        )
    )


def rpk_get(buf, key, ar, k):
    """The last layer of slot k, put together from its parts."""
    c, kc, a, v = (buf[key + x_][ar, k] for x_ in RPKS)
    return torch.cat([c[:, :RPK0], kc, (a[:, :, None] * v[:, None, :]).flatten(1).to(c.dtype), c[:, RPK0:]], 1).float()


def rpk_pair(buf, ar, k, t, mem):
    """h and h2 of slot k [n] of the day's memory, 0 where that step was a look frame."""
    st_, kp_ = t - (t - k) % mem, buf["kp"][ar, k].float()[:, None]
    return tuple(rpk_get(buf, "h", ar, (st_ + d_) % (mem + 1)) * kp_ for d_ in (0, 1))


def c2sm_night(br, buf, gen, gam, beta):
    """One night's replay of the long memory of bites: C2SM_K random scenes per body, action 3 only. An empty place
    changes nothing."""
    ar = torch.arange(br.W.shape[0], device=br.W.device)
    for _ in range(C2SM_K):
        k = torch.randint(0, C2SM_M, (len(ar),), generator=gen, device=br.W.device)
        h, h2 = (rpk_get(buf, "sh", ar, k), rpk_get(buf, "sh2", ar, k))
        qa, q2 = (h * br.W[:, :, 3]).sum(-1), torch.einsum("aj,ajk->ak", h2, br.W)
        # as in the usual replay
        q2 = q2 + c2la_add(h2, br.W, buf["slg"][ar, k])
        # the best next value among what could be done there
        q2 = q2.masked_fill(buf["sav"][ar, k], -1e30)
        dl = (buf["sr"][ar, k] + gam * q2.amax(1) * (1 - buf["sd"][ar, k]) - qa).clamp(-1, 1)
        nl = LRNORM_ / (h**2).sum(-1).clamp(min=1e-3)
        br.W[:, :, 3] += (beta * dl * nl * (state.ORG[:, 3] if state.ORG is not None else 1.0))[:, None] * h


def c2ow_block(world, img):
    """[n, C2OW_NX] the same columns as v6_block and say2_idblock, for the places of the buffer that hold the body's
    own words; 0 elsewhere."""
    ph3 = _ph_is(world, 3)
    on_ = ph3 | v1c_accept(world)[2]
    lh, cur, own = lang_hue(img), v6_feat(world), torch.where(world.nown, world.nbuf, -1)
    hue, st = [], []
    for j in range(3):
        w = own[:, j]
        row = world.nH.gather(1, w.clamp(min=0)[:, None, None].expand(-1, 1, V6_NF))[:, 0]
        g = (on_ & (w >= 0)).float()[:, None]
        iw_ = (w[:, None] == NM_HUEW[None]).any(1)[:, None]
        # as in v6_block
        hr_ = row[:, :6] + row[:, 6:12]
        row = torch.cat([torch.where(iw_, torch.cat([hr_, hr_], -1), row[:, :12]), row[:, 12:]], -1)
        # as in v6_block
        row = torch.cat([torch.where(iw_, row[:, :12] * row[:, :12], row[:, :12]), row[:, 12:]], -1)
        hue.append(NM_G * (row[:, None, :12] * lh).flatten(1) * g)
        st.append(NM_G * torch.cat([row[:, 12:15], row[:, 15:] * cur[:, 3:]], -1) * g)
    idb = NM_G * (torch.nn.functional.one_hot(own.clamp(min=0), NM_NP).float() * (own >= 0).float()[..., None]).flatten(
        1
    )
    return torch.cat(hue + st + [idb], -1)


def s4mm_block(world):
    """s4mm_block0's answer, kept for the step."""
    if _live():
        return _keep(
            _KEPT.d,
            "s4mm",
            (world.lk, world.lkk, world.nbuf, world.nH, v6_feat(world)),
            None,
            lambda: s4mm_block0(world),
        )
    return s4mm_block0(world)


def s4mm_block0(world):
    """[n, 4] innate: on the answer frames of a 'how are you' question, how much better each state word fits the
    body's own hunger or fatigue than the opposite word does (difference of two cosines). A word never heard gives 0."""
    lk = world.lk
    on = (world.lkk == 5) & (lk >= 3) & (lk <= 4) & (world.nbuf == C6_QPL[2]).any(1)
    cur, rows = v6_feat(world), world.nH[:, NM_STW]
    rh, sh = rows[:, :2, 15:23], cur[:, None, 3:11]
    rf, sf = rows[:, 2:, 23:31], cur[:, None, 11:19]
    ch = (rh * sh).sum(-1) / (rh.norm(dim=-1) * sh.norm(dim=-1)).clamp(min=1e-12)
    cf = (rf * sf).sum(-1) / (rf.norm(dim=-1) * sf.norm(dim=-1)).clamp(min=1e-12)
    mm = torch.stack([ch[:, 0] - ch[:, 1], ch[:, 1] - ch[:, 0], cf[:, 0] - cf[:, 1], cf[:, 1] - cf[:, 0]], -1)
    # the plain cosines
    mm = torch.stack([ch[:, 0], ch[:, 1], cf[:, 0], cf[:, 1]], -1)
    return S4MM * on.float()[:, None] * mm


def s4dg_bias(world):
    """s4dg_bias0's answer, kept for the step."""
    if _live():
        return _keep(_KEPT.d, "s4dg", (s4mm_block(world),), None, lambda: s4dg_bias0(world))
    return s4dg_bias0(world)


def s4dg_bias0(world):
    """[n, 14] innate: the fit of each state word is added to the action that says it (actions 10-13), on the answer
    frames of a 'how' question only. No weight, no learning."""
    return torch.nn.functional.pad(S4DG / S4MM * s4mm_block(world), (10, 0))


def bsm_h(v):
    """The hunger sense times a constant."""
    return v * BSM_GH


def bsm_f(v):
    """The fatigue sense times a constant."""
    return v * BSM_GF


def rcp_pull(br, s2, world):
    """After learning: a body whose ear heard its answer corrected gets the action of the right word raised by RCP,
    for exactly this state."""
    b = torch.nonzero(world.rcpk >= 0)[:, 0]
    if len(b) == 0:
        return
    h, k_ = s2["h"][b, 0], world.rcpk[b]
    br.W[b, :, k_] = br.W[b, :, k_] + (RCP / (h * h).sum(-1).clamp(min=1e-12))[:, None] * h
    world.cgc[b, 12] += 1
    world.rcpk[b] = -1


def v6_block(world, img):
    """What the heard words recall, compared with what is seen: per place of the buffer the recalled hues x the hues
    of each patch, then the recalled place, hunger and fatigue x the present ones. On the choice frames only. This is
    how a name points to a cup."""
    lh, ph3, cur = lang_hue(img), _ph_is(world, 3), v6_feat(world)
    # the body's own word may sit in place 0; so may an answer the caregiver gave after it
    world.v6bd = (
        world.v6bd
        + (
            ph3
            & (world.nbuf[:, 0] != world.nph)
            & ~((world.s2own >= 0) & (world.nbuf[:, 0] == world.s2own))
            & ~((world.cgw >= 0) & (world.nbuf[:, 0] == world.cgw))
        ).sum()
    )
    on6_ = ph3 | v1c_accept(world)[2]  # also on at the frames that ask the body to speak
    hue, st = [], []
    for j in range(3):
        w = world.nbuf[:, j]
        # the body's own words are in c2ow_block, not here
        w = torch.where(world.nown[:, j], -1, w)
        row = world.nH.gather(1, w.clamp(min=0)[:, None, None].expand(-1, 1, V6_NF))[:, 0]
        g = (on6_ & (w >= 0)).float()[:, None]
        # a colour word's row is read with its two bands folded together
        hr_ = row[:, :6] + row[:, 6:12]
        row = torch.cat(
            [
                torch.where((w[:, None] == NM_HUEW[None]).any(1)[:, None], torch.cat([hr_, hr_], -1), row[:, :12]),
                row[:, 12:],
            ],
            -1,
        )
        # a colour word's recalled hues are squared: the strong one stands out (reading only, the memory does not
        # change)
        row = torch.cat(
            [
                torch.where((w[:, None] == NM_HUEW[None]).any(1)[:, None], row[:, :12] * row[:, :12], row[:, :12]),
                row[:, 12:],
            ],
            -1,
        )
        hue.append(NM_G * (row[:, None, :12] * lh).flatten(1) * g)
        st.append(NM_G * torch.cat([row[:, 12:15], row[:, 15:] * cur[:, 3:]], -1) * g)
    return hue + st + [think_block(world, img)] + [say2_idblock(world)]  # the word identities last


def feed_all(br, senses, world, alive1, a=None, teacher=None):
    """The senses of one frame -> the action values. The picture goes through the cortex into the brain; the extra
    senses are read by Q directly; then the innate reflexes are added."""
    x = senses(world)
    o = (lambda k: state.ORG[:, k : k + 1]) if state.ORG is not None else (lambda k: 1.0)  # noqa: E731
    ex = [bsm_h(o(2) * intero(world))] + [o(0) * GCO * ctx_view(senses, world)] + [bsm_f(fsense(world)), v6_emo(world)]
    # a sparse random code of the picture and the senses
    nz = lambda v: v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # noqa: E731
    tdv = br.td[:, 0]
    tin = learner.TDG * tdv / tdv.norm(dim=-1, keepdim=True).clamp(min=1)  # the trace before this step's feed
    bnd = None
    gate = (state.ORG[:, LORG : LORG + 1] > 0.5).float() if state.ORG is not None else 1.0
    ex = ex + [gate * kc_code(x, world, tin, bnd)]
    # the product of two traces, taken before this step's feed
    v = tdv / tdv.norm(dim=-1, keepdim=True).clamp(min=1)
    me = br.me[:, 0]
    v = torch.cat([v, nz(me[:, 0] - me[:, 1]), nz(me[:, 2] - me[:, 3])], -1)
    bla_ = x @ WBP
    ex = ex + [gate * BILG * (bla_[:, :, None] * v[:, None, :]).flatten(1)]
    # hunger and fatigue once more, before the tracking map (later parts are found by counting from the end of h)
    ex = ex + [stb_block(world)]
    # how well each state word fits the body
    ex = ex + [s4mm_block(world)]
    # how new the picture is (read only; run() updates the memory)
    ex = ex + [fam_block(world, senses.img)]
    # the body's own words
    ex = ex + [c2ow_block(world, senses.img)]
    # the tracking map of this picture, after the other organs
    ex = ex + [TRK_G * trk_feed(br, senses.img, alive1)]
    # the heard colour word, in the waiting phase and the choice window
    sgph = world._ophase()
    # what counts as the "word" is the winning unit of the body's own ear, never the label
    sgw = scat_sgw(world, sgph)
    ex = ex + [sgw * SIGG]
    # a seeing body never gets the word
    world.sgdb = world.sgdb + ((~world.oblind) & (world.sgh >= 0)).sum()
    # the colours of the three patches
    lfov = lang_fov(senses.img)
    # heard word x colour, in the choice window only
    cf = torch.cat([lfov[:, 1], lfov[:, 0] - lfov[:, 2]], -1)
    ex = ex + [SIGG * (sgw[:, :, None] * cf[:, None, :]).flatten(1) * (sgph == 3).float()[:, None]]
    # what the heard words recall x what is seen; the lookup chain runs before it
    think_step(world, senses.img)
    ex = ex + v6_block(world, senses.img)
    col_ro = lang_att(senses.img, lfov)  # the colour the body attends to: the input of the call
    route = GHID
    ei = torch.cat(ex, -1)[:, None] if ex else None
    s = br.feed(x[:, None], alive1, extra_in=ei, route=route)
    if "h" in s:  # the two factors of the product, for the memory
        s["bla"], s["blv"] = bla_, v
    if "h" in s:  # the look-ahead on the choice frames (its gate is kept for the night's replay)
        s["lg"] = (world._ophase() == 3).float()
        s["q"] = s["q"] + c2la_add(s["h"][:, 0], br.W, s["lg"])[:, None]
    s["col"] = col_ro
    # the reflexes are added to the Q every choice is made from; s["q0"] keeps Q without them for the learning
    if s["q"].shape[-1] == learner.N_A:
        s["q0"] = s["q"]
        s["q"] = s["q"] + frx_add(world, s["q"])
        if VREC.live:
            VREC.qf = s["q"]
        # the hesitation reflex
        s["q"] = s["q"] + hz_add(world, s["q0"])
        if VREC.live:
            VREC.qh = s["q"]
        # the value head of the novelty reward
        s["q"], s["nvx"] = nv_add(world, senses.img, s["q"])
        if VREC.live:
            VREC.qn = s["q"]
        # the value head for the caregiver's questions
        s["q"], s["qhx"], s["qhm"] = qh_add(world, s["q"])
        if VREC.live:
            VREC.qq = s["q"]
    if teacher is None:
        return s
    st = teacher.feed(x[:, None], alive1, extra_in=ei, route=route)
    return s, st


def t2b_gain(world, img, f0):
    """[n] the reward for something new: in a free stretch, once per stretch, when the middle patch shows a pattern
    the body has not seen before. It shrinks with the number already paid."""
    nov = fam_block(world, img)[:, 1] / T2FAM
    pay = f0 & ~world.t2bs & (nov > T2B_TH)
    bonus = T2B_B * T2B_N / (T2B_N + world.t2bn.float()) * nov * pay.float()
    world.t2bs = (world.t2bs | pay) & (world.otc != 0)
    world.t2bn = world.t2bn + pay.long()
    world.t2bc = world.t2bc + torch.stack([pay, f0], -1).long()
    return bonus


def nv_add(world, img, q):
    """(q + x . nvw, x): the head that learns the novelty reward. x [n, 3] how new each patch is, on the choice
    frames of a free stretch."""
    on = (_ph_is(world, 3)) & (world.oact == K_A12) & (world.lk < 0) & ~world.odone & (world.ocur < 0)
    x = torch.where(on[:, None], fam_block(world, img) / T2FAM, 0.0)
    return q + torch.einsum("np,npk->nk", x, world.nvw)[:, None].to(q.dtype), x


def nv_learn(world, x, a, on, bonus, died):
    """The novelty head learns: first the kept frame (its action brought the frame that was just rewarded), then this
    frame is kept."""
    kx, ka = world.nvx, world.nva
    w = world.nvw.gather(2, ka[:, None, None].expand(-1, 3, 1))[:, :, 0]
    err = (GAMMA_W * bonus - (kx * w).sum(1)) * world.nvo.float()
    world.nvw = world.nvw.scatter_add(
        2,
        ka[:, None, None].expand(-1, 3, 1),
        (NV_LR * err / ((kx * kx).sum(1) + NV_EPS))[:, None, None] * kx[:, :, None],
    )
    world.nvn = world.nvn.scatter_add(1, ka[:, None], world.nvo.long()[:, None])
    world.nvx, world.nva, world.nvo = x, a, on & (x[:, 1] <= T2B_TH) & ~died & (world.v6st[:, 3] == 0)


def qh_add(world, q):
    """(q + x . qhw, x, may speak): the head for the caregiver's questions. x [n, 9] the last question word (what,
    where, how) x [1, hunger, fatigue]."""
    may = v1c_accept(world)[2]
    # [n, place, question]; place 0 is the latest
    ask = (world.nbuf[..., None] == C6_QPL[:3]) & ~world.nown[..., None]
    late = (ask.any(-1).long() * torch.tensor([4, 2, 1], device=dev)).argmax(1)
    on = may & ask.flatten(1).any(1) & ~(world.nown & (world.nbuf >= 0)).any(1)
    own = torch.stack([torch.ones_like(world.energy), 1 - 2 * world.energy / E_MAX, 2 * world.F - 1], -1)
    x = (ask[_ar(world.n), late].float()[:, :, None] * own[:, None, :]).flatten(1) * on.float()[:, None]
    return q + torch.einsum("nk,nka->na", x, world.qhw)[:, None].to(q.dtype), x, may


def qh_fit(world, x, a, goal, on):
    """One normalised learning step of the bodies on [n]: the value of action a [n] moves toward goal [n]."""
    w = world.qhw.gather(2, a[:, None, None].expand(-1, 9, 1))[:, :, 0]
    err = (goal - (x * w).sum(1)) * on.float()
    world.qhw = world.qhw.scatter_add(
        2, a[:, None, None].expand(-1, 9, 1), (QH_LR * err / ((x * x).sum(1) + QH_EPS))[:, None, None] * x[:, :, None]
    )
    world.qhn = world.qhn.scatter_add(1, a[:, None], on.long()[:, None])


def qh_learn(world, x, a, r, more, lk, kind):
    """The question head learns: the waiting frame with its reward and the discounted reward of now; then this frame
    learns at once, or waits when the next frame takes speaking too. Nothing is learned in an observer's scene or in
    the silence."""
    if world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH:
        world.qho = torch.zeros_like(world.qho)
        return
    qh_fit(world, world.qhx, world.qha, world.qhr + GAMMA_W * r, world.qho)
    on = x[:, ::3].any(1)
    qh_fit(world, x, a, r, on & ~more)
    world.qhx, world.qha, world.qhr, world.qho = x, a, r.clone(), on & more
    world.qhc[:, :, sum(int(int(world.nt87) >= e_) for e_ in V1_EDGE)] += _lg((x[:, ::3] != 0))
    sc_ = torch.where((lk >= 0) & (kind == 5), 0, torch.where((lk >= 0) & (kind == LK_A11Q), 1, 2))
    world.qhs = world.qhs.scatter_add(1, sc_[:, None], on.long()[:, None])
