"""Sounds and words: hearing a clip, babbling, the memory of which word was heard with which picture, and the learned
choice of the word to say."""

import torch
from .knobs import (
    BANKF, BB_D, BB_NVB, C6_CLS, C6_VAL, MAND_ALPHA, MAND_EPS, MAND_PRIOR, MD_CGZ, MD_REC5, MD_U, NM_CAPK, NM_CAPW,
    NM_CGREC, NM_CGZ, NM_DROPM, NM_KEEPM, NM_NK, NM_NP, NM_OWNZ, NM_Q, OP_PRES, RCN, SAY_OH, SAY_SL, SC_D, SC_LRMIN,
    SC_NINIT, SC_NU, SC_PRATE, TK_GREY, T_SILH, WH_E, WH_LR, WTAB_F, dev
)  # fmt: skip
from .cache import _BATCH, _KEPT, _Late, _ar, _ph_is
from .body import _hue_at, _whole, lang_hue, scat_win, think_norms, v6_feat, v6_push
from .brain import say2_state


def scat_update(world):
    """Once per finished listening trial: the four units that sort the heard colour words learn. The first four clips
    become the units; later the winner moves toward the clip, and p follows how often each unit wins. No reward and
    no word is used."""
    if world.scfz:
        return
    upd = world.sgfin & world.spbl & (world.spss >= 0) & world.rok
    if not bool(upd.any()):
        return
    n, ar = world.n, _ar(world.n)
    u = BANKF[world.spss.clamp(min=0)].reshape(n, SC_D)
    init = upd & (world.sch < SC_NINIT)
    lrn = (upd & (world.sch >= SC_NINIT)).float()
    k0 = world.sch.clamp(max=SC_NINIT - 1)
    world.scw[ar[init], k0[init]] = u[init]
    win = scat_win(u, world.scw, world.scp)
    oh = torch.nn.functional.one_hot(win, SC_NU).float()
    world.scn = world.scn + oh * lrn[:, None]
    lr = (1.0 / (world.scn.gather(1, win[:, None])[:, 0] + 1.0)).clamp(min=SC_LRMIN)
    world.scw = world.scw + (oh * (lr * lrn)[:, None])[..., None] * (u[:, None, :] - world.scw)
    world.scp = world.scp + lrn[:, None] * SC_PRATE * (oh - world.scp)
    world.sch = world.sch + upd.long()
    world.scw0 = torch.where((init & (world.sch == SC_NINIT))[:, None, None], world.scw, world.scw0)


def scat_assign(w, p, ids, n):
    """[n, clips] the unit each body gives to whole clips of the bank."""
    out = torch.empty(n, len(ids), dtype=torch.long, device=dev)
    for j, c_ in enumerate(ids):
        out[:, j] = scat_win(BANKF[c_].expand(n, SC_D), w, p)
    return out


def scat_pur(a, lab):
    """How well the units sort words. a [n, C] the unit of each clip, lab [C] its word -> purity [n], are the three
    words on three different units [n], counts [n, 4, 3]."""
    cnt = torch.einsum(
        "ncu,cw->nuw", torch.nn.functional.one_hot(a, SC_NU).float(), torch.nn.functional.one_hot(lab, 3).float()
    )
    arg = cnt.argmax(1)
    return (
        cnt.max(2).values.sum(1) / a.shape[1],
        (arg[:, 0] != arg[:, 1]) & (arg[:, 0] != arg[:, 2]) & (arg[:, 1] != arg[:, 2]),
        cnt,
    )


# babbling: the body says a syllable plan and remembers how its own voice sounded (world.bb*)
def babble_voice(R2):
    """[n] which of the four voices a body speaks with."""
    return torch.where(R2, (R2.long().cumsum(0) - 1) % BB_NVB, torch.arange(len(R2), device=dev) % BB_NVB)


def babble_step(world, R2):
    """After the step's feed, at the first waiting frame of a trial: the body babbles one plan and the running mean
    of that plan moves to the frame it hears. The draw is made at every call, so the stream does not depend on who
    babbles."""
    # in this run name_babble does the babbling, with the bank of names
    return name_babble(world)


# calling for food: state world.md* and world.hc*, apart from the hearing units and the babbling
def mand_call(world, R2, cl, att, cc_c):
    """The call for food. The body attends to the colour it sees, picks a plan by its own values for that colour (a
    random one in a few cases), says it in its own voice, and the caregiver's ear turns the sound into a word 0..2,
    or 3 when it is not understood. Returns cc_c with these calls put in. The [n, 4] draw is made at every call."""
    n, ar = world.n, _ar(world.n)
    u = torch.rand(n, 4, generator=world.mdgen, device=dev)
    go = cl & ~world.oblind
    if not bool(go.any()):
        return cc_c
    c = (att.float() @ MD_U.T).argmax(1)
    q = world.mdq[ar, c]
    tie = q >= q.max(1, keepdim=True).values
    kth = torch.minimum((u[:, 2] * tie.sum(1)).long(), tie.sum(1) - 1)
    greedy = ((tie.long().cumsum(1) == (kth + 1)[:, None]) & tie).long().argmax(1)
    plan = torch.where(u[:, 0] < MAND_EPS, (u[:, 1] * NM_NP).long().clamp(max=NM_NP - 1), greedy)
    # the body's own clip, heard by the caregiver's ear
    rep90_ = (u[:, 3] * 48).long().clamp(max=47)
    w = MD_REC5[plan, world.nvoice, rep90_]
    w = torch.where(w >= 0, w, torch.full_like(w, 3))
    world.mda, world.mdc, world.mdw = (
        torch.where(go, plan, world.mda),
        torch.where(go, c, world.mdc),
        torch.where(go, w, world.mdw),
    )
    return torch.where(go, w, cc_c)


def mand_finish(world, m, r, pf):
    """The trials that end now teach the calls: m [n] who is scored, r [n] the listener took the right cup, pf [n]
    the colour of the fruit's cup. Q(colour, plan) moves toward r, then the waiting call is cleared."""
    m = m & (world.mda >= 0)
    if bool(m.any()):
        b = torch.nonzero(m)[:, 0]
        c, a, rb = world.mdc[b], world.mda[b], r[b].float()
        q = world.mdq[b, c, a]
        world.mdq[b, c, a] = q + MAND_ALPHA * (rb - q)
        k = world.mdn[b]
        world.md50[b] += rb * (k < 50).float()
        world.mdh[b, k % 100] = rb
        world.mdn[b] = k + 1
        world.mdu[b] += (world.mdw[b] < 3).float()
        world.mdac[b] += (c == pf[b]).float()
    world.mda, world.mdc, world.mdw = (torch.where(world.sgfin, -1, v) for v in (world.mda, world.mdc, world.mdw))


def mand_listen(world):
    """A finished listening trial in which the body ate the fruit: what it heard the caregiver say is added to the
    running mean of the colour it ate from."""
    upd = world.sgfin & world.spbl & (world.spss >= 0) & world.rok & world.olc
    if not bool(upd.any()):
        return
    b = torch.nonzero(upd)[:, 0]
    c = world.spfc[b]
    k = world.hcn[b, c] + 1
    world.hcm[b, c] += (MD_CGZ.reshape(-1, BB_D)[world.spss[b]] - world.hcm[b, c]) / k[:, None]
    world.hcn[b, c] = k


def mand_start(world):
    """Once, before the first call: for each colour, the plan whose babble sounds most like what the caregiver said
    for it starts with a small value. This is how imitation enters."""
    world.mdon = True
    heard = world.bbc > 0
    has = (world.hcn > 0) & heard.any(1)[:, None]
    x, M = world.hcm.double(), world.bbm.double()
    d = (x**2).sum(-1)[:, :, None] - 2 * torch.einsum("ncd,npd->ncp", x, M) + (M**2).sum(-1)[:, None, :]
    pick = torch.where(heard[:, None, :], d, torch.full_like(d, float("inf"))).argmin(-1)
    world.mdhat = torch.where(has, pick, torch.full_like(pick, -1))
    b, c = torch.nonzero(has, as_tuple=True)
    world.mdq[b, c, pick[b, c]] = MAND_PRIOR


def nm_kth(mask, u):
    """[n] the place of the floor(u x count)-th True of each row of mask."""
    c = mask.sum(1)
    k = torch.minimum((u * c).long(), c - 1)
    return ((mask.long().cumsum(1) == (k + 1)[:, None]) & mask).long().argmax(1)


def name_babble(world):
    """Babbling over the 31 kept plans, in the fixed order of the quad: the body says the next plan, hears itself,
    and the mean of that plan moves. The caregiver hears it too (counted only)."""
    torch.rand(world.n, 2, generator=world.bbgen, device=dev)
    go = (_ph_is(world, 2)) & (world.otc == OP_PRES + 4 * world._onsw())
    # the schedule says which trials babble
    go = go & world.obab
    if not bool(go.any()):
        return
    b = torch.nonzero(go)[:, 0]
    k = world.nbk[b]
    p, r, v = world.NM_BORD[b % NM_Q, k % NM_NK], (k // NM_NK) % 6, world.nvoice[b]
    x = NM_OWNZ[p, v, r]
    world.bbn[b, p] += 1
    c = world.bbc[b, p] + 1
    world.bbm[b, p] += (x - world.bbm[b, p]) / c[:, None]
    world.bbc[b, p] = c
    world.nbk[b] = k + 1
    world.noov += NM_DROPM[p].sum()
    world.necho.index_add_(0, v, torch.stack([(NM_CGREC[p, v, r] == p).float(), torch.ones_like(c)], -1))


def nm_cap(world, rows, u, allow=None):
    """Which cup the caregiver names: a random one, but not the one the caregiver named last and none the caregiver
    named too often lately. Returns (slot, had to fall back on any)."""
    ref, hist, hn = world.nref[rows], world.nhist[rows], world.nhn[rows]
    last = torch.where(hn > 0, hist.gather(1, ((hn - 1) % NM_CAPW)[:, None])[:, 0], -1)
    ok = (ref != last[:, None]) & ((hist[:, None, :] == ref[:, :, None]).sum(-1) < NM_CAPK)
    if allow is None:
        has = ok.any(1)
        return nm_kth(torch.where(has[:, None], ok, torch.ones_like(ok)), u), ~has
    # allow: the cups the caregiver may name; none left under the rule: any allowed one; none allowed: any (third value
    # True)
    ok = ok & allow
    has, hal = ok.any(1), allow.any(1)
    return nm_kth(torch.where(has[:, None], ok, torch.where(hal[:, None], allow, torch.ones_like(ok))), u), ~has, ~hal


def name_hear(x, bbm, bbc):
    """The body's ear: [k] the plan whose own babble sounds nearest to the heard clip, among the plans it has
    babbled; -1 when there is none."""
    M64, x64 = bbm.double(), x.double()
    d = (x64**2).sum(-1)[:, None] - 2 * torch.einsum("kd,kpd->kp", x64, M64) + (M64**2).sum(-1)
    ok = (bbc > 0) & NM_KEEPM
    return torch.where(ok.any(1), torch.where(ok, d, torch.full_like(d, float("inf"))).argmin(1), -1)


def _tally(m, b, cols, masks):
    """m[b, cols[i]] += masks[i] for every i in one go (no body twice in b, no column twice in cols)."""
    at = _KEPT.cst.get(cols)
    if at is None:
        at = _KEPT.cst[cols] = torch.tensor(cols, device=dev)
    m[b[:, None], at] += torch.stack(masks, 1)


def _say_rows(H, cnt):
    """The part of say2_cands that depends on the memory alone, per slice: (the slice, its length, 1 - how evenly it
    is spread, may it be said)."""
    ar = _ar(H.shape[1])
    sq = {t_: (H[..., SAY_SL[t_][0] : SAY_SL[t_][1]] ** 2).sum(-1) for t_ in SAY_OH}
    heard, out = cnt > 0, []
    for c0, c1 in SAY_SL[:4]:
        hs = H[..., c0:c1]
        rn, some = hs.norm(dim=-1), [sq[t_] for t_ in SAY_OH if SAY_SL[t_][1] <= c0 or SAY_SL[t_][0] >= c1]
        ok = heard & (rn > 1e-6)
        if (c0, c1) in (SAY_SL[1], SAY_SL[2]):
            ok = ok & ((ar >= 36) & (ar < 42))[None]
        out.append((hs, rn, 1 - (some[0] if len(some) == 1 else torch.stack(some, -1).amax(-1)), ok))
    return out


def _say_cands(rows, x):
    """The candidates for each slice, from _say_rows and what is seen (x)."""
    out = []
    for (hs, rn, free, may), (c0, c1) in zip(rows, SAY_SL[:4]):
        xs = x[:, c0:c1]
        xn = xs.norm(dim=-1)
        sc = (hs * xs[:, None, :]).sum(-1) / (rn * xn[:, None]).clamp(min=1e-12) * free
        ok = may & (sc > 0)
        sc = torch.where(ok, sc, -float("inf"))
        top = ok & (sc == sc.max(1, keepdim=True).values)
        out.append(torch.where(ok.any(1) & (xn > 1e-6), torch.where(top, _ar(hs.shape[1]), hs.shape[1]).amin(1), -1))
    return torch.stack(out, 1)


def reflex_say2_pick(world, b, img):
    """Which plan the speaking bodies say: the word reflex. For each speaking action it takes the word whose
    remembered picture is nearest to what is seen."""
    return say2_pick1(world, b, img)


def say2_pick1(world, b, img):
    """The word of the reflex for the action chosen; what several parts need is read once."""
    sl = world.sysl[b]
    assert bool((sl >= 0).all()), "say2: a speaking body without a speaking action"
    if _BATCH.on:
        if _BATCH.pick is None:
            _BATCH.pick = _pick_rows(world, slice(None), img)
        allc, use = (x_ if x_ is None else x_[b] for x_ in _BATCH.pick)
    else:
        allc, use = _pick_rows(world, b, img)
    world.v2bc[b, 8] += use
    sp = allc.gather(1, sl[:, None])[:, 0]
    said = sp >= 0
    _tally(world.s2n, b, (0, 1, 2, 13), (torch.ones_like(said), said, ~said, (sl >= 4) & ~said))
    world.s2n[b, 3 + sl] += 1
    return sp


def _pick_rows(world, b, img):
    """What the bodies b would say by each speaking action, [k, 8], and whose name came from the words heard last."""
    H, cnt, feat, use = world.nH[b], world.nHc[b], v6_feat(world)[b], None
    x = torch.cat([_hue_at(img, b), feat], -1)
    rows = _say_rows(H, cnt)
    cand = _say_cands(rows, x)
    stc = say2_state(H, cnt)[0]
    # a word heard a moment ago that fits what is seen goes before the best remembered one
    c0, c1 = SAY_SL[0]
    hs, rn, free, _ = rows[0]
    xs = x[:, c0:c1]
    xn = xs.norm(dim=-1)
    cs = (hs * xs[:, None, :]).sum(-1) / (rn * xn[:, None]).clamp(min=1e-12)
    vh = world.v2bh[b]
    rec = (vh > 0) & (world.v2bn[b][:, None] - vh < RCN)
    ok = rec & (cnt > 0) & (rn > 1e-6) & (cs > 0) & (xn > 1e-6)[:, None]
    sc = torch.where(ok, cs, -float("inf"))
    best = sc.max(1).values
    pr = torch.where(ok & (sc == best[:, None]), _ar(H.shape[1]), H.shape[1]).amin(1)
    cur = cand[:, 0].clamp(min=0)[:, None]
    std = cs.gather(1, cur)[:, 0]
    std = torch.where(cand[:, 0] >= 0, std, -float("inf")) + 1e-6
    use = ok.any(1) & (best > std)
    cand = torch.cat([torch.where(use, pr, cand[:, 0])[:, None], cand[:, 1:]], 1)
    # with a covered cup in view the reflex reads the kept picture instead
    up, lo = think_norms(img) if _whole(img) else think_norms(img[b])
    up, lo = (up[:, 1][b], lo[:, 1][b]) if _whole(img) else (up[:, 1], lo[:, 1])
    keep = (world.c4ma[b] >= 0) & (up < TK_GREY) & (lo < TK_GREY)
    mem = _say_cands(rows, torch.cat([world.c4mh[b], feat], -1))
    cand = torch.cat([torch.where(keep[:, None], mem[:, :3], cand[:, :3]), cand[:, 3:]], 1)
    return torch.cat([cand, stc.flatten(1)], 1), use  # speaking action 6 + j says [:, j]


def say2_hear(world, b, p):
    """The bodies b hear their own word p: it enters the buffer of heard words like any other. The memory of names
    (nH) is not written."""
    v6_push(world, b, p)
    world.s2own[b] = p
    # place 0 now holds the body's own word
    world.nown[b, 0] = True
    world.s2n[b, 11] += 1


# the caregiver reads what a body says and where its head points, and only in v1c_state its hunger and fatigue


# the caregiver's parser and the table question x word class know the classes 0-5: an action word is 'anything else'
# (5) there
def v1c_cls(p):
    """(class [..], value [..]) of the heard plans p; an action word counts as class 5 with value -1."""
    q = p.clamp(min=0)
    act = C6_CLS[q] == 6
    return torch.where(p >= 0, torch.where(act, 5, C6_CLS[q]), 5), torch.where((p >= 0) & ~act, C6_VAL[q], -1)


def v2b_heard(world, b, ph):
    """The bodies b just heard the plans ph (-1 none): their count of heard words goes up and the plan is stamped
    with it."""
    ok = ph >= 0
    bb, pp = b[ok], ph[ok]
    world.v2bn[bb] += 1
    world.v2bh[bb, pp] = world.v2bn[bb]


def v1c_clip(world, b, w, img, u, assoc, quad=False):
    """The caregiver says plan w to the bodies b: the sound goes through the body's ear, into the buffer of heard
    words and, with assoc, into the memory of names."""
    if _BATCH.on:  # heard at the end of v1c_step (_clips)
        late = _Late()
        _BATCH.clips.append((b, w, assoc, quad, late))
        return late
    return v1c_clip1(world, b, w, img, u, assoc, quad)


def _clips(world, img, u):
    """All clips of one v1c_step at once (no body is in two of them). assoc of a clip: True, False or a mask of its
    bodies. The clips that may write to the memory come first."""
    todo, _BATCH.on, _BATCH.pick, _BATCH.clips = _BATCH.clips, False, None, []
    if not todo:
        return
    todo.sort(key=lambda one: 2 if one[3] else 1 if one[2] is False else 0)
    size = [len(one[0]) for one in todo]
    own, mem = (
        sum(s_ for s_, one in zip(size, todo) if not one[3]),
        sum(s_ for s_, one in zip(size, todo) if one[2] is not False),
    )
    b, w = torch.cat([one[0] for one in todo]), torch.cat([one[1] for one in todo])
    js = []
    if own:
        b_ = b[:own]
        world.c6j[b_] = j_ = (world.c6j[b_] + 1 + (u[b_, 7] * 49).long().clamp(max=48)) % 50
        js.append(j_)
    if own < len(b):
        b_ = b[own:]
        world.nlj[b_] = j_ = (world.nlj[b_] + 1 + (u[b_, 3] * 49).long().clamp(max=48)) % 50
        js.append(j_)
    j = torch.cat(js)
    hear, wc = w >= 0, w.clamp(min=0)
    ph = torch.where(hear, name_hear(NM_CGZ[wc, j // 10, 6 + j % 10], world.bbm[b], world.bbc[b]), -1)
    world.cgn[b] += hear
    at = torch.nonzero(hear)[:, 0]
    v6_push(world, b[at], ph[at])
    if mem:
        b_, p_ = b[:mem], ph[:mem]
        if any(torch.is_tensor(one[2]) for one in todo):
            p_ = torch.where(
                torch.cat(
                    [
                        one[2] if torch.is_tensor(one[2]) else torch.ones_like(one[0], dtype=torch.bool)
                        for one in todo
                        if one[2] is not False
                    ]
                ),
                p_,
                -1,
            )
        world.nH[b_], world.nHc[b_] = _assoc(
            world.nH[b_], world.nHc[b_], p_, torch.cat([_hue_at(img, b_), v6_feat(world)[b_]], -1)
        )
        v2b_heard(world, b_, p_)
    world.c6v[3] += (hear & (C6_CLS[wc] == 1)).sum()
    world.c6ph[b] = ph
    for one, ph_ in zip(todo, ph.split(size)):
        for fn in one[4].todo:
            fn(ph_)


def v1c_clip1(world, b, w, img, u, assoc, quad=False):
    """The caregiver says plan w; the hearing bodies are found once. Voices and repeats stay inside the pool of the
    run."""
    if quad:
        world.nlj[b] = j = (world.nlj[b] + 1 + (u[b, 3] * 49).long().clamp(max=48)) % 50
    else:
        world.c6j[b] = j = (world.c6j[b] + 1 + (u[b, 7] * 49).long().clamp(max=48)) % 50
    hear, wc = w >= 0, w.clamp(min=0)
    ph = torch.where(hear, name_hear(NM_CGZ[wc, j // 10, 6 + j % 10], world.bbm[b], world.bbc[b]), -1)
    world.cgn[b] += hear
    at = torch.nonzero(hear)[:, 0]
    v6_push(world, b[at], ph[at])
    if assoc:
        world.nH[b], world.nHc[b] = _assoc(
            world.nH[b], world.nHc[b], ph, torch.cat([_hue_at(img, b), v6_feat(world)[b]], -1)
        )
        v2b_heard(world, b, ph)
    world.c6v[3] += (hear & (C6_CLS[wc] == 1)).sum()
    world.c6ph[b] = ph
    return ph


def _assoc(H, cnt, p_hat, h):
    """The memory of names: the row of the heard plan moves toward what is seen now (feature vector h). H and cnt are
    the caller's own copies and are changed in place."""
    k = _ar(H.shape[0]) if H.shape[0] == 4 * NM_Q else torch.arange(H.shape[0], device=H.device)
    pc, ok = p_hat.clamp(min=0), p_hat >= 0
    c = cnt[k, pc] + ok
    cnt[k, pc] = c
    eta = torch.where(ok, (1.0 / c.clamp(min=1).float()).clamp(min=0.02), 0.0)
    old = H[k, pc]
    H[k, pc] = old + eta[:, None] * (h - old)
    return H, cnt


# The learned choice of a word. The reflex names a candidate first; what follows may replace it by another word the
# body has heard, and learns from the food the answer brought.
def wt_rows(x):
    """[k, 4] the row of the table for each slice of what is seen: the name (its two hues, 36 rows), the upper band
    (6), the lower band (6), the place (3); -1 when the slice shows nothing."""
    xs_ = [x[:, c0:c1] for c0, c1 in SAY_SL[:4]]
    row = torch.stack(
        [6 * xs_[1].argmax(1) + xs_[2].argmax(1), 36 + xs_[1].argmax(1), 42 + xs_[2].argmax(1), 48 + xs_[3].argmax(1)],
        1,
    )
    return torch.where(torch.stack([v_.norm(dim=-1) for v_ in xs_], 1) > 1e-6, row, -1)


def wt_update(L, N, M, b, row, w, G, keep):
    """The food G (0 or 1) for the word w said in row `row` enters the table, in place: old counts fade by `keep`,
    tries and foods are added, misses in a row are counted."""
    L[b, row] = L[b, row] * keep
    N[b, row] = N[b, row] * keep
    L[b, row, w] += G
    N[b, row, w] += 1
    M[b, row] = torch.where(G > 0, torch.zeros_like(M[b, row]), M[b, row] + 1)


def wt_live(world):
    """Is this a frame of the run itself (not an observer's scene, not the silence at the end)? Outside it nothing
    is drawn or learned."""
    return world.apo is None and world.bso is None and int(world.nt87) < T_SILH


# The head that chooses the word: a score for every heard word from five values and five learned weights.
def wh_see(world, b, img):
    """[k, 31] what the bodies b see now, as the reflex reads it: 12 hue units of the middle patch (the kept ones
    when the cup is covered) and the body's own state."""
    x = torch.cat([lang_hue(img[b])[:, 1], v6_feat(world)[b]], -1)
    up, lo = think_norms(img[b])
    use = (world.c4ma[b] >= 0) & (up[:, 1] < TK_GREY) & (lo[:, 1] < TK_GREY)
    x = torch.where(use[:, None], torch.cat([world.c4mh[b], x[:, 12:]], -1), x)
    return x


def wh_sim(H, x):
    """[k, 4, P] how well every word fits what is seen, per slice: the cosine to the word's row x (1 - how evenly the
    row is spread); 0 for an empty row."""
    out = []
    for c0, c1 in SAY_SL[:4]:
        hs, xs = H[..., c0:c1], x[:, c0:c1]
        rn, xn = hs.norm(dim=-1), xs.norm(dim=-1)
        conc = torch.stack(
            [
                (H[..., SAY_SL[t_][0] : SAY_SL[t_][1]] ** 2).sum(-1)
                for t_ in SAY_OH
                if SAY_SL[t_][1] <= c0 or SAY_SL[t_][0] >= c1
            ],
            -1,
        ).amax(-1)
        out.append((hs * xs[:, None, :]).sum(-1) / (rn * xn[:, None]).clamp(min=1e-12) * (1 - conc))
    return torch.stack(out, 1)


def wh_vals(sim, cnt, L, N, told):
    """[k, P, 5] the five values of every word: how well it fits, how often it was heard, how often saying it here
    was fed, how often it was not, how often the caregiver told it here."""
    return torch.stack(
        [sim, cnt.to(sim.dtype).clamp(max=6) / 6, L / (N + 0.5), (N - L).clamp(max=3) / 3, told.clamp(max=3) / 3], -1
    )


def wh_recent(world, b, img, sim, cnt, x, j):
    """The fit in the name slice also favours a word heard a moment ago, by the same rule as the reflex: if its
    cosine beats the standing candidate, the cosine counts in full."""
    c0, c1 = SAY_SL[0]
    hs, xs = world.nH[b][..., c0:c1], x[:, c0:c1]
    rn, xn = hs.norm(dim=-1), xs.norm(dim=-1)
    cs = (hs * xs[:, None, :]).sum(-1) / (rn * xn[:, None]).clamp(min=1e-12)
    new = (
        (world.v2bh[b] > 0)
        & (world.v2bn[b][:, None] - world.v2bh[b] < RCN)
        & (cnt > 0)
        & (rn > 1e-6)
        & (cs > 0)
        & (xn > 1e-6)[:, None]
    )
    low = -float("inf")
    s = torch.where((cnt > 0) & (rn > 1e-6) & (sim > 0), sim, low)
    best = s.max(1, keepdim=True).values
    # the reflex's own word: ties go to the smallest plan
    at = torch.where(s == best, torch.arange(s.shape[1], device=s.device), s.shape[1]).amin(1, keepdim=True)
    best = torch.where(best > low, cs.gather(1, at), low) + 1e-6
    name = j == 0
    up, lo = think_norms(img[b])
    name = name & ~((world.c4ma[b] >= 0) & (up[:, 1] < TK_GREY) & (lo[:, 1] < TK_GREY))
    return torch.where(name[:, None] & new & (cs > best), cs, sim)


def wh_choose(val, wt, pool, u, e):
    """([k] the word, [k] was it a try?). val [k, P, 5], wt [k, 5], pool [k, P] the heard words, u [k, 1 + P] the
    draws or None (no try, a tie goes to the smallest plan). The largest weighted sum wins; with chance e the choice
    is made by fit plus noise instead."""
    low = -float("inf")
    s = torch.where(pool, (val * wt[:, None]).sum(-1), low)
    top = pool & (s == s.max(1, keepdim=True).values)
    if u is None:
        return torch.where(top, torch.arange(pool.shape[1], device=pool.device), pool.shape[1]).amin(
            1
        ), torch.zeros_like(pool[:, 0])
    tr = u[:, 0] < e
    return torch.where(
        tr, torch.where(pool, val[..., 0] + 0.5 * u[:, 1:], low).argmax(1), torch.where(top, u[:, 1:], -1.0).argmax(1)
    ), tr


def wh_say2_pick(world, b, img):
    """Stands in the place of say2_pick. The reflex runs first; then, for a name, a colour or a place with something
    in view and at least one word heard, the head's word replaces the reflex's, also where the reflex would be
    silent. The draws are made at every call in the run."""
    sp = reflex_say2_pick(world, b, img).clone()
    u = (
        torch.rand(world.n, 1 + NM_NP, generator=world.whgen, device=world.whgen.device).to(world.wh.device)[b]
        if wt_live(world)
        else None
    )
    world.wtcur[b] = -1
    if len(b) == 0:
        return sp
    sl, x, cnt = world.sysl[b], wh_see(world, b, img), world.nHc[b]
    j = sl.clamp(min=0, max=3)
    row, pool = wt_rows(x).gather(1, j[:, None])[:, 0], cnt > 0
    # a colour slice says colour words only
    hue = torch.arange(NM_NP, device=pool.device)
    pool = pool & (((j == 0) | (j == 3))[:, None] | ((hue >= 36) & (hue < 42)))
    q = torch.nonzero((sl < 4) & (row >= 0) & pool.any(1))[:, 0]
    if len(q) == 0:
        return sp
    bb, rr, ff = b[q], row[q], sp[q]
    val = wh_vals(
        wh_sim(world.nH[bb], x[q])[torch.arange(len(q), device=q.device), j[q]],
        cnt[q],
        world.wtL[bb, rr],
        world.wtN[bb, rr],
        world.whtd[bb, rr],
    )
    # the reflex's rule for a word heard a moment ago
    val[..., 0] = wh_recent(world, bb, img, val[..., 0], cnt[q], x[q], j[q])
    w, tr = wh_choose(val, world.wh[bb], pool[q], None if u is None else u[q], WH_E)
    sp[q] = w
    world.wtcur[bb] = rr * NM_NP + w
    world.whv[bb] = val[torch.arange(len(q), device=q.device), w]
    said3 = torch.stack([torch.ones_like(w), (w != ff).long(), tr.long()], 1)
    world.wtc[bb, rr, :3] += said3
    world.wtw[bb, :3] += said3
    return sp


def wh_learn(world, b, j_, g_):
    """The waiting words of the bodies b learn from their food g_ (0 or 1): err = food - score, and the weights move
    by a normalised step."""
    now = world.whx[b, j_]
    err = g_ - (world.wh[b] * now).sum(-1)
    world.wh[b] += WH_LR * err[:, None] * now / ((now**2).sum(-1, keepdim=True) + 0.1)


def wh_a3b(world, j3):
    """In the scene where the body says which cup to take, only a colour word is learned, and nothing when the
    caregiver heard a name in that trial (the caregiver does not feed one then)."""
    named = (v1c_cls(world.c6h)[0] == 0).any(1)
    world.wtr[j3 & named] = -1
    world.wtr[j3[:, None] & (C6_CLS[world.wtr.clamp(min=0) % NM_NP] != 1)] = -1


def wh_told(world, img, lk, kk):
    """When the caregiver tells the right answer after a wrong one, the word the body heard is counted for what is in
    view."""
    if not wt_live(world):
        return
    b = torch.nonzero((kk == 5) & (lk == 5) & ~world.c6ok & (world.c6ph >= 0))[:, 0]
    if len(b):
        rows = wt_rows(wh_see(world, b, img))
        i, j = torch.nonzero(rows >= 0, as_tuple=True)
        world.whtd[b[i], rows[i, j], world.c6ph[b[i]]] += 1


def say2_pick(world, b, img):
    """Which word the bodies b say: the reflex proposes, the learned head may put another heard word in its place."""
    return wh_say2_pick(world, b, img)


def wt_learn(world):
    """At the start of v1c_step, when the food for the last answer arrives: the waiting words learn from it and are
    cleared."""
    if not wt_live(world):  # nothing is learned in an observer's scene or in the silence
        return
    fl = world.wtfl
    if not bool(fl.any()):
        return
    G = world.wtpy.to(world.wtL.dtype)
    for j_ in (0, 1):
        b = torch.nonzero(fl & (world.wtr[:, j_] >= 0))[:, 0]
        if len(b):
            rw, g_ = world.wtr[b, j_], G[b]
            wh_learn(world, b, j_, g_)
            wt_update(world.wtL, world.wtN, world.wtm, b, rw // NM_NP, rw % NM_NP, g_, WTAB_F)
            fd = (g_ > 0).long()
            world.wtc[b, rw // NM_NP, 3] += 1
            world.wtc[b, rw // NM_NP, 4] += fd
            world.wtw[b, 3] += 1
            world.wtw[b, 4] += fd
    world.wtr[fl] = -1
    world.wtfl, world.wtpy = torch.zeros_like(fl), torch.zeros_like(world.wtpy)
