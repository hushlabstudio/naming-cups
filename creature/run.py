"""One run: the loop over the steps, the learning step, the nights, the log. Run it with the option line of a run
(k=v ..)."""

import json
import sys
import time
import torch
from . import learner, state
from .knobs import (
    BABBLE, BB_META, BB_SHA, BIL_N, BITE, C2OW_NX, C2SM_M, CKPT, FOOD, FSPA, GAMMA_W, GEN, GHID, KC_N,
    K_A12, L12R_STOP, LK_A11Q, LORG, LRNORM_, MAND_T0, NAMES, NG, NM_NX, NM_Q, OPT, OP_PRES, REACH, RPKS,
    RSAVE, SCG, SC_GAM, SC_GREF, SC_META, SC_SHA, SGX, SIGE, SIGF, SIGHT, SIGK, SIGL, T2G0, TP_S, T_SILH, V6,
    V6_LKLIVE_T, WHPR, WHSK, dev, food_val, say2_brain
)  # fmt: skip
from .options import DATA, ROOT
from .cortex import sight_kind
from .cache import _KEPT, _ar, _lg, _ph_is
from .trial import bearing, name90_seg, tp_eat, tp_init, tp_out, tp_u, tp_view
from .world import World, develop
from .body import Senses, fam_update, sg_feat, trk_init, v6_emote, v6_feed, v6_lp, v6_tick, v6_utter
from .recorder import VREC
from .brain import (
    c2av_shut, c2la_add, c2sm_night, feed_all, nv_learn, qh_learn, rcp_pull, rpk_get, rpk_new, rpk_pair, rpk_put,
    say2_mask, say2_split, say2_tie, t2b_gain, v1c_accept, v1c_ext
)  # fmt: skip
from .words import babble_step, babble_voice, mand_call, mand_finish, mand_listen, mand_start, scat_update
from .caregiver import (
    cgx_answer, l3s_step, name87_step, name88_look, v1c_state, v1c_step, v1d_seg, v2b_ask, v2b_gain, wh_late
)  # fmt: skip
from .record import (
    _rs_gdig, babble_row, ckpt_save, mand_judge, mand_row, name87_stats, name89_out, op_cap, op_row, rs_save,
    scat_audit, scat_row, sig_g73, sig_row73, v6_cfg, v6_out, wh_out, wt_out, wt_row
)  # fmt: skip


def run(steps, lineage, seed, policy, tag, live=False):
    """One run of all bodies from the first step to the last. Returns the log; the records go to the folder results."""
    rs_g0_ = _rs_gdig() if RSAVE else None  # the module names as run() begins: the save keeps the ones that change
    gen = torch.Generator(device=dev).manual_seed(seed)
    g = torch.load(DATA / "genes.pt", weights_only=True)
    g = g.repeat(int(OPT.get("tile", 1)), 1)  # the genomes, once for each of the four arms
    ph, A = sight_kind(g), len(g)
    # four arms of the same NM_Q bodies: bodies i, i + NM_Q, i + 2 NM_Q and i + 3 NM_Q (a quad) are copies that differ
    # only in what the caregiver does
    assert A == 4 * NM_Q and torch.equal(ph.view(4, NM_Q), ph[:NM_Q][None].expand(4, -1)), (
        "name needs 4 x NM_Q bodies with the same phenotype in the four blocks (tile=4)"
    )
    R, ci = ph // 3, ph % 3
    world = World(A, gen)
    world.sight = torch.tensor(SIGHT, device=dev)[R]
    world.colour = ci.float() * 0.5
    # each quad has one voice of its own
    world.nvoice = babble_voice(R[:NM_Q] >= 2)[_ar(A) % NM_Q]
    world.nvsame = bool(torch.equal(world.nvoice, babble_voice(R >= 2)))
    senses = Senses(ph, gen)
    develop(world, senses, int(OPT.get("dev", 200)), gen)
    # develop() ran the stage already, to set the scale of the senses: the counts start with the run
    world.ost.zero_(), world.ocho.zero_(), world.ocor.zero_()
    # the trial counts of the coloured cups too
    world.ocn.zero_()

    state.FWD = None

    state.ORG = torch.zeros(A, NG, device=dev)
    # the strength of each organ, the same in every body
    for kv in [x for x in OPT.get("orgset", "").split(",") if x]:
        state.ORG[:, NAMES.index(kv.split(":")[0])] = float(kv.split(":")[1])
    fit = torch.zeros(A, device=dev)
    leak0 = torch.full((A,), float(OPT.get("leak", 0.9)), device=dev)

    br = say2_brain(
        A,
        64,
        gen,
        leak0,
        n_extra=8 + 8 + 15 + (KC_N + BIL_N) + 32 + SIGK + SGX + NM_NX + 16 + 4 + C2OW_NX + 3,
        route=bool(GHID),
    )
    br.start(1)
    # an innate small bias to speak, a weight like any other: learning may change it
    br.W[:, br.nh - 1, 6:] += V6["sb"]
    world.F.zero_(), world.v6n.zero_(), world.v6f.zero_(), world.v6st.zero_()
    # the generation change is not part of this text
    assert GEN > steps, "the change of generations is not part of this text"
    print("v6cfg", json.dumps(v6_cfg(steps)), flush=True)
    # the map of where things were seen, its speed and the last picture start at 0
    trk_init(br)

    beta = torch.full((A,), learner.BETA, device=dev)
    gam = torch.full((A,), GAMMA_W, device=dev)
    alive1 = torch.ones(A, 1, dtype=torch.bool, device=dev)
    # checked once: while the fruit is hidden, nothing the brain gets tells under which cup it is
    print("opcap", json.dumps(op_cap(br, senses, world, alive1)), flush=True)
    OPR = {}  # the records for the end file
    NPR = {}
    OLZ = None
    s = feed_all(br, senses, world, alive1)
    # the call for food: its head (0 at the start), the call each body has out, and streams of its own for the tries
    sgF = s["col"].shape[-1] + 1  # how many numbers the call head reads
    Wc = torch.zeros(A, sgF, SIGK, device=dev)
    cc_c, cc_q, cc_f = (
        torch.full((A,), -1, dtype=torch.long, device=dev),
        torch.zeros(A, device=dev),
        torch.zeros(A, sgF, device=dev),
    )
    SGST, SGC, SGBAD = torch.zeros(4, device=dev), torch.zeros(3 * SIGK, device=dev), torch.zeros((), device=dev)
    # the greedy call and its counts (record)
    cc_g, SGCG, SGPB = (
        torch.full((A,), -1, dtype=torch.long, device=dev),
        torch.zeros(3 * SIGK, device=dev),
        torch.zeros((), device=dev),
    )
    # the columns of the hidden layer h that hold name x hue
    nm_e0 = learner.N_R + learner.N_M + 64 + br.n_extra - NM_NX
    sg_e0 = nm_e0 - SIGK - SGX  # the first column of the heard colour word
    assert sg_e0 + SIGK + SGX + NM_NX == br.nh - 1, "word columns"
    sg_hm = torch.ones(br.nh, device=dev)
    sg_hm[sg_e0 : sg_e0 + SIGK + SGX] = 0
    sg1, sg2 = (torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + o) for o in (72, 73))

    # what cannot be said now is shut; a is the action the stage gets, ab the one the brain chose (speaking has
    # several there, one on the stage)
    q0s_ = say2_mask(world, s["q"])
    a, ab = say2_split(world, say2_tie(world, q0s_, br.act(q0s_, gen, True)[:, 0]))
    dwin = torch.zeros((), device=dev)  # resets since the last log line
    fruit, poison, eats = torch.zeros(A, device=dev), torch.zeros(A, device=dev), torch.zeros(A, device=dev)
    acts = torch.zeros(learner.N_A, device=dev)
    log, win, t0 = [], int(OPT.get("win", 2000)), time.time()
    R2 = R >= 2
    fd, nd = torch.zeros(A, device=dev), torch.zeros(A, device=dev)  # fruit eaten in the dark, steps in the dark
    rec = []
    ehc = torch.zeros(4, device=dev)
    # night: every DAY steps the world stands still for a night, and REPLAY random moments of the last MEM steps are
    # gone through once more by the action values
    DAY, MEM, REPLAY = int(OPT.get("day", 400)), 200, int(OPT.get("replay", 0))
    arA = _ar(A)
    buf = None
    drinks = torch.zeros(A, device=dev)  # water drunk (there is none in this run)
    alive_g = torch.ones(A, dtype=torch.bool, device=dev)  # still running
    HN = torch.zeros(2, A, device=dev)  # sum of |h|^2 and the number of steps, per body (record)
    tfirst, life_len = torch.zeros(A, device=dev), torch.zeros(A, device=dev)
    # two kinds of fruit look different and taste different to each body: the labels and the taste memory
    tp_init(world, seed)
    # on how many frames (rcfx) the reflexes and (rclt) the look-ahead moved the action values (record)
    world.rcfx, world.rclt = torch.zeros(A, dtype=torch.long, device=dev), torch.zeros(A, dtype=torch.long, device=dev)
    rs_t0_ = 0
    if VREC.ON:
        VREC.start(world, rs_t0_, tag, seed, steps, policy, DAY, MEM, REPLAY)
    for t in range(rs_t0_ + 1, steps + 1):
        if VREC.ON and RSAVE and t - 1 in RSAVE:  # what is recorded so far is written before the save
            VREC.flush(t - 1, True)
        if RSAVE and t - 1 in RSAVE:  # a save the run can go on from
            rs_save(sys._getframe(), world, br, senses, rs_g0_, seed, tag, t - 1)
        br.tag(s, ab[:, None], alive1)
        dk = world.dark > 0  # the frame the action was chosen on was dark
        e_before = world.energy.clone()
        if VREC.ON:
            VREC.step(t)
        ang_r, dist_r = bearing(world)
        reach = ((dist_r < REACH) & (ang_r.abs() < BITE)).any(1) & R2  # a bite now would get a fruit
        hungry, full = reach & (e_before < 0.5), reach & (e_before > 1.0)
        ehc += torch.stack([hungry.sum(), (hungry & (a == 3)).sum(), full.sum(), (full & (a == 3)).sum()]).float()
        world.rok = alive_g & R2
        # the schedule gives looks from the start on
        world.nmon = True
        lk0 = world.lk.clone()
        lkk0 = world.lkk.clone()  # the step rewrites it when a look ends
        # the age in steps; and was this a window frame of a name trial with a word heard?
        world.nt87 = t
        wn87 = world.nmtr & (_ph_is(world, 3)) & (world.nph >= 0)
        # the phase the action was chosen in: a bite in the window ends the expecting
        tkph0_ = world._ophase()
        # was the action chosen in the open window of a free stretch?
        t2bf_ = (_ph_is(world, 3)) & (world.oact == K_A12) & (world.lk < 0) & ~world.odone & (world.ocur < 0)
        if t >= T2G0:  # the last stretch pays no novelty
            t2bf_ = torch.zeros_like(t2bf_)
        # no novelty paid yet in this stretch (asked before t2b_gain may say so)
        nvf_ = t2bf_ & ~world.t2bs
        # will the body really bite on this step?
        smb_ = (a == 3) & (_ph_is(world, 3)) & ~world.odone & (world.lk < 0) & (world.F < 1)
        r, died, af, ap = world.step(a)
        _KEPT.d.clear()  # nothing is kept over a step of the world
        # the reward: a fruit by hunger, minus a reset, minus effort, plus a little for learning something (the learning
        # progress before this step)
        lp6, fed6 = v6_lp(world), torch.zeros_like(af)
        # with a set point: hunger is measured from it
        r = af.float() * food_val(e_before, FSPA == 2) - died.float() - V6["re"] * world.v6ea / FOOD + V6["ri"] * lp6
        if t >= T2G0:  # the last stretch pays no learning progress either
            r = af.float() * food_val(e_before, FSPA == 2) - died.float() - V6["re"] * world.v6ea / FOOD
        # minus the fatigue gained, plus the fatigue lost
        r = r - world.v6fd
        # shortfall or surplus: what a bite was worth minus what was expected of the cup; it fades by 0.95 a step
        bite6_ = (a == 3) & (tkph0_ == 3)
        world.tkd = torch.where(bite6_, af.float() * food_val(e_before, FSPA == 2) - world.tka, world.tkd * 0.95)
        if VREC.REC:
            VREC.reward0(world, r, af, ap, died, e_before, lp6)
        # the small sure reward for skipping and what the caregiver still owes, inside this step's reward
        r = r + v2b_gain(world, e_before)
        # a pattern never seen before pays once; r keeps its very bits where nothing is paid
        t2bb_ = t2b_gain(world, senses.img, t2bf_)
        r = torch.where(t2bb_ > 0, r + t2bb_, r)
        if t < T2G0:  # the novelty head learns this bonus alone
            nv_learn(world, s["nvx"], ab, nvf_, t2bb_, died)
        # a fruit just eaten: energy and reward by its size, the innate preference, the memory of the taste
        r = tp_eat(world, af, world.tpk, world.tps, FOOD, e_before, r, 0)
        fd += (af & dk).float()
        nd += dk.float()
        fruit += af.float()
        drinks += world.drank.float()
        poison += ap.float()
        eats += (a == 3).float()
        acts += (torch.nn.functional.one_hot(ab, learner.N_A) * R2[:, None]).sum(0).float()
        dwin += (died & R2).sum()
        # a new trial draws the kind and the size of its fruit; only the feed_all below shows them

        tpu_ = tp_u(seed, t, A).to(dev)
        tpnew_ = (world.otc == 0) & (world.tpo != 0)
        world.tpk = torch.where(tpnew_, (tpu_[:, 0] < 0.5).long(), world.tpk)
        world.tps = torch.where(tpnew_, TP_S[0] + (TP_S[1] - TP_S[0]) * tpu_[:, 1], world.tps)
        world.tpo = world.otc.clone()
        state.TPV = tp_view(world)
        if VREC.REC:
            VREC.live = True
        s2 = feed_all(br, senses, world, alive1, a)
        if VREC.REC:
            VREC.frame(world, senses, s2, t2bb_)
        # what is seen now enters the novelty memory after the brain has read how new it was
        fam_update(world, senses.img)
        # nobody else sees kinds and sizes
        state.TPV = None
        # the next action is chosen before the caregiver acts: to speak or not is the brain's own choice
        qs2 = say2_mask(world, s2["q"])
        # record only
        world.rcfx += _lg(
            ((s2["q"] != s2["q0"]).flatten(1).any(1) if "q0" in s2 else torch.zeros(A, dtype=torch.bool, device=dev))
        )
        if "lg" in s2:  # did the look-ahead move anything on this frame?
            rctb_ = s2["h"].shape[-1] - 1 - NM_NX + 108 + 57 * V6["u8q"]
            rcbv_ = GAMMA_W * br.W[:, rctb_ + 2, 3] * s2["lg"]
            world.rclt += _lg(((s2["h"][:, 0, rctb_ + 4] * rcbv_ != 0) | (s2["h"][:, 0, rctb_] * rcbv_ != 0)))
        # which actions were impossible on the frame just shown; kept with this step's memory
        avs2_ = c2av_shut(world)
        if VREC.REC:
            VREC.before(gen)
        a2 = br.act(qs2, gen, True)[:, 0]
        if VREC.REC:
            VREC.chose(qs2, a2, gen)
        a2, a2b = say2_split(world, say2_tie(world, qs2, a2))
        if VREC.REC:
            VREC.put("atie", a2b)
        # in a few trials the caregiver shows how it is done: the body is made to say the upper colour, then the lower
        # one
        if not (world.apo is not None or world.bso is not None or int(world.nt87) >= T_SILH):
            # only the presentation frames of the trial itself, not a look inside it
            dm6_ = world.a3dm & v1c_accept(world)[2] & (world.oact == 5) & (world.lk < 0)
            if bool(dm6_.any()):
                a2, a2b = say2_split(world, torch.where(dm6_, torch.where(world.otc == 0, 7, 8), a2b))
                world.a3dc[:, 1] += _lg(dm6_)
        # the calls of the trials that have just ended are judged, then new calls are made at the last frame of the
        # presentation
        sg_ph = world._ophase()
        # must stay 0: the cup with the fruit stands where the record says
        SGBAD += (R2 & (sg_ph == 3) & (world.ocs[arA, world.ofc] != world.ofs)).sum()
        # drawn on every step, so the stream does not depend on who is asked
        sg_rt = torch.randint(0, 3, (A,), generator=sg2, device=dev)
        sg_u, sg_rc = torch.rand(A, generator=sg1, device=dev), torch.randint(0, SIGK, (A,), generator=sg1, device=dev)
        # ties are broken by a tiny noise (all weights are 0 at the start)
        sg_tn = torch.rand(A, SIGK, generator=sg1, device=dev) * 1e-7
        # the call is right when it names the colour of the cup with the fruit
        sg_f, sg_pf = world.sgfin & world.rok, world.spfc
        # every finished listening trial teaches the hearing of colour words once
        scat_update(world)
        # the body babbles once in a trial meant for it
        babble_step(world, R2)
        # a name trial: the caregiver says a name in the last frame of the wait
        name87_step(world, senses.img, t)
        name87_stats(world, s["h"][:, 0], s2["h"][:, 0], wn87, nm_e0, beta, R2)
        # a look: the caregiver points, says a name, and the body hears it while it sees the cup
        name88_look(world, senses.img, t)
        # which colour word was heard with which colour; the first guess for the calls comes from it
        if t == MAND_T0:
            mand_start(world)
        mand_listen(world)
        sg_v, sg_c = sg_f & (cc_c >= 0), cc_c
        # the caregiver takes the cup of the colour the caregiver heard, any cup for no word
        sg_rcall = (torch.where(cc_c < 3, cc_c, sg_rt) == sg_pf).float()
        sg_bl = sg_mi = sg_v & ~world.spbl
        sg_ok = sg_rcall > 0
        sg_lr = SIGL / ((cc_f * cc_f).sum(-1) + 1.0)  # a learning step that cannot overshoot
        # only calls made with the fruit in sight teach the head
        Wc[arA, :, cc_c.clamp(min=0)] += (sg_lr * (sg_rcall - cc_q) * (sg_mi & (world.mda < 0)).float())[:, None] * cc_f
        # calls, scored, with an eat, right
        SGST += torch.stack([sg_v.sum(), sg_bl.sum(), (sg_bl & world.ole).sum(), (sg_bl & sg_ok).sum()]).float()
        SGC.index_add_(0, sg_pf * SIGK + sg_c.clamp(min=0), sg_mi.float())
        # the same counts for the greedy call
        SGCG.index_add_(0, sg_pf * SIGK + cc_g.clamp(min=0), (sg_mi & (cc_g >= 0)).float())
        # the calls of finished trials teach the values of the words for each colour
        fed6 = sg_mi & (world.mda >= 0) & (cc_c == sg_pf)
        # the food for a right call was given one step after it (below): here it is only counted
        world.mfnc[:, 1] += _lg(fed6)
        fed6 = torch.zeros_like(fed6)
        r = v6_feed(world, fed6, r)
        mand_finish(world, sg_mi, sg_rcall, sg_pf)
        cc_c = torch.where(world.sgfin, -1, cc_c)
        cc_g = torch.where(world.sgfin, -1, cc_g)
        sg_cl = (sg_ph == 0) & (world.otc == OP_PRES - 1)
        sg_h = sg_feat(s2, SIGF)
        sg_qc = torch.einsum("aj,ajk->ak", sg_h, Wc)
        sg_qa = sg_qc + sg_tn
        sg_c2 = torch.where(sg_u < SIGE, sg_rc, sg_qa.argmax(-1))
        cc_c, cc_q = torch.where(sg_cl, sg_c2, cc_c), torch.where(sg_cl, sg_qc.gather(1, sg_c2[:, None])[:, 0], cc_q)
        cc_g = torch.where(sg_cl, sg_qa.argmax(-1), cc_g)
        cc_f = torch.where(sg_cl[:, None], sg_h, cc_f)
        # from MAND_T0 on a body calls with a word of its own voice, and the caregiver's ear decides what it was
        if t >= MAND_T0:
            cc_c = mand_call(world, R2, sg_cl & (a2 == 6) & (world.F < 1) & (world.oact == 2), sg_h[:, :3], cc_c)
        # only a body that chose to speak has called; a question may have been asked instead
        cc_c = v6_utter(world, a2, sg_cl, cc_c, t, ext=v1c_ext(world, a2))
        assert not bool((sg_cl & (world.oact == 5) & ((cc_c >= 0) | (world.mda >= 0))).any()), (
            "an A3b trial made a colour call or a mand"
        )
        # the caregiver's turn: the caregiver hears what was said, judges, answers, and the food the caregiver set on
        # the last step arrives now
        world.c6gv[:, 0] += _lg(fed6)
        tpe6_ = world.energy.clone()
        if VREC.REC:
            VREC.pre_v1c(world, r)
        r, gp6 = v1c_step(world, senses.img, t, a2, r)
        fed6 = fed6 | gp6
        if VREC.REC:
            VREC.post_v1c(world, r, gp6)
        # a bite of food for every understood word in a free stretch
        r = l3s_step(world, r)
        # and when the caregiver sits near, the caregiver answers such a word with the name of what is in view
        cgx_answer(world, senses.img)
        # the caregiver's food has a kind and a size as well, except around a look
        tpu6_ = tpu_.clone()
        tpf6_ = gp6 & (world.lk < 0) & (lk0 < 0)
        world.tpx += _lg((gp6 & ~tpf6_))
        r = tp_eat(
            world,
            tpf6_,
            (tpu6_[:, 2] < world.tpp).long(),
            TP_S[0] + (TP_S[1] - TP_S[0]) * tpu6_[:, 3],
            V6["food"],
            tpe6_,
            r,
            1,
        )
        # a call the caregiver understood as the right colour is fed on the next step, so the reward falls on the act of
        # speaking
        mf6_ = sg_cl & world.rok & ~world.oblind & (world.mda >= 0) & (cc_c >= 0) & (cc_c == world.occ[arA, world.ofs])
        assert not bool((world.c6gp & mf6_).any()), "mfn: a pending food set twice"
        world.c6gp = world.c6gp | mf6_
        world.c6gv[:, 0] += _lg(mf6_)
        world.mfnc[:, 0] += _lg(mf6_)
        # which slice of the memory the called word came from, by the state of the body (record)
        sl6_ = world.sysl
        st6_ = v1c_state(world)
        st6_ = torch.where(st6_[:, 0], 0, torch.where(st6_[:, 1], 1, 2))
        world.mfnsl[arA, st6_, sl6_.clamp(min=0)] += _lg((mf6_ & (sl6_ >= 0)))
        world.mfsy[arA, sl6_.clamp(min=0)] += _lg((sg_cl & (world.oact == 2) & ~world.oblind & (sl6_ >= 0)))
        # a question the caregiver heard on this frame
        v2b_ask(world)
        assert not bool(((lk0 >= 0) & (world.lk == 0)).any()), "a look right after a look"
        inl6_ = (lk0 >= 0) | (world.lk >= 0)
        kd6_ = torch.where(world.lk >= 0, world.lkk, lkk0)
        tdl6 = ~inl6_ | V6_LKLIVE_T[kd6_]
        world.c6td += torch.stack(
            [
                inl6_ & tdl6 & ((kd6_ == 5) | (kd6_ == LK_A11Q)),
                inl6_ & tdl6 & (kd6_ == 6),
                inl6_ & tdl6 & ~V6_LKLIVE_T[kd6_],
                inl6_ & ~tdl6,
            ]
        ).sum(1)
        world.c6v[5] += (inl6_ & tdl6 & ~V6_LKLIVE_T[kd6_]).sum()
        # the schedule's own checks: all must stay 0
        name90_seg(world, t)
        # the same for the silence at the end
        v1d_seg(world, t, a, steps)
        HN[0] += (s2["h"][:, 0] ** 2).sum(-1)
        HN[1] += 1
        # the learning reads the values without the reflexes: a reflex is wiring, and nothing is unlearned in Q
        # because of it
        q_now = s["q0"][:, 0].gather(-1, ab[:, None])[:, 0]
        q_next = torch.where(died, 0.0, s2["q0"][:, 0].gather(-1, a2b[:, None])[:, 0])
        dlt = r + gam * q_next - q_now
        if VREC.ON:
            VREC.td(t, r, a2, a2b, qs2, dlt, gam)
        # the head for the caregiver's questions learns the same reward
        qh_learn(world, s["qhx"], ab, r, s2["qhm"] & ~died, lk0, lkk0)
        # no learning from a frame where only the caregiver acts
        dlt = dlt * tdl6.float()
        br.learn(dlt[:, None], beta)
        # the pull toward the action just taught
        rcp_pull(br, s2, world)
        # the running errors move by this step's error; energy is booked
        v6_emote(world, dlt, tdl6)
        v6_tick(world, t, steps, R2, a, r, dlt, lp6, fed6, e_before, af, died, tdl6)
        br.td.masked_fill_(died[:, None, None], 0)  # a new body starts without the last scenes of the old one
        br.aM.masked_fill_(died[:, None, None], 0)
        br.me.masked_fill_(died[:, None, None, None], 0)
        (
            br.trk_b.masked_fill_(died[:, None, None], 0),
            br.trk_v.masked_fill_(died, 0),
            br.trk_p.masked_fill_(died[:, None, None, None], 0),
            br.trk_s.masked_fill_(died, 0),
        )
        if buf is None:
            nh = 0  # the memory of the day is made on the first step; h is kept in parts, some as half precision
            buf = dict(
                h=torch.zeros(A, MEM, nh, device=dev),
                h2=torch.zeros(A, MEM, nh, device=dev),
                a=torch.zeros(A, MEM, dtype=torch.long, device=dev),
                r=torch.zeros(A, MEM, device=dev),
                d=torch.zeros(A, MEM, device=dev),
                p=torch.zeros(A, MEM, device=dev),
            )
            # the long memory: only steps with a real bite
            buf.update(
                sh=torch.zeros(A, C2SM_M, nh, dtype=torch.float16, device=dev),
                sh2=torch.zeros(A, C2SM_M, nh, dtype=torch.float16, device=dev),
                sr=torch.zeros(A, C2SM_M, device=dev),
                sd=torch.zeros(A, C2SM_M, device=dev),
                slg=torch.zeros(A, C2SM_M, device=dev),
                sp=torch.zeros(A, dtype=torch.long, device=dev),
            )
            smg_ = torch.Generator(device=dev)
            smg_.manual_seed(int(seed) + 9351)
            # the actions shut on the next frame
            buf.update(av2=torch.zeros(A, MEM, learner.N_A, dtype=torch.bool, device=dev))
            buf.update(sav=torch.zeros(A, C2SM_M, learner.N_A, dtype=torch.bool, device=dev))
            # was the choice window open, before and after
            buf.update(lg=torch.zeros(A, MEM, device=dev), lg2=torch.zeros(A, MEM, device=dev))
            assert bool((state.ORG[:, LORG] > 0.5).all()), "rpk: the kc organ must be on in every body"
            del buf["h2"]
            for key, rs_m_, rs_d_ in (
                ("h", MEM + 1, torch.float32),
                ("sh", C2SM_M, torch.float16),
                ("sh2", C2SM_M, torch.float16),
            ):
                buf.update(zip((key + rs_x_ for rs_x_ in RPKS), rpk_new(A, rs_m_, s["h"].shape[-1], rs_d_)))
            buf["kp"] = torch.zeros(A, MEM, dtype=torch.bool, device=dev)
            for rs_x_, val in zip(RPKS, rpk_put(s)):
                buf["h" + rs_x_][:, t % (MEM + 1)] = val
        j = t % MEM
        for rs_x_, val in zip(RPKS, rpk_put(s2)):
            buf["h" + rs_x_][:, (t + 1) % (MEM + 1)] = val
        buf["a"][:, j] = ab
        buf["r"][:, j], buf["d"][:, j] = r, died.float()
        buf["av2"][:, j] = avs2_
        buf["lg"][:, j], buf["lg2"][:, j] = s["lg"], s2["lg"]
        # a step without learning is stored as an empty slot: its replay does nothing
        lkt_ = ~tdl6
        buf["kp"][:, j] = ~lkt_
        world.nrp += torch.stack([lkt_.sum(), (lkt_ & buf["kp"][:, j]).sum()])
        # a real bite also goes to the long memory
        sb_, sj_ = smb_ & tdl6, buf["sp"] % C2SM_M
        for key, val in tuple(
            zip([rs_k_ + rs_x_ for rs_k_ in ("sh", "sh2") for rs_x_ in RPKS], rpk_put(s) + rpk_put(s2))
        ) + (("sr", r), ("sd", died.float()), ("slg", s2["lg"])):
            buf[key][arA, sj_] = torch.where(
                sb_[:, None] if val.dim() > 1 else sb_, val.to(buf[key].dtype), buf[key][arA, sj_]
            )
        buf["sp"] = buf["sp"] + sb_.long()
        buf["sav"][arA, sj_] = torch.where(sb_[:, None], avs2_, buf["sav"][arA, sj_])
        if t % DAY == 0 and (t >= MEM):  # night
            if VREC.STAMP:
                VREC.wstamp(t, 1, br, world)
            ar = _ar(A)
            assert torch.equal(rpk_get(buf, "h", ar, torch.full_like(ar, t % (MEM + 1))), s["h"][:, 0]), (
                "rpk: the ring does not give back this step's h"
            )
            for _ in range(REPLAY):
                k = torch.randint(0, MEM, (A,), generator=gen, device=dev)
                if VREC.REC:
                    VREC.night(t, k)
                h, h2, ak = rpk_pair(buf, ar, k, t, MEM) + (buf["a"][ar, k],)
                qa_, q2_, hh_ = (
                    torch.einsum("aj,ajk->ak", h, br.W),
                    torch.einsum("aj,ajk->ak", h2, br.W),
                    (h**2).sum(-1),
                )
                # the values as they were then: the look-ahead belongs to them
                qa_, q2_ = qa_ + c2la_add(h, br.W, buf["lg"][ar, k]), q2_ + c2la_add(h2, br.W, buf["lg2"][ar, k])
                # the best next value among what could be done there
                q2_ = q2_.masked_fill(buf["av2"][ar, k], -1e30)
                qa = qa_.gather(1, ak[:, None])[:, 0]
                q2 = q2_.amax(1) * (1 - buf["d"][ar, k])
                dl = (buf["r"][ar, k] + gam * q2 - qa).clamp(-1, 1)
                nl = LRNORM_ / hh_.clamp(min=1e-3)  # the same normal step as in Brain.learn
                cf_ = (beta * dl * nl * (state.ORG[:, 3] if state.ORG is not None else 1.0))[:, None]
                br.W[ar, :, ak] += cf_ * h
        if t % DAY == 0:  # then the long memory is gone through once more
            c2sm_night(br, buf, smg_, gam, beta)
        if VREC.STAMP and t % DAY == 0 and (t >= MEM):
            VREC.wstamp(t, 2, br, world)
        fit += af.float() - ap.float() - died.float()
        if VREC.ON:
            VREC.tail(t, br, world)
        if CKPT and t in CKPT:  # a checkpoint: all that a test on this brain needs
            ckpt_save(
                br,
                senses,
                world,
                R2,
                alive1,
                a,
                Wc,
                seed,
                t,
                lx=dict(gen=gen, sg1=sg1, sg2=sg2, cc_c=cc_c, cc_q=cc_q, cc_f=cc_f, cc_g=cc_g, **dict(ab=ab)),
            )
        s, a = s2, a2
        ab = a2b
        if t % win == 0:
            assert int(world.lho) == 0, "lho_leak > 0: a held-out cell was a target in the run"
            assert int(world.sgdb) == 0, "sig_dbad > 0: a seeing body heard a word"
            assert int(world.sple) == 0, "sp_leak > 0: a held-out clip was heard in the run"
            assert int(world.nqd) == 0 and int(world.nlkho) == 0 and int(world.noov) == 0 and int(world.nyc) == 0, (
                f"nqd {int(world.nqd)} nlkho {int(world.nlkho)} noov {int(world.noov)} nyc {int(world.nyc)} must be 0"
            )
            assert int(world.nseg.sum()) == 0, (
                f"nseg {world.nseg.tolist()} must be 0 (the schedule of the segments A, B, C)"
            )
            assert int(world.aseg.sum()) == 0, f"aseg {world.aseg.tolist()} must be 0"
            assert int(world.c6v.sum()) == 0, f"c6v {world.c6v.tolist()} must be 0"
            assert int(world.a11bad.sum() + world.a12bad.sum() + world.silv.sum() + world.nknob.sum()) == 0, (
                f"a11bad {world.a11bad.tolist()} a12bad {world.a12bad.tolist()} silv {world.silv.tolist()} "
                f"nknob {world.nknob.tolist()} must be 0"
            )
            row = dict(
                step=t,
                fruit_per_1k=round(float(fruit[R2].mean()) * 1000 / win, 2),
                poison_per_1k=round(float(poison[R2].mean()) * 1000 / win, 2),
                eat_tries_per_1k=round(float(eats[R2].mean()) * 1000 / win, 1),
                deaths_per_ind=round(float(dwin) / int(R2.sum()), 3),
                thirst_deaths_per_ind=round(float(world.tdeaths[R2].sum()) / int(R2.sum()), 3),
                energy=round(float(world.energy[R2].mean()), 3),
                hyd=round(float(world.hyd[R2].mean()), 3),
                drinks_per_1k=round(float(drinks[R2].sum() / (win * int(R2.sum()))) * 1000, 2),
                acts=[round(x, 2) for x in (acts / acts.sum()).tolist()],
                fruit_dark_per_1k=round(float(fd[R2].sum() / nd[R2].sum().clamp(min=1)) * 1000, 2),
                fruit_lit_per_1k=round(
                    float((fruit - fd)[R2].sum() / (win * int(R2.sum()) - nd[R2].sum()).clamp(min=1)) * 1000, 2
                ),
                eat_when_hungry=round(float(ehc[1] / ehc[0].clamp(min=1)), 3),
                eat_when_full=round(float(ehc[3] / ehc[2].clamp(min=1)), 3),
                reach_hungry_full=[int(ehc[0]), int(ehc[2])],
                **op_row(world, R2, OLZ),
                **sig_row73(SGST, SGC, SGBAD, SIGK),
                **{
                    "sig_wnf": int((~torch.isfinite(Wc)).flatten(1).any(1).sum()),
                    "sig_fn": round(float((cc_f * cc_f).sum(-1).mean()), 1),
                },
                **sig_g73(SGCG, SGPB, SIGK),
                **{
                    "lho_leak": int(world.lho),
                    "sig_dbad": int(world.sgdb),
                    "oc_n": [int(v) for v in world.ocn.tolist()],
                },
                **scat_row(world, R2),
                sec=round(time.time() - t0),
            )
            row.update(babble_row(world, R2))
            row.update(mand_row(world, R2))
            row["v6"] = dict(
                F=round(float(world.F[R2].mean()), 4),
                em=[round(float(world.emm[R2].mean()), 4), round(float(v6_lp(world)[R2].mean()), 4)],
                cnt=[int(x) for x in world.v6n[R2].sum(0).tolist()],
            )
            # the choice of words: how often not the reflex's word, how often a try, how often fed
            row["wtab"] = wt_row(world, R2)
            # the mean of the five weights
            row["whead"] = [round(v_, 4) for v_ in world.wh[R2].mean(0).tolist()]
            row["whpr"] = wh_late(world)
            log.append(row)
            print(json.dumps(row), flush=True)
            world.tdeaths.zero_()
            dwin.zero_()
            fruit.zero_()
            poison.zero_()
            eats.zero_()
            acts.zero_()
            fd.zero_()
            nd.zero_()
            drinks.zero_()
            ehc.zero_()
        # the run may be asked to stop early; the records below are written all the same
        if L12R_STOP is not None and t == L12R_STOP:
            break
    # the end of the run: records only from here
    OPR["scat_audit_end"] = scat_audit(world, R2)
    OPR["scat_bank"] = dict(sha256=SC_SHA, gam_ref=SC_GREF, gamma=SC_GAM, scg=SCG, meta=SC_META)
    print(
        "scataud_end",
        json.dumps({k_: v_ for k_, v_ in OPR["scat_audit_end"].items() if k_ not in ("tr", "tr2", "ho")}),
        flush=True,
    )
    OPR["babble_bank"] = dict(sha256=BB_SHA, mode=BABBLE, meta=BB_META)
    # the names of these entries are kept from older files, so the same readers can read them
    nk90_ = "name90"
    OPR[nk90_] = name89_out(world, R2, steps, NPR)
    print(
        "v1end",
        json.dumps(
            dict(
                {k_: OPR[nk90_]["v1"][k_] for k_ in ("acnt", "alkc", "astub", "aseg", "dcnt")},
                dnm_ok=OPR[nk90_]["v1"]["desc"]["dnm_ok"],
            )
        ),
        flush=True,
    )
    print("v1cend", json.dumps({k_: OPR[nk90_]["v1c"][k_] for k_ in ("cnt_arm", "gv_sum", "td", "viol")}), flush=True)
    d1_ = OPR[nk90_]["v1d"]
    print(
        "v1dend",
        json.dumps(
            dict(
                a11_bad=d1_["a11"]["bad"],
                a12_bad=d1_["a12"]["bad"],
                sil_viol=d1_["sil"]["viol"],
                knob=d1_["knob"],
                a11_ended=[[r_[0] for r_ in a_] for a_ in d1_["a11"]["n_arm"]],
                a12_n=[a_[:2] for a_ in d1_["a12"]["n_arm"]],
                a12_deck_used=d1_["a12"]["deck_used"],
            )
        ),
        flush=True,
    )
    print(
        nk90_ + "end",
        json.dumps(
            {
                k_: OPR[nk90_][k_]
                for k_ in (
                    "nnm_ok",
                    "nqd",
                    "nlkho",
                    "noov",
                    "natt",
                    "max_trials",
                    "nsb_max",
                    "nsbb_max",
                    "ntk",
                    "tab_sha",
                    "nbrew",
                    "nblk",
                    "nhsb",
                    "nlp4",
                    "nrp",
                    "nlnm_ok",
                    "max_looks",
                    "nH_N_zero",
                    "nxhd",
                )
                + ("nseg",)
            }
        ),
        flush=True,
    )
    if world.nrtr is not None:
        import io

        rb_ = io.BytesIO()
        torch.save(
            dict(
                bodies=world.nrsb.cpu(),
                cols=["step", "target", "p_hat", "slot", "correct"],
                trials=world.nrtr.cpu(),
                views=world.nrim,
                steps=steps,
                seed=seed,
                **dict(looks=world.nrlk, nH=world.nrH),
                **dict(say=world.nrsay),
            ),
            rb_,
        )
        (ROOT / f"results/{tag}_{policy}_s{lineage}_nmrec.pt").write_bytes(rb_.getvalue())
    OPR["mand_end"] = mand_judge(world, R2)
    print("mand_end", json.dumps(OPR["mand_end"]["summ"]), flush=True)
    OPR["body6"] = v6_out(world, R2, steps)
    if rec:
        torch.save(dict(rec=torch.stack(rec), R=R[:64].cpu(), n_m=learner.N_M), ROOT / f"results/{tag}_dark.pt")
    mem = {}
    OPR["tp"] = tp_out(world)
    OPR["wtab"] = wt_out(world)
    OPR["whead"] = wh_out(world)
    OPR["whpr"] = dict(
        knobs=dict(whpr=WHPR, whsk=WHSK),
        paid_cols=["praises", "their sum", "softened pays", "sum of the change"],
        **wh_late(world),
    )
    out = ROOT / f"results/{tag}_{policy}_s{lineage}.json"
    extra = dict(
        org=state.ORG.tolist(),
        fit=fit.tolist(),
        sees=R2.tolist(),
        tdead=world.tdeaths_all.tolist(),
        tfirst=tfirst.tolist(),
        life=life_len.tolist(),
        hn=(HN[0] / HN[1].clamp(min=1)).tolist(),
        fruit_win=fruit.tolist(),
        poison_win=poison.tolist(),
    )  # since the last log line
    out.write_text(json.dumps(dict(log=log, probe=mem, opt=OPT, **extra, **{"op": OPR}), indent=1), encoding="utf-8")
    return log


_COMPILED = []


def compile_paths():
    """What torch compiles for a card, once per process: the eye, the brain and one step of the world. A run on the
    processor runs without."""
    assert not _COMPILED, "compile_paths: called twice"
    _COMPILED.append(int(OPT.get("compile", 0)))
    if int(OPT.get("compile", 0)):  # the eye and the brain: many small calls become few
        World.render = torch.compile(World.render)
        for name in ("feed", "tag", "learn"):
            setattr(learner.Brain, name, torch.compile(getattr(learner.Brain, name)))
    if int(OPT.get("compile", 0)) >= 2:
        World.step = torch.compile(World.step)


if __name__ == "__main__":
    compile_paths()
    (ROOT / "results").mkdir(exist_ok=True)
    run(
        int(OPT.get("steps", 60000)),
        int(OPT.get("lineage", 2001)),
        int(OPT.get("seed", 61000)),
        OPT.get("policy", "brain"),
        OPT.get("tag", "w1_explore"),
        bool(int(OPT.get("live", 0))),
    )
