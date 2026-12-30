"""The end-of-run records, the checkpoint and the save a run can go on from. It only reads."""

import functools
import json
import math
import sys
import numpy as np
import torch
from pathlib import Path
from . import learner
from .cortex import make_cortex
from .knobs import (
    A11HF, A11MIX, A12FB, A12_LEN, A3C, A3D, A3O, A3P, A3Q, A3S, A3U, ACW, ACWO, ACW_ACT, ACW_COLS, ACW_SH, ANS20,
    BABBLE, BB_SHA, BB_WP, BSM, C2AV, C2HG, C2HP, C2HR, C2LA, C2LT, C2LTG, C2OW, C2OW_NX, C2SM, C2SM_K, C2SM_M,
    C4MF, C4M_T, C6, C6_CLS, C6_COLS, C6_QD_KEYS, C6_VAL, C6_VCOLS, CGA3, CGASK, CGCAP, CGCAPN, CGRAS, CGST, CGSW,
    CGX, CGXR, CKPTDIR, CKPT_DERIVED, DRAIN, E0, EVS_EDGE, EXHC, E_MAX, FAM_C0, FAM_HALF, FAM_K, FAM_R, FDR, FOOD,
    FRX, FRXH, FSG, FSP, FSPA, GAMMA_W, HZ, HZG, HZT, L3S, L3SX, LIFE_GLOBALS, MAND, MAND_ALPHA, MAND_EPS,
    MAND_PRIOR, MAND_T0, MD90_CFG, MD_CGZ, MD_REC5, MFN, NAME, NM89_CFG, NM_A18, NM_ACW, NM_AMP87, NM_B12,
    NM_BNAMES, NM_FLIP, NM_G, NM_GREY, NM_HUEW, NM_IN, NM_ISB, NM_ISH, NM_ISU, NM_LS, NM_META, NM_NLOOK88, NM_NP,
    NM_NTR, NM_NX, NM_PAIRS, NM_PERM, NM_PM, NM_PT, NM_Q, NM_QP, NM_REC, NM_SHA, NM_SHUF, NM_SIL, NM_T0, NQ_RCN,
    NVH, NV_EPS, NV_LR, OC_BRI, OPT, OP_D, OP_KN, OP_PRES, ORG_COST, PAY11, PAY11_COLS, PLROW, PLW, PLWH, Q9H, QHD,
    QH_EPS, QH_LR, QWG, RCN, REG_PT, RSDIR, RSK, RSKF, S2CB, S4DG, S4EL, S4FIRST, S4HAB, S4HAB_ETA, S4HAB_HALF, S4J,
    S4K, S4ML, S4MM, S4MMF, S4NF, S4REC, SAY2O, SCAUD, SC_HO, SC_LAB, SC_NINIT, SC_NU, SC_SHA, SC_SUP, SC_TR,
    SC_TR2, SGX, SIGK, SP5, STB, STBO, STBX, STEPS_, STQ, T2A, T2B, T2B_B, T2B_N, T2B_TH, T2DECK, T2FAM, T2G0, T2GT,
    T2G_K, T2G_L, T2G_SEED, T2LP0, T2NF, T2NOV, T_SIL, T_SILH, UCGX, V1CFG, V1DCFG, V1D_SCOLS, V1_EDGE, V6, V6LOG,
    V6_COLS, V6_FCOLS, V6_LKLIVE, V6_NF, WH_E, WH_LR, WTAB_B, WTAB_E, WTAB_F, WTAB_K, WTAB_M, WTAB_X, _sp5_env, dev
)  # fmt: skip
from .cache import _ph_is
from .body import v6_lp
from .recorder import source_sha
from .brain import feed_all
from .words import scat_assign, scat_pur
from .caregiver import name_ear_acc


@torch.no_grad()
def scat_audit(world, R2, keep=False):
    """How well the ear's four units sort the words of the bank: with the learned units and with the first four clips
    alone, and sign tests on the difference."""
    import statistics

    n = world.n
    ok = R2 & (world.sch >= SC_NINIT)
    w1, w0, p1 = world.scw.clone(), world.scw0.clone(), world.scp.clone()
    p0 = torch.full_like(p1, 1.0 / SC_NU)
    if keep:
        SCAUD.clear()
        SCAUD["scw"] = w1
    lst = lambda v: [round(float(x), 4) for x in v[ok].tolist()]  # noqa: E731
    med = lambda v: round(statistics.median(lst(v)), 4) if bool(ok.any()) else None  # noqa: E731
    res = dict(sha256=SC_SHA, n_r2=int(R2.sum()), n_init=int(ok.sum()), sup=SC_SUP, no_init_r2=int((R2 & ~ok).sum()))
    g = {}
    for name, ids in (("tr", SC_TR), ("tr2", SC_TR2), ("ho", SC_HO)):
        pu1, sp1, cn1 = scat_pur(scat_assign(w1, p1, ids, n), SC_LAB[name])
        pu0, sp0, _ = scat_pur(scat_assign(w0, p0, ids, n), SC_LAB[name])
        g[name] = (pu1, sp1.float(), pu0, sp0.float())
        res[name] = dict(
            n_clips=len(ids),
            pur=lst(pu1),
            sep=lst(sp1.float()),
            pur0=lst(pu0),
            sep0=lst(sp0.float()),
            pur_med=med(pu1),
            sep_share=round(float(sp1.float()[ok].mean()), 4) if bool(ok.any()) else None,
            pur0_med=med(pu0),
            sep0_share=round(float(sp0.float()[ok].mean()), 4) if bool(ok.any()) else None,
        )
        if name == "tr":
            # which word body units 0 mostly holds
            res["unit0_word_hist"] = [int(((cn1.argmax(2)[:, 0] == w_) & ok).sum()) for w_ in range(3)]
            res["pur_tr_below_090"] = round(float((pu1[ok] < 0.90).float().mean()), 4) if bool(ok.any()) else None
    if bool(ok.any()):
        dp, ds = (g["ho"][0] - g["ho"][2])[ok], (g["ho"][1] - g["ho"][3])[ok]
        sg_ = lambda d_: dict(
            pos=int((d_ > 0).sum()),
            neg=int((d_ < 0).sum()),
            tie=int((d_ == 0).sum()),
            p=binom_sf(int((d_ > 0).sum()), int((d_ > 0).sum() + (d_ < 0).sum()), 0.5),
        )  # noqa: E731
        res.update(
            LS=round(float(ds.mean()), 4), LP=round(statistics.median(dp.tolist()), 4), LS_sign=sg_(ds), LP_sign=sg_(dp)
        )
    sh = world.scn.max(1).values / world.scn.sum(1).clamp(min=1)
    res["top_share_med"] = round(float(sh[ok].median()), 4) if bool(ok.any()) else None
    # how evenly the units win: smallest, quarter, median, three quarters, largest over the bodies
    res["top_share_q"] = (
        [round(float(x_), 4) for x_ in torch.quantile(sh[ok], torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=dev))]
        if bool(ok.any())
        else None
    )
    res["finite"] = bool(
        torch.isfinite(world.scw).all() & torch.isfinite(world.scp).all() & torch.isfinite(world.scn).all()
    )
    return res


def scat_row(world, R2):
    """One log line's fields about the ear."""
    ok = R2 & (world.sch >= SC_NINIT)
    out = dict(
        sp_leak=int(world.sple),
        sc_init=int(ok.sum()),
        sc_fin=bool(torch.isfinite(world.scw).all() & torch.isfinite(world.scp).all()),
    )
    if bool(ok.any()):
        a = scat_assign(world.scw, world.scp, SC_TR, world.n)
        pu, _, _ = scat_pur(a, SC_LAB["tr"])
        ch = (a != world.scref) & (world.scref >= 0) & ok[:, None]
        out.update(
            sc_pur_tr=round(float(pu[ok].median()), 4),
            sc_swaps=int(ch.sum()),
            sc_swap_bodies=int(ch.any(1).sum()),
            sc_top_share=round(float((world.scn.max(1).values / world.scn.sum(1).clamp(min=1))[ok].median()), 4),
        )
        world.scref = torch.where(ok[:, None], a, world.scref)
    return out


def babble_row(world, R2):
    """One log line's fields."""
    return dict(
        bb_mode=BABBLE,
        bb_babbles=int(world.bbn[R2].sum()),
        bb_heard_med=float((world.bbc[R2] > 0).sum(1).float().median()) if bool(R2.any()) else None,
        bb_fin=bool(torch.isfinite(world.bbm).all()),
    )


@torch.no_grad()
def mand_judge(world, R2):
    """How well the calls work, per body: success early and late, the share of (colour, repeat) for which the best
    plan is heard as the right word, what imitation gave, and how often the body attended to the right colour."""
    import statistics

    ar, cs = torch.arange(world.n, device=dev), torch.arange(3, device=dev)
    rec_b = MD_REC5[:, world.nvoice].permute(1, 0, 2)
    q = world.mdq
    qm = q.max(-1, keepdim=True).values
    ast = (((q >= qm).long().cumsum(-1) == 1) & (q >= qm)).long().argmax(-1)  # [n, 3]
    mdn = world.mdn.float()
    lst = lambda v: [round(float(x), 4) for x in v[R2].tolist()]  # noqa: E731
    res = dict(
        n_r2=int(R2.sum()),
        mode=MAND,
        bank_sha256=BB_SHA,
        t0=MAND_T0,
        alpha=MAND_ALPHA,
        eps=MAND_EPS,
        prior=MAND_PRIOR,
        theta_j=None,
        started=bool(world.mdon),
        word_plans=BB_WP.tolist(),
        rec_cnt=[[int((MD_REC5[a_] == w_).sum()) for w_ in (0, 1, 2, -1)] for a_ in range(NM_NP)],
        mdn=[int(v) for v in world.mdn[R2].tolist()],
        s50=lst(world.md50 / mdn.clamp(min=1, max=50)),
        s_last100=lst(world.mdh.sum(1) / mdn.clamp(min=1, max=100)),
        greedy=lst((rec_b[ar[:, None], ast] == cs[None, :, None]).float().mean(-1).mean(-1)),
        prior_n=[int(v) for v in (world.mdhat >= 0).sum(1)[R2].tolist()],
        prior_exact=lst((world.mdhat == BB_WP[None]).float().mean(1)),
        prior_recog=lst(
            (
                (rec_b[ar[:, None], world.mdhat.clamp(min=0)] == cs[None, :, None]).float().mean(-1)
                * (world.mdhat >= 0).float()
            ).mean(1)
        ),
        att_acc=lst(world.mdac / mdn.clamp(min=1)),
        understood=lst(world.mdu / mdn.clamp(min=1)),
        hcn=[[int(x) for x in r_] for r_ in world.hcn[R2].tolist()],
    )
    # judged by the caregiver's ear on the body's own clips
    res.update(
        space="z", ear="cg_rec", reps=[6, 53], voice=[int(v) for v in world.nvoice[R2].tolist()], nm_bank_sha256=NM_SHA
    )
    act = [i for i, v in enumerate(res["mdn"]) if v > 0]
    med = lambda k_: round(statistics.median([res[k_][i] for i in act]), 4) if act else None  # noqa: E731
    res["summ"] = dict(
        n_r2=res["n_r2"],
        mdn_med=statistics.median(res["mdn"]) if res["mdn"] else None,
        no_mand=sum(1 for v in res["mdn"] if v == 0),
        s50_med=med("s50"),
        s_last100_med=med("s_last100"),
        greedy_med=med("greedy"),
        prior_exact_med=med("prior_exact"),
        prior_recog_med=med("prior_recog"),
        att_acc_med=med("att_acc"),
        understood_med=med("understood"),
    )
    return res


def mand_row(world, R2):
    """One log line's fields."""
    return dict(
        md_mode=MAND,
        md_trials=int(world.mdn[R2].sum()),
        md_fin=bool(
            torch.isfinite(world.mdq).all() and torch.isfinite(world.mdh).all() and torch.isfinite(world.hcm).all()
        ),
    )


def nm_sha16(v):
    """The first 16 letters of the sha256 of some tensors."""
    import hashlib

    return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def name87_stats(world, h, h2, wn0, e0, beta, R2):
    """The size of the brain's last layer on the frames with a name, and the largest step of learning there (below 2
    the values cannot swing). Record only."""
    hs, hs2, one = (h**2).sum(-1), (h2**2).sum(-1), torch.ones(world.n, device=dev)
    wn = (world.nmtr & (_ph_is(world, 3))).double()[:, None]
    world.nhw += torch.stack([hs2, one], -1).double() * wn
    world.nbw += torch.stack([(h2[:, e0 : e0 + NM_NX] ** 2).sum(-1), one], -1).double() * wn
    world.nsb = torch.where(
        wn0,
        torch.maximum(world.nsb, beta * learner.LRNORM * (1 + learner.LAM * learner.GAMMA * hs / hs2.clamp(min=1e-3))),
        world.nsb,
    )
    # the share of the word inputs in it
    be, be2 = (h[:, e0 : e0 + NM_NX] ** 2).sum(-1), (h2[:, e0 : e0 + NM_NX] ** 2).sum(-1)
    world.nsbb = torch.where(
        wn0 & (be2 == 0),
        torch.maximum(
            world.nsbb, beta * learner.LRNORM * (1 + learner.LAM * learner.GAMMA * (hs2 + be) / hs2.clamp(min=1e-3))
        ),
        world.nsbb,
    )
    # the word inputs on a look frame must be 0
    world.nblk += ((world.lk >= 0) & (be2 > 0)).sum()
    tk = (h2[:, e0 - SIGK - SGX - 32 : e0 - SIGK - SGX] ** 2).sum(-1).double()
    for i_, m_ in enumerate((world.nmtr, ~world.nmtr & world.oblind, ~world.nmtr & ~world.oblind)):
        world.ntk[i_] += torch.stack([(tk * (m_ & R2)).sum(), (m_ & R2).sum().double()])


def name87_out(world, R2, steps, npr):
    """The name trials in the end file: the settings, the counters, the learning curve."""
    Q, n = NM_Q, world.n
    use = R2[:Q] & (world.colour[:Q] >= 0.5)
    lst = lambda v: [int(x) for x in v.tolist()]  # noqa: E731
    rnd = lambda v: [round(float(x), 4) for x in v.tolist()]  # noqa: E731
    arm = torch.arange(n, device=dev) // Q
    pend = world.nmtr & (world.otc < OP_PRES + 4 * world._onsw() + world.otd - 1) & (world.nclp >= 0)
    # counts the trials with a name; the covered-cup trials count apart
    pend = (
        world.nmtr
        & (world.otc < torch.where(world.a11k > 0, OP_PRES, OP_PRES + 4 * world._onsw() + world.otd) - 1)
        & (world.nclp >= 0)
        & ~world.ndsc
    )
    said = ((arm != 2) | (NAME >= 3)) & True
    T = name88_tabs(int(OPT.get("seed", 0)))
    cv = world.ncv.view(4, Q, -1, 3)[:, use].sum(1)
    mean2 = lambda v: [None if float(r_[1]) == 0 else round(float(r_[0] / r_[1]), 4) for r_ in v.tolist()]  # noqa: E731
    res = dict(
        cfg=dict(
            t0=NM_T0,
            g=NM_G,
            ls=NM_LS,
            pt=list(NM_PT),
            rec=NM_REC,
            shuf=NM_SHUF,
            sil=NM_SIL,
            quads=Q,
            ntr=NM_NTR,
            pm=NM_PM,
            nx=NM_NX,
            amp=NM_AMP87,
            grey=NM_GREY,
            steps=steps,
            arms=["L", "S", "N", "L2"],
            qplan=NM_QP,
        ),
        bank=dict(sha256=NM_SHA, seed=NM_META["seed"], gen_sha256=NM_META["gen_sha256"]),
        usable=lst(use.long()),
        r2=lst(R2[:Q].long()),
        colour=[round(float(x), 2) for x in world.colour[:Q].tolist()],
        nlc=lst(world.nlc),
        nnm=lst(world.nnm),
        npend=lst(pend.long()),
        nbx=lst(world.nbx),
        nsame=lst(world.nsame),
        ncor=lst(world.ncor),
        neat=lst(world.neat),
        nbk=lst(world.nbk),
        nnm_ok=bool(((world.nnm + pend.long())[said] == world.nlc[said]).all() and (world.nnm[~said] == 0).all()),
        nqd=int(world.nqd),
        nlkho=int(world.nlkho),
        noov=int(world.noov),
        natt=int(world.natt),
        nyc=int(world.nyc),
        voice=lst(world.nvoice[:Q]),
        voice_same_as_babble_voice=world.nvsame,
        necho=[[int(x) for x in r_] for r_ in world.necho.tolist()],
        ear_acc_t0=None if world.nacc0 is None else rnd(world.nacc0),
        ear_acc_end=rnd(name_ear_acc(world)),
        max_trials=int(world.nlc.max()),
        trial_steps=max(steps - NM_T0 + 1, 0),
        curve=dict(bin=100, cols=["trials", "correct", "ate"], usable_by_arm=cv.tolist(), body=world.ncv.tolist()),
        nhw=mean2(world.nhw),
        nbw=mean2(world.nbw),
        nhw_frames=lst(world.nhw[:, 1]),
        nsb=rnd(world.nsb),
        nsb_max=round(float(world.nsb.max()), 4),
        nsbb=rnd(world.nsbb),
        nsbb_max=round(float(world.nsbb.max()), 4),
        ntk=dict(
            cols=["name_trial", "blind_colour_trial", "seeing_colour_trial"],
            mean=mean2(world.ntk),
            frames=lst(world.ntk[:, 1]),
            write_frames=lst(world.ntw),
        ),
        tab_sha=dict(
            NM_TDECK=nm_sha16(world.NM_TDECK),
            NM_DIST=nm_sha16(world.NM_DIST),
            NM_BRI=nm_sha16(world.NM_BRI),
            NM_BORD=nm_sha16(world.NM_BORD),
            name_perm=nm_sha16(NM_PERM),
            pt_spec=nm_sha16(
                torch.cat(
                    [T["tgt"][..., None], T["fs"][..., None], T["ref"], T["bsw"][..., None], T["wsl"][..., None]], -1
                )
            ),
            pt_bri=nm_sha16(T["bri"]),
            pt_clip=nm_sha16(torch.stack([T["vho"], T["rho"], T["vtr"], T["rtr"]], -1)),
        ),
        probe=npr,
    )
    if world.nrtr is not None:
        res["rec"] = dict(
            bodies=lst(world.nrsb),
            cols=["step", "target", "p_hat", "slot", "correct"],
            trials=int((world.nrtr[..., 0] >= 0).sum()),
            views=sum(len(r_[1]) for r_ in world.nrim),
        )
    return res


# and the state of the schedule


def name88_tabs(sd):
    """The tables of the naming test, the same at every test: 54 trials per quad, every cup of the second set three
    times (once on each place) and every cup of the first set once, with the order, the two other cups, the
    brightness and the clips. All from one generator."""
    Q, M = NM_Q, NM_PM
    pg = torch.Generator().manual_seed(sd + 8821)
    a18, b12 = NM_A18.cpu(), NM_B12.cpu()
    base, brk = (
        torch.cat([b12[:, None].expand(-1, 3).reshape(-1), a18]),
        torch.cat([torch.arange(12)[:, None].expand(-1, 3).reshape(-1), torch.arange(18)]),
    )
    bset = torch.arange(M) < 36
    fs0 = torch.cat(
        [
            torch.rand(Q, 12, 3, generator=pg).argsort(-1).reshape(Q, 36),
            torch.rand(Q, 18, generator=pg).argsort(-1) % 3,
        ],
        1,
    )
    od = torch.rand(Q, M, generator=pg).argsort(-1)
    tgt, rk, isB, fs = base[od], brk[od], bset[od], fs0.gather(1, od)
    kda, kdb = (
        torch.rand(Q, M, 17, generator=pg).argsort(-1)[..., :2],
        torch.rand(Q, M, 11, generator=pg).argsort(-1)[..., :2],
    )
    kd = torch.where(isB[..., None], kdb, kda)
    kd = kd + (kd >= rk[..., None]).long()
    dist = torch.where(isB[..., None], b12[kd.clamp(max=11)], a18[kd])
    bri = 1 + OC_BRI * (2 * torch.rand(Q, M, 3, generator=pg) - 1)
    bsw = (torch.rand(Q, M, generator=pg) * 2).long().clamp(max=1)
    vtr = (torch.rand(Q, M, generator=pg) * 5).long().clamp(max=4)
    rtr = 6 + (torch.rand(Q, M, generator=pg) * 10).long().clamp(max=9)
    vho, rho = torch.randint(0, 8, (Q, M), generator=pg), 4 + torch.randint(0, 8, (Q, M), generator=pg)
    a3 = torch.arange(3)
    ref = torch.where(
        a3 == fs[..., None], tgt[..., None], dist.gather(2, (a3 - (a3 > fs[..., None]).long()).clamp(0, 1))
    )
    wsl = bsw + (bsw >= fs).long()
    isr = NM_ISB.cpu()
    assert (
        int(isB.sum(1).min()) == 36 == int(isB.sum(1).max())
        and bool((isr[tgt] == isB).all())
        and bool((isr[ref] == isB[..., None]).all())
    ), "probe table: sets"
    assert bool((dist[..., 0] != dist[..., 1]).all()) and bool((dist != tgt[..., None]).all()), (
        "probe table: distractors"
    )
    cn = (
        torch.zeros(Q, 30 * 3, dtype=torch.long)
        .scatter_add_(1, tgt * 3 + fs, torch.ones(Q, M, dtype=torch.long))
        .view(Q, 30, 3)
    )
    assert (
        bool((cn[:, b12] == 1).all()) and bool((cn[:, a18].sum(-1) == 1).all()) and bool((cn[:, a18].sum(1) == 6).all())
    ), "probe table: counts and slot balance"
    return {
        k_: v_.to(dev)
        for k_, v_ in dict(
            tgt=tgt, fs=fs, dist=dist, ref=ref, bri=bri, bsw=bsw, wsl=wsl, vtr=vtr, rtr=rtr, vho=vho, rho=rho, isB=isB
        ).items()
    }


def name89_tabs(sd):
    """The same tables plus the clip numbers for the test of saying names."""
    T = name88_tabs(sd)
    T["srp"] = torch.randint(0, 48, (NM_Q, NM_PM), generator=torch.Generator().manual_seed(sd + 8921)).to(dev)
    return T


def acw_out(world, steps):
    """The action words in the end file."""
    Q = NM_Q
    return dict(
        cfg=dict(acw=ACW, share=ACW_SH, act=list(ACW_ACT), words=NM_ACW.tolist(), rows=[3, 4, 5], steps=steps),
        cols=list(ACW_COLS),
        cnt=world.acwn.sum(0).tolist(),
        cnt_arm=world.acwn.view(4, Q, 3, -1).sum(1).tolist(),
        act_arm=world.acwa.view(4, Q, 3, 4, 7).sum(1).tolist(),
        pending=int((world.acwp >= 0).sum()),
    )


def v1d_out(world, steps):
    """The covered-cup trials and the free stretches in the end file."""
    Q = NM_Q
    lst = lambda v: [int(x) for x in v.tolist()]  # noqa: E731
    arms = lambda v: v.view(4, Q, *v.shape[1:]).sum(1).tolist()  # noqa: E731
    sil = world.v6n - world.sil0 if world.sil0 is not None else None
    return dict(
        cfg=dict(V1DCFG, steps=steps),
        a11=dict(
            n_arm=arms(world.a11n),
            n_rows=["T1 name", "T1 two", "T0 name", "T0 two"],
            n_cols=["ended", "ate", "correct"],
            q_arm=arms(world.a11q),
            q_cols=["looks", "heard words", "right", "fed", "told"],
            bad=lst(world.a11bad),
        ),
        a12=dict(
            n_arm=arms(world.a12n),
            n_cols=["stretches", "with food", "ate food", "bites"],
            act=world.a12a.tolist(),
            utt=world.a12u.tolist(),
            deck_used=int(world.a12c.max()),
            bad=lst(world.a12bad),
        ),
        sil=dict(
            t_sil=T_SIL,
            t_silh=T_SILH,
            viol=lst(world.silv),
            viol_cols=list(V1D_SCOLS),
            cols=list(V6_COLS),
            cnt=[] if sil is None else sil.tolist(),
            cnt_arm=[] if sil is None else arms(sil),
            q=list(world.sile),
            clip_total=int(world.cgn.sum()),
        ),
        knob=lst(world.nknob),
        knob_cols=["apo", "nopass", "npo", "bso", "nmon off"],
    )


def v1c_out(world, R2, steps):
    """The caregiver's questions in the end file."""
    Q = NM_Q
    lst = lambda v: [int(x) for x in v.tolist()]  # noqa: E731
    return dict(
        cfg=dict(C6, lklive=list(V6_LKLIVE), qd_keys=list(C6_QD_KEYS), seeds=[9111, 9112], steps=steps),
        cols=list(C6_COLS),
        cnt=world.c6n.tolist(),
        cnt_arm=world.c6n.view(4, Q, -1).sum(1).tolist(),
        gv=world.c6gv.tolist(),
        gv_sum=lst(world.c6gv.sum(0)),
        t9=world.c6t9.tolist(),
        td=lst(world.c6td),
        viol=lst(world.c6v),
        viol_cols=list(C6_VCOLS),
        tab_sha=dict(
            C6_3TG=nm_sha16(world.C6_3TG),
            C6_3DI=nm_sha16(world.C6_3DI),
            C6_3BR=nm_sha16(world.C6_3BR),
            C6_CLS=nm_sha16(C6_CLS),
            C6_VAL=nm_sha16(C6_VAL),
        ),
        end=dict(c6k3=lst(world.c6k3[:Q]), c6j=lst(world.c6j[:8])),
    )


def name88_out(world, R2, steps, npr):
    """The looks in the end file: the counters, the checks that must stay 0, and how often the memory of a name holds
    the right two hues."""
    res = name87_out(world, R2, steps, npr)
    Q, n = NM_Q, world.n
    ar = torch.arange(n, device=dev)
    arm, use = ar // Q, (R2[:Q] & (world.colour[:Q] >= 0.5))[ar % Q]
    lst = lambda v: [int(x) for x in v.tolist()]  # noqa: E731
    T = name88_tabs(int(OPT.get("seed", 0)))
    rows = world.nH[:, NM_PERM][..., :12]  # the hue units only
    okr = (
        (rows.sum(-1) > 0) & (rows[..., :6].argmax(-1) == NM_PAIRS[:, 0]) & (rows[..., 6:].argmax(-1) == NM_PAIRS[:, 1])
    )
    hb = torch.stack([okr[:, ~NM_ISB].sum(1), okr[:, NM_ISB].sum(1)], 1)
    said = (arm != 2) & True
    due = world.nlk - ((world.lk >= 0) & (world.lk < 3)).long()  # looks whose word has been said
    res["cfg"].update(arms=["H", "Hs", "N", "H2"], inp=NM_IN, nlook=NM_NLOOK88, split=nm_sha16(NM_ISB))
    res["tab_sha"].update(
        NM_LDECK=nm_sha16(world.NM_LDECK),
        NM_LBRI=nm_sha16(world.NM_LBRI),
        split=nm_sha16(NM_ISB),
        bnames=nm_sha16(NM_BNAMES),
        pt_isB=nm_sha16(T["isB"]),
    )
    res["ntk"]["write_cols"] = ["name_trial", "blind_colour_trial", "seeing_colour_trial", "look_frame"]
    res.update(
        split=dict(A=lst(NM_A18), B=lst(NM_B12), bnames=lst(NM_BNAMES)),
        nbrew=int(world.nbrew),
        nblk=int(world.nblk),
        nhsb=int(world.nhsb),
        nlp4=int(world.nlp4),
        nrp=lst(world.nrp),
        nhsame=lst(world.nhsame),
        nlk=lst(world.nlk),
        nlkB=lst(world.nlkB),
        nlnm=lst(world.nlnm),
        nlbx=lst(world.nlbx),
        nmis=lst(world.nmis),
        look_due=lst(due),
        nlnm_ok=bool((world.nlnm[said] == due[said]).all() and (world.nlnm[~said] == 0).all()),
        nlkn=world.nlkn.tolist(),
        nHc=world.nHc.tolist(),
        max_looks=int(world.nlk.max()),
        nH_N_zero=bool((world.nH[(arm == 2) | bool(NM_SIL)] == 0).all()),
        hrow=dict(
            cols=["A", "B"],
            by_arm=[
                [
                    round(float(hb[use & (arm == a_), k_].sum()) / max(int((use & (arm == a_)).sum()) * z_, 1), 4)
                    for k_, z_ in ((0, 18), (1, 12))
                ]
                for a_ in range(4)
            ],
            body=hb.tolist(),
        ),
    )
    # a look holds 0, 1 or 2 words: those due minus those of a look still going on
    rem6_ = (
        ((world.lk >= 1) & (world.lk <= 2) & (world.nlclp >= 0)).long()
        + ((world.lk >= 1) & (world.lk <= 3) & (world.nlclp1 >= 0)).long()
    ) * (world.lkk <= 3).long()
    res["nlnm_ok"] = bool((world.nlnm + rem6_ == world.ndue).all())
    if world.nrlk is not None:
        res["rec"].update(looks=sum(len(r_[1]) for r_ in world.nrlk), nH=len(world.nrH))
    return res


def name89_out(world, R2, steps, npr):
    """The same with the arm that nobody points for."""
    res = name88_out(world, R2, steps, npr)
    res["cfg"].update(arms=list(NM89_CFG["arms"]), say=dict(NM89_CFG["say"]))
    res["tab_sha"]["pt_srp"] = nm_sha16(name89_tabs(int(OPT.get("seed", 0)))["srp"])
    res["nxhd"] = int(world.nxhd)
    # and with the schedule and the calls
    res["cfg"].update(mandt0=MAND_T0, regpt=list(REG_PT))
    res["tab_sha"].update(md_rec5=nm_sha16(MD_REC5), md_cgz=nm_sha16(MD_CGZ))
    res.update(
        nseg=[int(x) for x in world.nseg.tolist()],
        nseg_cols=[
            "name trial or look before nmt0",
            "mand call before mandt0",
            "babble after mandt0",
            "colour-word clip in a name trial",
        ],
        mand90=dict(MD90_CFG),
    )
    res["v1"] = v1_out(world, steps)
    res["v1c"] = v1c_out(world, R2, steps)
    res["v1d"] = v1d_out(world, steps)
    res["acw"] = acw_out(world, steps)
    if world.nrsay is not None:
        res["rec"]["say"] = len(world.nrsay)
    return res


def v1_out(world, steps):
    """The schedule in the end file: trials and looks by kind, the checks that must stay 0, the description game by
    arm."""
    Q = NM_Q
    lst = lambda v: [int(x) for x in v.tolist()]  # noqa: E731

    def by_arm(cv):  # [n, bins, 3] (trials, correct, ate) -> per arm
        t_ = cv.view(4, Q, -1, 3).sum((1, 2)).double()
        return dict(
            trials=[int(r_[0]) for r_ in t_],
            resp=[round(float(r_[2] / r_[0]), 4) if r_[0] > 0 else None for r_ in t_],
            acc_resp=[round(float(r_[1] / r_[2]), 4) if r_[2] > 0 else None for r_ in t_],
            acc=[round(float(r_[1] / r_[0]), 4) if r_[0] > 0 else None for r_ in t_],
        )

    # in a covered-cup trial the words come before the cover
    e2_ = torch.where(world.a11k > 0, OP_PRES, OP_PRES + 4 * world._onsw() + world.otd)
    pend = world.nmtr & world.ndsc & (world.ocur < 0)
    rem = pend.long() * ((world.otc < e2_ - 2).long() * 2 + (world.otc == e2_ - 2).long())
    dnm_ok = bool((world.dnm + rem == 2 * world.ndc).all())
    kinds = dict(
        tr=["A1", "SEE", "A3", "A4", "A7b", "A3b", "A11", "A12", "BXT"],
        lk=["none", "A5", "A6", "A7a", "A8", "A9", "A10", "A11q", "BX"],
    )
    return dict(
        cfg=dict(V1CFG, steps=steps),
        acnt=lst(world.acnt),
        alkc=lst(world.alkc),
        astub=[lst(r_) for r_ in world.astub],
        kinds=kinds,
        aseg=lst(world.aseg),
        aseg_cols=[
            "held-out cup described",
            "name in the description game",
            "caregiver clip in silence",
            "cost in care",
            "utterance on a frame that takes none",
            "kind the row does not hold",
            "unlearnable cup heard its right name",
            "description words out of order",
        ],
        dcnt=lst(world.dcnt),
        dcnt_cols=[
            "A7a silent looks",
            "Sh's random words right by chance",
            "babble on A7b's first-word frame",
            "A6 named cup in the middle",
            "A6 looks",
            "names given to unlearnable cups",
            "A7b trials with the flipped distractor",
        ],
        desc=dict(
            ndc=lst(world.ndc),
            dnm=lst(world.dnm),
            dbx=lst(world.dbx),
            dnm_ok=dnm_ok,
            by_arm=by_arm(world.dcv),
            curve=dict(
                bin=100,
                cols=["trials", "correct", "ate"],
                by_arm=world.dcv.view(4, Q, -1, 3).sum(1).tolist(),
                body=world.dcv.tolist(),
            ),
        ),
        name=by_arm(world.ncv),
        tab_sha=dict(
            NM_DDECK=nm_sha16(world.NM_DDECK),
            NM_DDIST=nm_sha16(world.NM_DDIST),
            NM_DFLIP=nm_sha16(world.NM_DFLIP),
            NM_DBRI=nm_sha16(world.NM_DBRI),
            isH=nm_sha16(NM_ISH),
            isU=nm_sha16(NM_ISU),
            flip=nm_sha16(NM_FLIP),
            huew=nm_sha16(NM_HUEW),
            NM_TDECK=nm_sha16(world.NM_TDECK),
            NM_DIST=nm_sha16(world.NM_DIST),
        ),
        babble=dict(at_edge0=None if world.nsegb is None else int(world.nsegb), end=int(world.bbn.sum())),
    )


def wh_out(world):
    """The word choice in the end file: the settings, the weights, how many words were told."""
    return dict(
        knobs=dict(whlr=WH_LR, whe=WH_E),
        values=["likeness", "heard", "fed here", "not fed here", "told here"],
        w_arm=[[round(v_, 4) for v_ in a_] for a_ in world.wh.view(4, -1, 5).mean(1).tolist()],
        w_sd=[round(v_, 4) for v_ in world.wh.std(0).tolist()],
        told=int(world.whtd.sum()),
    )


def wt_row(world, R2):
    """One log line's fields about the word choice: how often not the reflex's word, how often a try, how often fed.
    Clears the counts of the window."""
    w_ = [int(v_) for v_ in world.wtw[R2].sum(0).tolist()]
    world.wtw.zero_()
    return dict(
        not_reflex=round(w_[1] / max(w_[0], 1), 4),
        tried=round(w_[2] / max(w_[0], 1), 4),
        fed=round(w_[4] / max(w_[3], 1), 4),
    )


def wt_out(world):
    """The word choice by row of the table, in the end file."""
    c = world.wtc.sum(0).double()
    n_ = c[:, 0].clamp(min=1)
    return dict(
        knobs=dict(wtk=WTAB_K, wtb=WTAB_B, wtf=WTAB_F, wte=WTAB_E, wtx=WTAB_X, wtm=WTAB_M),
        rows="0-35 name (6 x upper + lower), 36-41 upper, 42-47 lower, 48-50 place",
        n=[int(v_) for v_ in c[:, 0].tolist()],
        not_reflex=[round(v_, 4) for v_ in (c[:, 1] / n_).tolist()],
        tried=[round(v_, 4) for v_ in (c[:, 2] / n_).tolist()],
        learned=[int(v_) for v_ in c[:, 3].tolist()],
        fed=[int(v_) for v_ in c[:, 4].tolist()],
    )


def v6_cfg(steps):
    """The settings of the body, for the log and the end file."""
    return dict(
        V6,
        n_act=learner.N_A,
        nx=NM_NX,
        nf=V6_NF,
        drain=DRAIN,
        orgcost=ORG_COST,
        e_max=E_MAX,
        e0=E0,
        food_fruit=FOOD,
        mandt0=MAND_T0,
        nmt0=NM_T0,
        steps=steps,
        log=V6LOG,
    )


def v6_out(world, R2, steps):
    """The body's part of the end file."""
    lst = lambda v: [round(float(x), 6) for x in v.tolist()]  # noqa: E731
    return dict(
        cfg=v6_cfg(steps),
        cols=list(V6_COLS),
        fcols=list(V6_FCOLS),
        cnt=world.v6n.tolist(),
        sums=[[round(float(x), 6) for x in r_] for r_ in world.v6f.tolist()],
        cnt_r2=[int(x) for x in world.v6n[R2].sum(0).tolist()],
        end=dict(
            energy=lst(world.energy),
            F=lst(world.F),
            emd=lst(world.emd),
            emm=lst(world.emm),
            emf=lst(world.emf),
            ems=lst(world.ems),
            lp=lst(v6_lp(world)),
        ),
        nbuf_bad=int(world.v6bd),
        quarters=list(world.v6q),
    )


def binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    lg = math.lgamma
    return (
        min(
            1.0,
            sum(
                math.exp(lg(n + 1) - lg(i + 1) - lg(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p))
                for i in range(max(k, 0), n + 1)
            ),
        )
        if n > 0
        else 1.0
    )


@torch.no_grad()
def op_cap(br, senses, world, alive1):
    """A check that stops the run if it fails: while the fruit is hidden, what the brain gets is bit for bit the same
    whichever cup hides it; while it is shown, it differs. Nothing in the world is changed."""
    import copy

    objs = [world, senses]
    orig = [dict(vars(o)) for o in objs]
    snap = [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in sn.items()} for sn in orig]
    gens = list({id(v): v for sn in orig for v in sn.values() if isinstance(v, torch.Generator)}.values())
    gst = [g_.get_state() for g_ in gens]
    n = world.n
    full = lambda v: torch.full((n,), v, dtype=torch.long, device=dev)  # noqa: E731

    def put(final=False):
        for o, sn in zip(objs, orig if final else snap):
            for k in [k for k in vars(o) if k not in sn]:
                delattr(o, k)
            for k, v in sn.items():
                setattr(o, k, v if final or not torch.is_tensor(v) else v.clone())
        for g_, st in zip(gens, gst):
            g_.set_state(st)

    got = []
    for c, b in [(OP_PRES, b) for b in range(3)] + [(0, b) for b in range(3)]:
        put()
        world.otk, world.otd, world.ota, world.otp1, world.otp2, world.otin, world.otfl, world.otnc = (
            full(0),
            full(8),
            full(b),
            full(0),
            full(0),
            full(0),
            full(0),
            full(0),
        )
        world.ocs, world.ofc, world.otc = torch.arange(3, device=dev).repeat(n, 1), full(b), full(c)
        # the frames that show the fruit are seen by every body in this check
        world.oblind = torch.zeros(n, dtype=torch.bool, device=dev)
        world._oframe()
        cb, rec = copy.deepcopy(br), {}
        cb.feed = lambda x, alive, onset=None, extra_in=None, route=1.0, rec=rec: (
            rec.update(x=x.clone(), ei=None if extra_in is None else extra_in.clone())
            or {"q": torch.zeros(n, 1, 4, device=dev)}
        )
        feed_all(cb, senses, world, alive1)
        got.append(rec)
    put(True)
    eq = lambda u, v: (u is None and v is None) or (u is not None and v is not None and torch.equal(u, v))  # noqa: E731
    out = dict(
        x_same=all(torch.equal(got[0]["x"], g_["x"]) for g_ in got[1:3]),
        extra_same=all(eq(got[0]["ei"], g_["ei"]) for g_ in got[1:3]),
        n_extra=0 if got[0]["ei"] is None else int(got[0]["ei"].shape[-1]),
        shown_x_differs=not torch.equal(got[3]["x"], got[4]["x"]),
    )
    out["passed"] = out["x_same"] and out["extra_same"] and out["shown_x_differs"]
    assert out["passed"], out
    return out


def op_row(world, R2, olz):
    """One log line's fields about finding the hidden fruit, by kind and delay: [trials, share answered, share
    correct], and the favourite cup."""
    st = world.ost
    out = dict(
        op_acc={
            f"{OP_KN[k]}d{d}": [
                int(st[4 * k + j, 0]),
                round(float(st[4 * k + j, 1] / st[4 * k + j, 0].clamp(min=1)), 4),
                round(float(st[4 * k + j, 2] / st[4 * k + j, 0].clamp(min=1)), 4),
            ]
            for k in range(4)
            for j, d in enumerate(OP_D)
        }
    )
    ch, cr = world.ocho[R2], world.ocor[R2]
    tot, mx = ch.sum(1), ch.amax(1)
    m = tot > 0
    fav = ch.argmax(1)
    out["op_fav"] = (
        [
            round(float((mx / tot.clamp(min=1))[m].mean()), 4),
            round(float((cr.gather(1, fav[:, None])[:, 0] / mx.clamp(min=1))[m].mean()), 4),
        ]
        if bool(m.any())
        else None
    )
    world.ost.zero_(), world.ocho.zero_(), world.ocor.zero_()
    return out


def sig_g73(cnt, pb, K):
    """One log line's fields about the greedy call (clears the counts)."""
    gm = [[int(v) for v in r_] for r_ in cnt.view(3, K).tolist()]  # the plain [cup][call] counts
    r = sig_row73(torch.zeros(4, device=cnt.device), cnt, torch.zeros((), device=cnt.device), K)
    out = dict(mi_g=r["mi"], map_g=r["map"], pool_g=r["pool"], sig_pbad=int(pb), sig_gm=gm)
    pb.zero_()
    return out


def sig_row73(st, cnt, bad, K):
    """One log line's fields about the calls: the share right and answered, how much a call tells about the cup
    (mutual information), the usual call per cup."""
    s, c = st.tolist(), cnt.view(3, K).tolist()
    n = sum(map(sum, c))
    mi = (
        sum(
            c[i][j] / n * math.log2(c[i][j] * n / (sum(c[i]) * sum(r[j] for r in c)))
            for i in range(3)
            for j in range(K)
            if c[i][j] > 0
        )
        if n > 0
        else 0.0
    )
    mp = [max(range(K), key=lambda j: r[j]) if sum(r) > 0 else -1 for r in c]
    used = [m for m in mp if m >= 0]
    out = dict(
        sig_n=int(s[0]),
        u_acc=round(s[3] / max(s[1], 1), 4),
        u_resp=round(s[2] / max(s[1], 1), 4),
        mi=round(max(mi, 0.0), 4),
        map=mp,
        pool=int(len(used) > len(set(used))),
        sig_bad=int(bad),
    )
    st.zero_(), cnt.zero_(), bad.zero_()
    return out


def every_name():
    """The names of the modules below as one table: the saves keep them by name."""
    out = {}
    for part in (
        "state",
        "knobs",
        "cache",
        "trial",
        "world",
        "body",
        "recorder",
        "brain",
        "words",
        "caregiver",
        "record",
    ):
        out.update(vars(sys.modules[f"{__package__}.{part}"]))
    return out


def state_digest(x, h=None, seen=None):
    """One sha256 over a nested state: tensors by type, shape and bytes, generators by their state, containers by
    structure. An unknown type stops the run; nothing is hashed by guess."""
    import hashlib

    top = h is None
    h = hashlib.sha256() if top else h
    seen = {} if seen is None else seen
    if torch.is_tensor(x) or isinstance(x, (dict, list, tuple, set, torch.Generator)) or hasattr(x, "__dict__"):
        if id(x) in seen:
            h.update(b"R%d" % seen[id(x)][0])
            return h.hexdigest() if top else None
        seen[id(x)] = (len(seen), x)  # x is kept so that its id is not used again
    if torch.is_tensor(x):
        h.update(f"T{x.dtype}{tuple(x.shape)}".encode())
        h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(x, torch.Generator):
        h.update(b"G" + x.get_state().numpy().tobytes())
    elif isinstance(x, dict):
        h.update(b"D%d" % len(x))
        for k in sorted(x, key=str):
            h.update(str(k).encode() + b"=")
            state_digest(x[k], h, seen)
    elif isinstance(x, (list, tuple)):
        h.update(b"L%d" % len(x))
        for v in x:
            state_digest(v, h, seen)
    elif isinstance(x, set):
        h.update(b"S" + repr(sorted(x, key=repr)).encode())
    elif x is None or isinstance(x, (bool, int, float, str, bytes)):
        h.update(b"V" + repr(x).encode())
    elif isinstance(x, np.ndarray):
        h.update(f"N{x.dtype}{x.shape}".encode() + x.tobytes())
    elif isinstance(x, (np.generic, torch.dtype, torch.device, Path)):
        h.update(b"V" + repr(x).encode())
    elif isinstance(x, torch.nn.Module):  # a network: its tensors and its mode
        h.update(b"M" + type(x).__name__.encode())
        state_digest(dict(x.state_dict()), h, seen)
        state_digest({k: v for k, v in vars(x).items() if k not in ("_parameters", "_buffers", "_modules")}, h, seen)
        state_digest(dict(x._modules), h, seen)
    elif hasattr(x, "__dict__") and not isinstance(x, (type, type(len), type(lambda: 0))):
        h.update(b"O" + type(x).__name__.encode())
        state_digest(dict(vars(x)), h, seen)
    else:
        raise TypeError(f"state_digest: unsupported type {type(x)}")
    return h.hexdigest() if top else None


def ckpt_vars(name, o):
    """The attributes of an object that a checkpoint holds."""
    return {k: v for k, v in vars(o).items() if k not in CKPT_DERIVED.get(name, ())}


def ckpt_rebuild(objs):
    """After a restore: makes again what the checkpoint leaves out."""
    assert SP5 == _sp5_env(), f"the checkpoint's CREATURE_CACHE switch {SP5!r} differs from this process's {_sp5_env()!r}"
    s_ = objs["senses"]
    assert "fast" not in vars(s_), "ckpt_rebuild: senses.fast is there already"
    s_.fast = make_cortex(s_.keep)
    if "frat" not in vars(objs["world"]):  # an older checkpoint without this entry starts with False
        objs["world"].frat = torch.zeros(objs["world"].n, dtype=torch.bool, device=dev)


def ckpt_save(br, senses, world, R2, alive1, a, Wc, seed, t, lx=None):
    """Everything a test needs to go on from this body: one file, its sha256 and a small text file. For tests only;
    the run does not go on from it."""
    import hashlib
    import os
    import stat

    G = every_name()
    assert G["FWD"] is None, "ckpt: FWD (fwd > 0) is not supported"
    objs = dict(world=world, br=br, senses=senses)
    args = dict(R2=R2, alive1=alive1, a=a, Wc=Wc)
    if lx is not None:  # the locals of run() the next step reads
        args["lx"] = lx
    assert (
        world.apo is None
        and world.bso is None
        and world.npo is None
        and not bool(torch.as_tensor(world.nopass).any())
        and world.nmon
        and getattr(world, "tkcap", None) is None
        and getattr(world, "adfix", None) is None
        and torch.is_tensor(getattr(world, "tklk", None))
    ), "ckpt: a knob is set"
    life_g = {k: G[k] for k in LIFE_GLOBALS}
    skip = set(LIFE_GLOBALS)
    gdig, gskip = {}, []
    # all other module tensors: only their digest (whoever loads the file with the same options must get the same)
    for k, v in G.items():
        if k.startswith("__") or k in skip or not (torch.is_tensor(v) or isinstance(v, (dict, list, tuple))):
            continue
        try:
            gdig[k] = state_digest(v)
        except TypeError:
            gskip.append(k)
    head = dict(
        world_sha256=source_sha(),
        argv=sys.argv[1:],
        seed=seed,
        step=t,
        torch=torch.__version__,
        device=str(dev),
        n=int(world.n),
        tag=OPT.get("tag"),
    )
    head["v12"] = dict(sp5=SP5, cgras=CGRAS, say2o=SAY2O, stq=STQ)  # the options, by name, for the reader of the file
    head["v12"]["acw"] = ACW
    head["v12"]["cgst"] = CGST
    head["v12"]["c1p2"] = dict(plw=PLW, plrow=PLROW, plwh=PLWH)
    head["v12"]["stb"] = STB
    head["v12"]["stbx"] = STBX
    head["v12"]["bsm"] = BSM
    head["v12"]["v2b"] = dict(rsk=RSK, cgsw=CGSW, cgask=CGASK, rcn=RCN, a3o=A3O)
    head["v12"]["v3"] = dict(rskf=RSKF, mfn=MFN)
    head["v12"]["v31"] = dict(s4el=S4EL, s4k=S4K)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(a3s=A3S, a3u=A3U)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(fsp=FSP, fspa=FSPA, exhc=EXHC)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(a3d=A3D, a3c=A3C, cga3=CGA3)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(fsg=FSG)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(s2cb=S2CB)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(stbo=STBO)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(a3p=A3P)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(a3q=A3Q)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(s4mm=S4MM)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(s4ml=S4ML, s4nf=S4NF, s4mmf=S4MMF)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(s4dg=S4DG)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(fdr=FDR)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(s4j=S4J)
    head["v12"].setdefault("v31", dict(s4el=S4EL, s4k=S4K)).update(
        s4hab=S4HAB, s4first=S4FIRST, s4rec=S4REC, s4hab_eta=S4HAB_ETA, s4hab_half=S4HAB_HALF
    )
    # the observers' switches are off in a saved run
    assert (world.novc is None) and (not world.a12nf), "ckpt: novc / a12nf is set"
    head["v12"]["v35np"] = dict(
        t2fam=T2FAM, t2nov=T2NOV, t2nf=T2NF, t2lp0=T2LP0, fam_k=FAM_K, fam_r=FAM_R, fam_c0=FAM_C0, fam_half=FAM_HALF
    )
    head["v12"]["v35t2ab"] = dict(
        t2a=T2A,
        t2b=T2B,
        t2b_b=T2B_B,
        t2b_n=T2B_N,
        t2b_th=T2B_TH,
        t2deck=T2DECK,
        t2g_k=T2G_K,
        t2g_l=T2G_L,
        t2g_seed=T2G_SEED,
        nm_q=int(NM_Q),
        t2an=world.t2an.tolist(),
        t2bc=world.t2bc.sum(0).tolist(),
        t2gc=None,
        t2gr=None,
    )
    head["v12"]["v35l11"] = dict(
        t2b_off_from=T_SILH,
        g_energy_hold=None,
        stage_edges=None,
        stage_energy_sum=None,
        stage_body_steps=None,
        stage_deaths=None,
    )
    head["v12"]["v35l12"] = dict(
        t2gt=T2G0,
        t2gt_given=T2GT is not None,
        b_off_from=T2G0,
        ri_off_from=T2G0,
        hold_after=None,
        hold_in_ledger=bool(T2DECK),
    )
    head["v12"]["v35i1"] = dict(c2hp=C2HP)
    head["v12"]["v35i1g"] = dict(c2hg=C2HG)
    head["v12"]["v35la"] = dict(c2la=C2LA, gamma=GAMMA_W)
    head["v12"]["v35lt"] = dict(c2lt=C2LT, gamma=GAMMA_W)
    head["v12"]["v35hr"] = dict(c2hr=C2HR)
    head["v12"]["v35ow"] = dict(c2ow=C2OW, cols=C2OW_NX)
    head["v12"]["v35sm"] = dict(c2sm=C2SM, m=C2SM_M, k=C2SM_K)
    head["v12"]["v35av"] = dict(c2av=C2AV)
    head["v12"]["v35rq"] = dict(
        rcnq=NQ_RCN, rcn=RCN, rule="v2b_recent: recent cos > candidate cos + 1e-6, no (1 - conc) on either side"
    )
    head["v12"]["v35cu"] = dict(
        cgxu=UCGX,
        paid="every paid word, reward and energy: alone (cgx kind 0) cgxu units, near the caregiver (kind 1) "
        "cgxr x cgxu; new pattern 0",
    )
    head["v12"]["v35qs"] = dict(
        q9h=Q9H, q9=list(C6["q9"]), order=["what", "where", "how"], rule="A9 looks; the covered cup keeps a11mix"
    )
    head["v12"]["v35qh"] = dict(
        qhd=QHD,
        lr=QH_LR,
        eps=QH_EPS,
        gamma=GAMMA_W,
        w_axes=["arm", "what / where / how x 1, hunger, fatigue", "action 0-13"],
        w=world.qhw.view(4, -1, 9, learner.N_A).mean(1).tolist(),
        n_learned=world.qhn.view(4, -1, learner.N_A).sum(1).tolist(),
        w_absmax=float(world.qhw.abs().max()),
        frames_axes=["arm", "what / where / how", "age row 0-6"],
        frames=world.qhc.view(4, -1, 3, len(V1_EDGE) + 1).sum(1).tolist(),
        looks_cols=["A9", "A11q", "other"],
        looks=world.qhs.view(4, -1, 3).sum(1).tolist(),
    )
    head["v12"]["v35cc"] = dict(
        cgxcap=CGCAP,
        words=CGCAPN,
        l3c=world.l3c.sum(0).tolist(),
        l3c_cols=["said in a paid window", "understood", "paid"],
        cgxn=world.cgxn.sum(0).tolist(),
    )
    assert not getattr(world, "acwsc", False), "ckpt: acwsc is set"
    head["v12"]["v35aw"] = dict(acwo=ACWO, frame="acw_step f1 (otc 1), actions 1-4 open")
    head["v12"]["v35s5"] = dict(c2smk=C2SM_K)
    head["v12"]["v35c4"] = dict(c4mf=C4MF, hold=C4M_T)
    head["v12"]["v35mx"] = dict(
        a11mix=A11MIX,
        seed_off=9421,
        rule="A9 how: judge v1c_judge9 q 2, food v1c_give src 4 (s4nf: none), no frame-5 repeat, no s4ml meal",
    )
    head["v12"]["v35l3s"] = dict(l3s=L3S, unit=1 / (A12_LEN - 1), seed_off=9351, echo=0)
    head["v12"]["v35l3s"]["l3sx"] = L3SX
    head["v12"]["v35cgx"] = dict(
        cgx=CGX,
        cgxr=CGXR,
        unit=1 / (A12_LEN - 1),
        value="max(food_val, 0)",
        kinds="c % 4: 3 new pattern 0, 1 caregiver near cgxr + grey ball + name answer, else 1",
        paid="name, colour, place",
        seed_off=9353,
    )
    head["v12"]["v35frx"] = dict(
        frx=FRX,
        skip=4,
        bite=3,
        rule="q[4] += frx relu(-d), q[3] -= frx relu(-d); d = the brain's d column before its gain (tkd or "
        "adfix, tkdq map); TD reads q0, replay rebuilds q from h",
    )
    head["v12"]["v35frx2"] = dict(
        window="phase 3 and lk < 0 only",
        meal="off while world.frat (the last window bite ate food)",
    )
    head["v12"]["v35hz"] = dict(
        hz=HZ,
        hzg=HZG,
        hzt=HZT,
        skip=4,
        bite=3,
        rule="q[4] += hzg max(0, "
        + "max(0, Q bite)"
        + " - gap / hzt); gap = Q bite - best other Q (no skip, no shut action), before frx; open choice "
        "frames of a trial only (not A12, a look, an answer frame); TD reads q0",
    )
    head["v12"]["v35nv"] = dict(
        nvh=NVH,
        lr=NV_LR,
        eps=NV_EPS,
        gamma=GAMMA_W,
        middle_max=T2B_TH,
        learns=bool(T2B),
        w_axes=["arm", "left / middle / right patch", "action 0-3"],
        w=world.nvw[:, :, :4].view(4, -1, 3, 4).mean(1).tolist(),
        n_learned=world.nvn.view(4, -1, learner.N_A).sum(1).tolist(),
        w_absmax=float(world.nvw.abs().max()),
    )
    if ANS20:
        head["v12"]["v35an"] = dict(one_.split("-") for one_ in ANS20.split(","))
    head["v12"]["v35fp"] = dict(
        qwg=QWG,
        a11hf=A11HF,
        c2ltg=C2LTG,
        frxh=FRXH,
        a12fb=A12FB,
        a12fb_edges=list(V1_EDGE),
        a12fb_cols=["new cup", "seen cup", "no faced cup", "no bite"],
        a12fb_n=world.a12fb.tolist(),
    )
    head["v12"]["v35p11"] = dict(
        pay11=list(PAY11),
        cols=list(PAY11_COLS),
        n=world.pay11c.tolist(),
        states=["hungry", "full", "tired", "fresh"],
        words=world.pay11w.tolist(),
        scene="covered cup 'how' (a11q), a life before the silence",
    )
    if EVS_EDGE is not None:  # the schedule and the layout of the genes in this run
        head["v12"]["evo"] = dict(evs=None if EVS_EDGE is None else list(EVS_EDGE), evq=None)
    # the number of actions and the start of the silence
    head.update(
        name=NAME,
        b4=dict(N_A=int(learner.N_A), EPS=float(learner.EPS)),
        v1d=dict(t_sil=T_SIL, t_silh=T_SILH, steps=STEPS_),
    )
    pay = dict(
        head=head,
        classes={k: type(o).__name__ for k, o in objs.items()},
        objs={k: ckpt_vars(k, o) for k, o in objs.items()},
        args=args,
        life=life_g,
        gscal={
            k: v for k, v in G.items() if not k.startswith("__") and (v is None or type(v) in (bool, int, float, str))
        },
        gdig=gdig,
        gskip=gskip,
        rng=torch.get_rng_state(),
        dig=dict(
            objs={k: state_digest(ckpt_vars(k, o)) for k, o in objs.items()},
            args=state_digest(args),
            life=state_digest(life_g),
        ),
    )
    p = Path(CKPTDIR) / f"ck_{OPT.get('tag', 'x')}_seed{seed}_t{t}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists(), f"ckpt: {p} exists (never overwritten)"
    torch.save(pay, p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(file=p.name, sha256=sha, bytes=p.stat().st_size, step=t, seed=seed, head=head, dig=pay["dig"]),
            indent=1,
        ),
        encoding="utf-8",
    )
    os.chmod(p, stat.S_IREAD)
    print("ckpt", t, p.name, p.stat().st_size, sha[:16], flush=True)


def _rs_gdig():
    """{name: digest} of every module value that is not a function, module or class."""
    import types

    out = {}
    for k, v in list(every_name().items()):
        if (
            k.startswith("__")
            or k == "_MEMO"
            or isinstance(v, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type, functools.partial))
            or callable(v)
            and not torch.is_tensor(v)
            and not isinstance(v, torch.nn.Module)
        ):
            continue
        try:
            out[k] = state_digest(v)
        except (TypeError, RuntimeError):
            out[k] = "skip"
    return out


def _rs_dig(d):
    """{key: digest} of a dict, 'skip:<type>' for a value that has none."""
    out = {}
    for k, v in d.items():
        try:
            out[k] = state_digest(v)
        except (TypeError, RuntimeError):
            out[k] = "skip:" + type(v).__name__
    return out


def _rs_locals(fr):
    """The locals of run() worth saving."""
    import types

    return {
        k: v
        for k, v in fr.f_locals.items()
        if k not in ("world", "br", "senses", "tag")
        and not k.startswith("rs_")
        and not isinstance(
            v,
            (
                types.ModuleType,
                types.FunctionType,
                types.BuiltinFunctionType,
                types.MethodType,
                type,
                functools.partial,
            ),
        )
    }


def rs_save(fr, world, br, senses, g0, seed, tag, t):
    """The whole state after step t, taken at the top of step t + 1, with digests. Never overwrites a file. Reads
    only."""
    import hashlib
    import random

    g1 = _rs_gdig()
    gch = sorted(k for k in g1 if g0.get(k) != g1[k]) + [k for k in LIFE_GLOBALS if k not in g1]
    objs = dict(world=ckpt_vars("world", world), br=ckpt_vars("br", br), senses=ckpt_vars("senses", senses))
    loc = _rs_locals(fr)
    rng = dict(torch=torch.get_rng_state(), np=np.random.get_state(), py=random.getstate())
    if dev.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(dev)
    head = dict(
        t=t,
        seed=seed,
        steps=int(OPT.get("steps", 0)),
        opt={k: v for k, v in OPT.items()},
        world_sha256=source_sha(),
        device=str(dev),
        torch=torch.__version__,
    )
    dig = dict(
        objs={k: state_digest(v) for k, v in objs.items()},
        loc=_rs_dig(loc),
        gval=_rs_dig({k: every_name()[k] for k in gch}),
    )
    pay = dict(head=head, objs=objs, loc=loc, gval={k: every_name()[k] for k in gch}, gdig=g1, rng=rng, dig=dig)
    p = Path(RSDIR) / f"rs_{tag}_seed{seed}_t{t}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists(), f"rsave: {p} exists (never overwritten)"
    torch.save(pay, p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(
                file=p.name,
                sha256=sha,
                bytes=p.stat().st_size,
                head=dict(head, opt=None),
                argv=sys.argv[1:],
                dig=dig,
                gval=gch,
                loc=sorted(loc),
                gskip=sorted(k for k, v in g1.items() if v == "skip"),
            ),
            indent=1,
        ),
        encoding="utf-8",
    )
    print("rsave", t, p.name, p.stat().st_size, sha[:16], "globals", gch, flush=True)
