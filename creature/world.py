"""The stage: the arena, the turntable with its three cups, the eye's picture and one step of the bodies. It knows
nothing of the brain; it only gets the actions."""

import math
import torch
from . import learner, state
from .knobs import (
    A11_PW, A11_QP, A12_LEN, A12_PF, A3D, A3O, A3S, ACW_COLS, BB_D, BB_NP, BB_NVB, BITE, BODY, BXS, C, C6,
    C6_COLS, CARE, CGX, CG_COLS, CROWN_Y, E0, E_MAX, FAM_K, FOOD, FOV, GROUP, H_EYE, K_A11, K_A12, K_BXT, L,
    LK_A11Q, LK_BX, NAME, NBIN, NM_A16, NM_ALPHA, NM_ASD, NM_BNAMES, NM_C, NM_CAPW, NM_D18, NM_FLIP, NM_GREY,
    NM_HOZ, NM_HUES, NM_HUEW, NM_ISB, NM_ISH, NM_ISU, NM_KP, NM_LS, NM_NAMES, NM_NDS, NM_NK, NM_NLOOK, NM_NLOOK88,
    NM_NP, NM_NTR, NM_PAIRS, NM_PERM, NM_Q, NM_RIM, NM_SHUF, NM_SIL, NM_SPLIT, NM_TH, N_FRUIT, N_POISON, N_ROCK,
    N_TREE, OC_ALLOW, OC_BRI, OC_LISTEN, OC_PERM, OC_T, OPT, OP_HC, OP_ITI, OP_PAIR, OP_PRES, OP_R, OP_RC, OP_RF,
    OP_WIN, ORG_COST, PLW, PLW_COLS, REACH, R_CROWN, R_ROCK, R_TRUNK, S2N_COLS, SC_D, SC_ISTR, SC_NU, SC_NVTR,
    SC_TR, SIGHT, SIGM, STEP, T2A, T2_LIFE_PAIRS, TRUNK_H, TRY, TURN, T_SIL, T_SILH, V1_EDGE, V1_FLIP, V1_LISTEN_T,
    V1_LKN_T, V1_LK_T, V1_NA, V1_NAMETR_T, V1_SLK_T, V1_STR_T, V1_TR_T, V2B_COLS, V6, V6_COLS, V6_FCOLS, V6_NF,
    _sp5_disable, dev, v1_draw
)  # fmt: skip
from .cache import _KEPT, _keep
from .trial import nov_hues, op_draw, op_rel, op_swap1, plw_trial, v6_act


class World:
    """The stage and everything on it, for all bodies at once: tensors of length n."""

    def __init__(self, n, gen):
        """Everything the world and the bodies on it remember. Most names are explained where they are set."""
        self.n, self.gen = n, gen
        self.gi = torch.arange(n, device=dev) // GROUP  # the arena of each body
        assert n % GROUP == 0
        self.fence, self.bc = None, None  # fence posts [n, K, 2] and bush centres [n, bushes, 2]
        u = lambda *s: torch.rand(*s, generator=gen, device=dev)  # noqa: E731
        self.tree = 1.5 + u(n, N_TREE, 2) * (L - 3)
        self.rock = 1.0 + u(n, N_ROCK, 2) * (L - 2)
        self.fruit, self.poison = torch.zeros(n, N_FRUIT, 2, device=dev), torch.zeros(n, N_POISON, 2, device=dev)
        everyone = torch.ones(n, dtype=torch.bool, device=dev)
        self.fruit = self._place(self.fruit, everyone[:, None].expand(n, N_FRUIT))
        self.poison = self._place(self.poison, everyone[:, None].expand(n, N_POISON))
        self.pos, self.head = torch.zeros(n, 2, device=dev), u(n) * 2 * math.pi
        self.energy = torch.full((n,), E0, device=dev)
        self.hyd = torch.full((n,), E0, device=dev)
        self.pond = 2.0 + u(n, 2) * (L - 4)
        # a remembered place, and is it known
        self.wp, self.wk = torch.zeros(n, 2, device=dev), torch.zeros(n, device=dev)
        self.swp, self.swk = torch.zeros(n, 2, device=dev), torch.zeros(n, device=dev)
        self.sj, self.sl = torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, device=dev)
        self.wound = torch.zeros(n, dtype=torch.bool, device=dev)
        self.loud, self.pbin = torch.zeros(n, device=dev), torch.full((n,), NBIN // 2 - 1, dtype=torch.long, device=dev)
        self.tdeaths = torch.zeros(n, device=dev)
        self.age = torch.zeros(n, device=dev)  # steps since this body was last set anew
        self.tdeaths_all = torch.zeros(n, device=dev)  # the same over the whole run
        self.dark = torch.zeros(n, dtype=torch.long, device=dev)
        self.bel = torch.ones(n, dtype=torch.bool, device=dev)  # the remembered rule: red is good (true at the start)
        self.sbel = torch.ones(n, dtype=torch.bool, device=dev)  # the remembered season: plenty
        self.ph = torch.zeros(n, device=dev)  # the phase of the rule belongs to the world, not to the body
        self.sp = torch.zeros(n, device=dev)  # and so does the season
        self.shk, self.skst = torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev)
        # the turntable: the body stands at the centre, nothing else grows there. A trial: kind (0 no swap, 1 the
        # fruit's cup is swapped, 2 the other two are, 3 two swaps), delay, the fruit's slot, the pairs, the arcs,
        # clock; ocs [n, 3] the slot of each cup, ofc the cup with the fruit, ocp where the cups are drawn
        self.tree, self.rock = torch.full_like(self.tree, 50.0), torch.full_like(self.rock, 50.0)
        s0 = gen.initial_seed()
        self.tgen, self.pgen = (torch.Generator(device=dev).manual_seed(s0 + o) for o in (311, 373))
        zl = lambda: torch.zeros(n, dtype=torch.long, device=dev)  # noqa: E731
        self.ocen = torch.full((n, 2), L / 2, device=dev)
        self.oh0 = torch.randint(0, 16, (n,), generator=self.tgen, device=dev).float() * TURN
        # a quad (i, i + NM_Q, i + 2 NM_Q, i + 3 NM_Q) sees the same scene: that of its first body
        assert n == 4 * NM_Q, f"name needs {4 * NM_Q} bodies (4 copies of {NM_Q} genomes)"
        self.oh0 = self.oh0[torch.arange(n, device=dev) % NM_Q]
        self.otk, self.otd, self.ota, self.otp1, self.otp2, self.otin, self.otfl, self.otnc, self.otc, self.ofc = (
            zl() for _ in range(10)
        )
        self.ocs, self.ocp = torch.arange(3, device=dev).repeat(n, 1), torch.zeros(n, 3, 2, device=dev)
        # specs of a test in a queue, the next one, the one running (-1 none), its results
        self.ospec, self.oqi, self.ocur, self.ores = None, zl(), zl() - 1, None
        self.ost, self.ocho, self.ocor = (
            torch.zeros(16, 3, device=dev),
            torch.zeros(n, 3, device=dev),
            torch.zeros(n, 3, device=dev),
        )
        self.ostep = torch.zeros((), device=dev)
        # who is told where the fruit is, and who has to go without seeing it
        sga = torch.arange(n, device=dev)
        self.sgrg = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 71)
        self.sgpt, self.sgpe = (sga, sga)
        # sgpe = the first body of the quad, whose draws all four take
        self.sgpe = sga % NM_Q
        self.oblind = torch.full((n,), SIGM == "tA", dtype=torch.bool, device=dev)
        self.sgpw = None  # (tests only)
        self.sgpp = None  # (tests only)
        # the fruit's slot at the choice, the heard signal (-1 none), and the fruit's slot of the trial that ended
        self.ofs, self.sgh, self.spfs = zl(), zl() - 1, zl()
        self.spsh, self.spdl = zl() - 1, zl()  # the word and the delay of the trial that ended
        # a trial ended and a new one starts; was it right, was it eaten; was the body blind to the fruit
        self.sgfin, self.olc, self.ole, self.spbl = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(4))
        # the coloured cups: occ [n, 3] slot -> colour, ocb brightness; the other three are set by tests only
        self.cgen = torch.Generator(device=dev).manual_seed(s0 + 421)
        self.occ, self.ocb = torch.arange(3, device=dev).repeat(n, 1), torch.ones(n, 3, device=dev)
        self.ocpl, self.ocpb, self.sgpl = None, None, None
        self.spfc = zl()  # the colour of the cup with the fruit in the trial that ended
        # (record)
        self.lho, self.sgdb = (
            torch.zeros((), dtype=torch.long, device=dev),
            torch.zeros((), dtype=torch.long, device=dev),
        )
        self.ocn = torch.zeros(17, device=dev)  # the trials of the run by colour and slot (record)
        # the sounds: sgs the heard clip (-1 none), scw / scn / scp the ear's four units, their wins and win
        # frequency, sch the clips heard so far; the rest is record
        self.sgs, self.spss = zl() - 1, zl() - 1
        self.sgps = None
        self.scw, self.scw0 = torch.zeros(n, SC_NU, SC_D, device=dev), torch.zeros(n, SC_NU, SC_D, device=dev)
        self.scn, self.scp = torch.zeros(n, SC_NU, device=dev), torch.full((n, SC_NU), 1.0 / SC_NU, device=dev)
        self.sch = zl()
        self.scref = torch.full((n, len(SC_TR)), -1, dtype=torch.long, device=dev)
        # a stream of its own: 2 draws per body whenever trials start
        self.sgsg = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 4831)
        self.sple = torch.zeros((), dtype=torch.long, device=dev)
        self.scfz = False
        # the babbling: bbpi a fixed cycle through the plans per body (for one arm)
        self.bbgen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8481)
        # the mean sound of each plan, how often heard, how often said
        self.bbm, self.bbc, self.bbn = (
            torch.zeros(n, NM_NP, BB_D, device=dev),
            torch.zeros(n, NM_NP, device=dev),
            torch.zeros(n, NM_NP, device=dev),
        )
        # a random order of the plans per body
        bo_ = torch.rand(
            n, BB_NP, generator=torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8482), device=dev
        ).argsort(1)
        # one cycle through all 36 plans; no plan maps to itself
        self.bbpi = torch.empty_like(bo_).scatter_(1, bo_, bo_.roll(-1, 1))
        # the calls: mdq Q(colour, plan); hcm / hcn what the caregiver was heard to say for each colour eaten; mda /
        # mdc / mdw the waiting call: plan, colour attended to, word understood; mdhat the plan imitation proposed;
        # the rest is record
        self.mdgen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8591)
        self.mdq, self.hcm, self.hcn = (
            torch.zeros(n, 3, NM_NP, device=dev),
            torch.zeros(n, 3, BB_D, device=dev),
            torch.zeros(n, 3, device=dev),
        )
        self.mda, self.mdc, self.mdw = (torch.full((n,), -1, dtype=torch.long, device=dev) for _ in range(3))
        self.mdn, self.md50, self.mdh = (
            torch.zeros(n, dtype=torch.long, device=dev),
            torch.zeros(n, device=dev),
            torch.zeros(n, 100, device=dev),
        )
        self.mdu, self.mdac = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        self.mdhat, self.mdon = torch.full((n, 3), -1, dtype=torch.long, device=dev), False
        # the names. odone: the body ate in this window and is held until it closes
        self.odone = torch.zeros(n, dtype=torch.bool, device=dev)
        # the looks: lk the frame 0..4 (-1 none), nref / nrb the three cups shown and their brightness, nhd the slot
        # the head turns to (1 = middle), nlkd this trial has had its look, nmon are looks on; then the shuffled
        # decks: which cups, how bright, and the order of babbling
        self.lk, self.nlkd, self.nmon = (
            torch.full((n,), -1, dtype=torch.long, device=dev),
            torch.zeros(n, dtype=torch.bool, device=dev),
            False,
        )
        self.nref, self.nrb = torch.zeros(n, 3, dtype=torch.long, device=dev), torch.ones(n, 3, device=dev)
        self.nhd, self.nlc = torch.ones(n, dtype=torch.long, device=dev), zl()
        ndk_ = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8601)
        self.NM_DECK = torch.rand(NM_Q, NM_NLOOK // 10, 30, generator=ndk_, device=dev).argsort(-1)
        self.NM_BRI = 1 + OC_BRI * (2 * torch.rand(NM_Q, NM_NLOOK, 3, generator=ndk_, device=dev) - 1)
        self.NM_BORD = torch.tensor(NM_KP, device=dev)[torch.rand(NM_Q, NM_NK, generator=ndk_, device=dev).argsort(-1)]
        # the caregiver's side: nT the cup the caregiver means, nj the clip number, nclp the plan the caregiver says (-1
        # none), nhist / nhn the cups the caregiver named last; the rest are counters
        self.ntg = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8602)
        self.nsg = None
        self.nsl, self.nT, self.nj, self.nclp = zl() + 1, zl() + 1, zl(), zl() - 1
        self.nask = torch.zeros(n, dtype=torch.bool, device=dev)
        self.nhist, self.nhn = torch.full((n, NM_CAPW), -1, dtype=torch.long, device=dev), zl()
        self.nqa, self.nqr, self.nfi, self.ncfb, self.nbk = zl(), zl(), zl(), zl(), zl()
        self.nqd, self.nlkho, self.noov, self.nyc, self.natt = (
            torch.zeros((), dtype=torch.long, device=dev) for _ in range(5)
        )
        self.necho = torch.zeros(BB_NVB, 2, device=dev)
        self.nvoice, self.nvsame = (torch.arange(n, device=dev) % NM_Q) % BB_NVB, None
        self.nL = torch.zeros(n, 30, 36, device=dev)
        self.nlog = None
        # some words are harder: a factor per word and body (all bodies differ)
        nag_ = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8606)
        self.NM_A = (NM_ALPHA * torch.exp(NM_ASD * torch.randn(n, 30, generator=nag_, device=dev))).clamp(0, 1)
        self.nnm, self.nlq, self.nbx, self.nmis = zl(), zl(), zl(), zl()
        # the clips of the test and what it found
        njg_ = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8605)
        self.nJT = torch.stack(
            [
                torch.randint(0, 8, (30, 6), generator=njg_, device=dev),
                4 + torch.randint(0, 8, (30, 6), generator=njg_, device=dev),
            ],
            -1,
        )
        self.nJX = NM_HOZ[NM_PERM[:, None].expand(-1, 6), self.nJT[..., 0], self.nJT[..., 1]]
        self.NK = torch.full((n, len(NM_C), len(NM_TH)), -1, dtype=torch.long, device=dev)
        self.nacc0 = None
        # the name trials: NM_TDECK the cup that hides the fruit, NM_DIST the two others, NM_BRI their brightness,
        # NM_BORD the order of babbling, all shuffled once from one generator; nph the plan the ear heard, held
        # through the window (-1 none), ntgt the target; then curves and records. The decks come from a generator on
        # the processor, so they are the same on every device
        ndk_ = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 8601)
        # the cups whose names are played for food
        ta_ = torch.rand(NM_Q, NM_NTR // 16, 16, generator=ndk_).argsort(-1)
        kd_ = torch.rand(NM_Q, NM_NTR, 15, generator=ndk_).argsort(-1)[..., :2]
        a16_ = NM_A16.cpu()
        self.NM_TDECK = a16_[ta_].to(dev)
        self.NM_DIST = a16_[kd_ + (kd_ >= ta_.view(NM_Q, NM_NTR, 1)).long()].to(dev)
        self.NM_BRI = (1 + OC_BRI * (2 * torch.rand(NM_Q, NM_NTR, 3, generator=ndk_) - 1)).to(dev)
        self.NM_BORD = torch.tensor(NM_KP)[torch.rand(NM_Q, NM_NK, generator=ndk_).argsort(-1)].to(dev)
        self.nsg = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8607)
        self.nmtr, self.nph, self.ntgt = torch.zeros(n, dtype=torch.bool, device=dev), zl() - 1, zl() - 1
        self.nsame, self.ncor, self.neat = zl(), zl(), zl()
        self.ncv = torch.zeros(n, NM_NTR // 100 + 1, 3, dtype=torch.long, device=dev)
        self.nhw, self.nbw, self.nsb = (
            torch.zeros(n, 2, dtype=torch.float64, device=dev),
            torch.zeros(n, 2, dtype=torch.float64, device=dev),
            torch.zeros(n, device=dev),
        )
        self.ntk = torch.zeros(3, 2, dtype=torch.float64, device=dev)
        self.ntw, self.nsbb = torch.zeros(4, dtype=torch.long, device=dev), torch.zeros(n, device=dev)
        self.npo, self.nt87 = None, 0
        self.nrsb = (
            torch.arange(4, device=dev)[:, None] * NM_Q + torch.arange(min(8, NM_Q), device=dev)[None]
        ).flatten()
        self.nrtr = torch.full((len(self.nrsb), NM_NTR, 5), -1, dtype=torch.int32, device=dev)
        self.nrim = []
        # the decks of the looks, and the memory of names itself: nH [n, plan, features] what was seen when a plan was
        # heard (0 at the start), nHc how often it was heard. nlclp / nlph the plan said and the plan heard in this
        # look; the rest are counters, and those marked with nbrew, nblk, nlp4 and nhsb must stay 0
        self.NM_LDECK = torch.rand(NM_Q, NM_NLOOK88 // 10, 30, generator=ndk_).argsort(-1).to(dev)
        self.NM_LBRI = (1 + OC_BRI * (2 * torch.rand(NM_Q, NM_NLOOK88, 3, generator=ndk_) - 1)).to(dev)
        # the deck of the description game: the cup, two others, and now and then the same cup upside down (its
        # colours swapped)
        td_ = torch.rand(NM_Q, NM_NDS // 18, 18, generator=ndk_).argsort(-1)
        dd_ = torch.rand(NM_Q, NM_NDS, 17, generator=ndk_).argsort(-1)[..., :2]
        d18_ = NM_D18.cpu()
        tgd_ = d18_[td_]
        dist_ = d18_[dd_ + (dd_ >= td_.view(NM_Q, NM_NDS, 1)).long()]
        self.NM_DFLIP = torch.rand(NM_Q, NM_NDS, generator=ndk_) < V1_FLIP
        fl_ = NM_FLIP.cpu()[tgd_.view(NM_Q, NM_NDS)]
        use_ = self.NM_DFLIP & ~NM_ISH.cpu()[fl_]
        d0_ = torch.where(use_, fl_, dist_[..., 0])
        d1_ = torch.where(use_ & (dist_[..., 1] == fl_), dist_[..., 0], dist_[..., 1])
        self.NM_DBRI = (1 + OC_BRI * (2 * torch.rand(NM_Q, NM_NDS, 3, generator=ndk_) - 1)).to(dev)
        tdc_, ddc_ = self.NM_TDECK.cpu(), torch.stack([d0_, d1_], -1)
        tg4_ = tdc_.view(NM_Q, -1)
        assert bool((tdc_.sort(-1).values == NM_A16.cpu()).all()) and bool((tgd_.sort(-1).values == d18_).all()), (
            "decks: rows are permutations"
        )
        assert bool((self.NM_DIST.cpu() != tg4_[..., None]).all()) and bool(
            (self.NM_DIST.cpu()[..., 0] != self.NM_DIST.cpu()[..., 1]).all()
        ), "decks: A4 distractors"
        assert bool((ddc_ != tgd_.view(NM_Q, NM_NDS, 1)).all()) and bool((ddc_[..., 0] != ddc_[..., 1]).all()), (
            "decks: A7b distractors"
        )
        isu_, isb_, ish_ = NM_ISU.cpu(), NM_ISB.cpu(), NM_ISH.cpu()
        assert not bool(
            isu_[tdc_].any() or isu_[self.NM_DIST.cpu()].any() or isb_[tdc_].any() or isb_[self.NM_DIST.cpu()].any()
        ), "decks: A4 holds A16 only"
        assert not bool(ish_[tgd_].any() or ish_[ddc_].any()), "decks: A7b holds D18 only"
        assert abs(float(use_.float().mean()) - V1_FLIP * 12 / 18) < 0.02, "decks: the flipped distractor's share"
        self.NM_DDECK, self.NM_DDIST, self.NM_DFLIPU, self.NM_DFLIP = (
            tgd_.to(dev),
            ddc_.to(dev),
            use_.to(dev),
            self.NM_DFLIP.to(dev),
        )
        # the cups of the free stretches
        self.A12_DECK = torch.rand(NM_Q, V1_NA // 10 + 1, 30, generator=ndk_).argsort(-1).to(dev)
        self.A12_BRI = (1 + OC_BRI * (2 * torch.rand(NM_Q, (V1_NA // 10 + 1) * 10, 3, generator=ndk_) - 1)).to(dev)
        # which name trials become place trials
        assert NM_NTR % 16 == 0, "the A4 deck is a multiple of 16"
        gpl_ = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9171)
        self.PLW_SEL = (
            (torch.rand(NM_Q, NM_NTR // 16, 16, generator=gpl_).argsort(-1).argsort(-1) < round(PLW * 16))
            .reshape(NM_Q, NM_NTR)
            .to(dev)
        )
        self.plwc = torch.zeros(n, len(PLW_COLS), dtype=torch.long, device=dev)
        self.PLW_W = (torch.rand(NM_Q, NM_NTR, generator=gpl_) * 3).long().clamp(max=2).to(dev)
        self.plwf = torch.zeros(n, dtype=torch.bool, device=dev)
        self.nlg = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8811)
        self.nH, self.nHc = torch.zeros(n, NM_NP, 12, device=dev), torch.zeros(n, NM_NP, dtype=torch.long, device=dev)
        self.nlk, self.nlj, self.nlclp, self.nlph = zl(), zl(), zl() - 1, zl() - 1
        self.nhsame, self.nlkB, self.nlnm, self.nlbx = zl(), zl(), zl(), zl()
        self.nlkn = torch.zeros(n, 30, dtype=torch.long, device=dev)
        self.nbrew, self.nblk, self.nhsb, self.nlp4 = (torch.zeros((), dtype=torch.long, device=dev) for _ in range(4))
        self.nrp = torch.zeros(2, dtype=torch.long, device=dev)
        self.nrlk, self.nrH = [], []
        # (must stay 0)
        self.nxhd = torch.zeros((), dtype=torch.long, device=dev)
        self.nrsay = []
        # breaches of the schedule (must stay 0)
        self.nseg, self.nsegb, self.mlog = torch.zeros(4, dtype=torch.long, device=dev), None, None
        # the body: F fatigue; nbuf the last three words heard (-1 empty, place 0 the latest); emd / emm / emf / ems
        # the running errors; vsay / vask did it speak or ask; v6ea the last step's effort; v6sk did it skip; the rest
        # is record
        self.F = torch.zeros(n, device=dev)
        self.nbuf = torch.full((n, 3), -1, dtype=torch.long, device=dev)
        self.nH = torch.zeros(n, NM_NP, V6_NF, device=dev)
        # the store of the lookup chain: tkn hue -> next hue, tkf was food seen, tkfk is that known; tkg / tkgk the
        # values found, and the cursor
        self.tkn, self.tkf, self.tkfk = (
            torch.zeros(n, 6, 6, device=dev),
            torch.zeros(n, 6, device=dev),
            torch.zeros(n, 6, dtype=torch.bool, device=dev),
        )
        self.tkg, self.tkgk = torch.zeros(n, 6, device=dev), torch.zeros(n, 6, dtype=torch.bool, device=dev)
        self.tkci, self.tkcd, self.tkct, self.tkco = (torch.zeros(n, dtype=torch.long, device=dev) for _ in range(4))
        # what the cup in front promises, and the shortfall or surplus of the last bite
        self.tka, self.tkd = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        # lookups in this trial (the cap and the fixed values are for observers)
        self.tkcn, self.tkcap, self.adfix = torch.zeros(n, dtype=torch.long, device=dev), None, None
        # has no trial begun since the last look?
        self.tklk = torch.zeros(n, dtype=torch.bool, device=dev)
        # a stream of its own for where the cursor starts
        self.tkrg = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9163)
        # (record)
        self.tkxw, self.tkxf, self.tkxl, self.tkxb = (torch.zeros((), dtype=torch.long, device=dev) for _ in range(4))
        # the box scene, a test of two links in a row: hues on the cups in the first pictures, marks in the
        # second, food on one mark; which cup then hides the food?
        self.bxgen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9131)
        p6_ = torch.rand(n, 6, generator=self.bxgen, device=dev)[self.sgpe].argsort(1)
        self.bxcup, self.bxmk = p6_[:, :3].clone(), p6_[:, 3:].clone()
        self.bxh2m = torch.full((n, 6), -1, dtype=torch.long, device=dev).scatter(1, self.bxcup, self.bxmk)
        self.bxc1, self.bxm2, self.bxc3 = self.bxcup.clone(), self.bxmk.clone(), self.bxcup.clone()
        self.bxfk, self.bxcc = (
            torch.zeros(n, dtype=torch.long, device=dev),
            torch.zeros(n, dtype=torch.long, device=dev),
        )
        self.bxp, self.bxnew = torch.zeros(n, dtype=torch.bool, device=dev), False
        self.bxn = torch.zeros(n, 3, dtype=torch.long, device=dev)
        self.emd, self.emm, self.emf, self.ems = (torch.zeros(n, device=dev) for _ in range(4))
        self.vsay, self.vask, self.v6sk = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(3))
        self.v6ea, self.v6st = torch.zeros(n, device=dev), torch.zeros(n, 4, device=dev)
        # what fatigue costs on this step
        self.v6fd = torch.zeros(n, device=dev)
        self.v6n, self.v6f = (
            torch.zeros(n, len(V6_COLS), dtype=torch.long, device=dev),
            torch.zeros(n, len(V6_FCOLS), dtype=torch.float64, device=dev),
        )
        self.v6mm = torch.tensor([float("inf"), -float("inf")] * 3, device=dev)
        self.v6q, self.v6bd = [], torch.zeros((), dtype=torch.long, device=dev)
        self.v6g = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 8661)
        self.v6log = None
        # sysl what the body speaks about (0-7, -1 silent), s2own its own last word, say_tie_gen the draws for ties;
        # the rest is record
        self.sysl, self.s2n, self.s2log = (
            torch.full((n,), -1, dtype=torch.long, device=dev),
            torch.zeros(n, len(S2N_COLS), dtype=torch.long, device=dev),
            None,
        )
        self.s2own, self.s2tie = (
            torch.full((n,), -1, dtype=torch.long, device=dev),
            torch.zeros(n, len(V1_EDGE) + 1, dtype=torch.long, device=dev),
        )
        # which places of the buffer hold the body's own words
        self.nown = torch.zeros(n, 3, dtype=torch.bool, device=dev)
        # the head for the caregiver's questions: its weights and the frame that waits for the next reward; the rest
        # is record
        self.qhw, self.qhn = (
            torch.zeros(n, 9, learner.N_A, device=dev),
            torch.zeros(n, learner.N_A, dtype=torch.long, device=dev),
        )
        self.qhx, self.qha, self.qhr, self.qho = (
            torch.zeros(n, 9, device=dev),
            torch.zeros(n, dtype=torch.long, device=dev),
            torch.zeros(n, device=dev),
            torch.zeros(n, dtype=torch.bool, device=dev),
        )
        self.qhc, self.qhs = (
            torch.zeros(n, 3, len(V1_EDGE) + 1, dtype=torch.long, device=dev),
            torch.zeros(n, 3, dtype=torch.long, device=dev),
        )
        self.say_tie_gen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9141)
        # the learned choice of a word: wtL foods and wtN tries per row and word, wtm misses in a row, wtr the words
        # waiting for their food in the two answer slots, wtcur the word said last, wtfl / wtpy judged and fed on this
        # step, wtgen the draws; wtc and wtw are record
        self.wtL, self.wtN = torch.zeros(n, 51, NM_NP, device=dev), torch.zeros(n, 51, NM_NP, device=dev)
        self.wtm = torch.zeros(n, 51, dtype=torch.long, device=dev)
        self.wtr, self.wtcur = (
            torch.full((n, 2), -1, dtype=torch.long, device=dev),
            torch.full((n,), -1, dtype=torch.long, device=dev),
        )
        self.wtfl, self.wtpy = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            torch.zeros(n, dtype=torch.bool, device=dev),
        )
        self.wtc, self.wtw = (
            torch.zeros(n, 51, 5, dtype=torch.long, device=dev),
            torch.zeros(n, 5, dtype=torch.long, device=dev),
        )
        self.wtgen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9521)
        # the head that chooses the word: wh its five weights (0 at the start), whv the values of the word chosen last,
        # whx those of the waiting words, whtd how often the caregiver told a word, whgen the draws
        self.wh, self.whv, self.whx = (
            torch.zeros(n, 5, device=dev),
            torch.zeros(n, 5, device=dev),
            torch.zeros(n, 2, 5, device=dev),
        )
        self.whtd = torch.zeros(n, 51, NM_NP, device=dev)
        self.whgen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9531)
        # cgfp the food for an answer, due next step; cgrt the credit for rest; cgw its last answer in the buffer;
        # rcpk the action a correction points to
        self.cgc, self.cgfp = (
            torch.zeros(n, len(CG_COLS), dtype=torch.long, device=dev),
            torch.zeros(n, dtype=torch.bool, device=dev),
        )
        self.cgrt, self.cgw, self.rcpk = (
            torch.zeros(n, dtype=torch.long, device=dev),
            torch.full((n,), -1, dtype=torch.long, device=dev),
            torch.full((n,), -1, dtype=torch.long, device=dev),
        )
        # (record)
        self.cgdn, self.cgdup = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            torch.zeros((), dtype=torch.long, device=dev),
        )
        # v2bp the small rewards due (a state word, a question); v2bh when each plan was last heard, v2bn how many
        # words the body has heard
        self.v2bp, self.v2bc = (
            torch.zeros(n, 2, device=dev),
            torch.zeros(n, len(V2B_COLS), dtype=torch.long, device=dev),
        )
        self.v2bh, self.v2bn = (
            torch.zeros(n, NM_NP, dtype=torch.long, device=dev),
            torch.zeros(n, dtype=torch.long, device=dev),
        )
        # the schedule: agen its draws; oact / lkk / obab the kind of this trial, of its look, and does it babble;
        # ndsc is it the description game, nclp0 and nlclp1 / nlph1 the first and second words of a pair; the rest
        # counts and checks
        self.agen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9101)
        self.oact, self.lkk, self.ndc, self.nclp0, self.nlclp1, self.nlph1 = (
            zl(),
            zl(),
            zl(),
            zl() - 1,
            zl() - 1,
            zl() - 1,
        )
        self.obab, self.ndsc = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            torch.zeros(n, dtype=torch.bool, device=dev),
        )
        self.acnt, self.alkc = (
            torch.zeros(9, dtype=torch.long, device=dev),
            torch.zeros(9, dtype=torch.long, device=dev),
        )
        self.astub, self.aseg = (
            torch.zeros(2, 9, dtype=torch.long, device=dev),
            torch.zeros(8, dtype=torch.long, device=dev),
        )
        self.dcv = torch.zeros(n, NM_NDS // 100 + 1, 3, dtype=torch.long, device=dev)
        self.dnm, self.dbx, self.ndue = zl(), zl(), zl()
        self.dcnt = torch.zeros(7, dtype=torch.long, device=dev)
        self.alog = None
        self.nmon = True
        # the caregiver's questions: c6h the two words heard in this trial or look, c6q the question, c6ax the axis
        # the caregiver names, c6as / c6aT the body's own question, c6ok was the answer right, c6gp a food due next
        # step, c6tn a turn in a look; the decks of the cups; the rest counts
        self.c6g = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9111)
        g3_ = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9112)
        # the target is a cup the body has no name for
        tg3_ = torch.nonzero(NM_ISU)[:, 0].cpu()[torch.rand(NM_Q, C6["n3"] // 18, 18, generator=g3_).argsort(-1) % 2]
        # a fixed number of every 18 has a cup it could know by name
        g3o_ = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9113)
        assert C6["n3"] % 18 == 0, "a3o: n3 is a multiple of 18"
        a16_ = NM_A16.cpu()
        pool3_ = a16_[~NM_ISH.cpu()[a16_]]
        m3o_ = int(round(A3O * 18))
        sel3_ = torch.rand(NM_Q, C6["n3"] // 18, 18, generator=g3o_).argsort(-1).argsort(-1) < m3o_
        tg3_ = torch.where(
            sel3_, pool3_[torch.randint(0, len(pool3_), (NM_Q, C6["n3"] // 18, 18), generator=g3o_)], tg3_
        )
        assert (
            len(pool3_) == 6
            and bool((sel3_.sum(-1) == m3o_).all())
            and bool((NM_ISU.cpu()[tg3_] | (tg3_[..., None] == pool3_).any(-1)).all())
        ), "a3o: the deck"
        k3_ = torch.rand(NM_Q, C6["n3"], 29, generator=g3_).argsort(-1)[..., :2]
        di3_ = k3_ + (k3_ >= tg3_.view(NM_Q, C6["n3"], 1)).long()
        # a fixed number of every 18 has one other cup with the same upper hue, so that one colour word is not enough
        assert C6["n3"] % 18 == 0, "a3s: n3 is a multiple of 18"
        g3s_, di3b_, up3s_, ar3s_ = (
            torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9114),
            di3_.clone(),
            NM_PAIRS.cpu()[:, 0],
            torch.arange(30),
        )
        tgf3_ = tg3_.reshape(NM_Q, C6["n3"])  # trial c of a quad = (c // 18, c % 18)
        tup3_ = up3s_[tgf3_]  # [Q, n3] the target's upper hue
        sel3s_ = (
            torch.rand(NM_Q, C6["n3"] // 18, 18, generator=g3s_).argsort(-1).argsort(-1) < int(round(A3S * 18))
        ).reshape(NM_Q, C6["n3"])
        # the cups that share it, and those that do not
        ok0_, ok1_ = (up3s_ == tup3_[..., None]) & (ar3s_ != tgf3_[..., None]), up3s_ != tup3_[..., None]
        d0s_ = ((torch.rand(NM_Q, C6["n3"], 30, generator=g3s_) + 1) * ok0_).argmax(-1)  # a random allowed cup
        d1s_ = ((torch.rand(NM_Q, C6["n3"], 30, generator=g3s_) + 1) * ok1_).argmax(-1)
        d1s_ = torch.where(up3s_[di3_[..., 1]] == tup3_, d1s_, di3_[..., 1])  # the second other cup must not share it
        di3_ = torch.where(sel3s_[..., None], torch.stack([d0s_, d1s_], -1), di3_)
        assert (
            bool((up3s_[di3_[..., 0]][sel3s_] == tup3_[sel3s_]).all())
            and bool((up3s_[di3_[..., 1]][sel3s_] != tup3_[sel3s_]).all())
            and bool((di3_[~sel3s_] == di3b_[~sel3s_]).all())
            and int(sel3s_.sum()) == NM_Q * (C6["n3"] // 18) * int(round(A3S * 18))
            and bool((di3_[..., 0] != tgf3_).all())
        ), "a3s: the deck"
        assert (
            (bool(NM_ISU.cpu()[tg3_].all()) or A3O > 0)
            and bool((di3_ != tg3_.view(NM_Q, C6["n3"], 1)).all())
            and bool((di3_[..., 0] != di3_[..., 1]).all())
        ), "A3b decks"
        self.C6_3TG, self.C6_3DI = tg3_.to(dev), di3_.to(dev)
        self.C6_3BR = (1 + OC_BRI * (2 * torch.rand(NM_Q, C6["n3"], 3, generator=g3_) - 1)).to(dev)
        self.c6k3, self.c6ns, self.c6j, self.c6hn = zl(), zl(), zl(), zl()
        self.c6h = torch.full((n, 2), -1, dtype=torch.long, device=dev)
        self.c6sub, self.c6q, self.c6as, self.c6aT, self.c6clp, self.c6ph = (
            zl() - 1,
            zl() - 1,
            zl() - 1,
            zl() - 1,
            zl() - 1,
            zl() - 1,
        )
        self.c6ax, self.c6ok, self.c6tn, self.c6gp = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(4))
        self.c6gv = torch.zeros(n, 6, dtype=torch.long, device=dev)
        # (record)
        self.mfnc = torch.zeros(n, 2, dtype=torch.long, device=dev)
        # (record)
        self.mfnsl, self.mfsy = (
            torch.zeros(n, 3, 8, dtype=torch.long, device=dev),
            torch.zeros(n, 8, dtype=torch.long, device=dev),
        )
        self.c6n = torch.zeros(n, len(C6_COLS), dtype=torch.long, device=dev)
        self.c6t9 = torch.zeros(4, 6, 6, 2, dtype=torch.long, device=dev)
        self.s4t = torch.zeros(n, 3, 2, 3, 5, dtype=torch.long, device=dev)  # (record)
        # (record)
        self.s4j = torch.zeros(n, 3, 3, 3, 5, dtype=torch.long, device=dev)
        # how used the caregiver is to each state word (0 fresh, toward 1 used to it)
        self.s4hab = torch.zeros(n, 4, device=dev)
        # (record)
        self.s4ec = torch.zeros(n, 2, device=dev)
        self.s4rb = []
        # the body's state before the first answer frame
        self.s4el = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        # (record)
        self.s4kc = torch.zeros(n, dtype=torch.long, device=dev)
        # (record)
        self.s4pc = torch.zeros(n, dtype=torch.long, device=dev)
        # (record)
        self.s4mlc = torch.zeros(n, 3, dtype=torch.long, device=dev)
        # (record)
        self.a3dg = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9115)
        self.a3dm, self.a3dc = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            torch.zeros(n, 2, dtype=torch.long, device=dev),
        )
        # (record)
        self.a3cc = torch.zeros(n, 2, dtype=torch.long, device=dev)
        # the action words: acwf is this such a trial, acwj the word (-1 until it is said), acwp a food due; the rest
        # counts
        self.acwf, self.acwr, self.acwj, self.acwp = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            zl() - 1,
            zl() - 1,
            zl() - 1,
        )
        self.acwn, self.acwa = (
            torch.zeros(n, 3, len(ACW_COLS), dtype=torch.long, device=dev),
            torch.zeros(n, 3, 4, 7, dtype=torch.long, device=dev),
        )
        # (record)
        self.a11mg = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9421)
        self.a11mc = torch.zeros(n, 3, dtype=torch.long, device=dev)
        # the novelty memory: patterns and how often each was seen (empty at the start)
        self.famP, self.famC = torch.zeros(n, FAM_K, 6, device=dev), torch.zeros(n, FAM_K, device=dev)
        # (set by observers only)
        self.novc = None
        # (set by observers only)
        self.a12nf = False
        # the new-pattern cups of the run: where, and their colours
        self.t2am, self.t2ac = torch.zeros(n, 3, dtype=torch.bool, device=dev), torch.zeros(n, 3, 2, 3, device=dev)
        # (record)
        self.t2an = zl()
        # how many were paid
        self.t2bs, self.t2bn, self.t2bc = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            zl(),
            torch.zeros(n, 2, dtype=torch.long, device=dev),
        )
        # the head for the novelty reward: its weights and the frame that waits
        self.nvw, self.nvn = (
            torch.zeros(n, 3, learner.N_A, device=dev),
            torch.zeros(n, learner.N_A, dtype=torch.long, device=dev),
        )
        self.nvx, self.nva, self.nvo = torch.zeros(n, 3, device=dev), zl(), torch.zeros(n, dtype=torch.bool, device=dev)
        # what the body keeps of a covered cup (nothing at the start)
        self.c4mh, self.c4ma = torch.zeros(n, 12, device=dev), zl() - 1
        self.c6td, self.c6v = torch.zeros(4, dtype=torch.long, device=dev), torch.zeros(6, dtype=torch.long, device=dev)
        # the covered-cup trials and the free stretches: a11k which swap (0 none, 1 the target's, 2 the others'), a12f
        # does the stretch have food; the rest counts, and the breaches must stay 0
        self.xgen = torch.Generator(device=dev).manual_seed(int(OPT.get("seed", 0)) + 9103)
        self.a11k, self.a12c, self.cgn, self.cpb0, self.fd0 = zl(), zl(), zl(), zl(), zl()
        self.a12f = torch.zeros(n, dtype=torch.bool, device=dev)
        self.a11n, self.a11q, self.a12n = (
            torch.zeros(n, *s_, dtype=torch.long, device=dev) for s_ in ((4, 3), (5,), (4,))
        )
        # did the last bite bring food?
        self.frat = torch.zeros(n, dtype=torch.bool, device=dev)
        self.a12a, self.a12u = (
            torch.zeros(4, 7, 7, dtype=torch.long, device=dev),
            torch.zeros(4, 7, 2, dtype=torch.long, device=dev),
        )
        # whpp praise due next step; whlt / whlh the running share of right answers; whpc record
        self.whpp, self.whlt, self.whlh, self.whpc = (
            torch.zeros(n, device=dev),
            torch.zeros(n, device=dev),
            torch.zeros(n, device=dev),
            torch.zeros(n, 4, device=dev),
        )
        # the pay due next step, and the 'how' looks by state and word said (record)
        self.pay11p, self.pay11c, self.pay11w = (
            torch.zeros(n, device=dev),
            torch.zeros(n, 6, dtype=torch.long, device=dev),
            torch.zeros(n, 4, 5, dtype=torch.long, device=dev),
        )
        # (record)
        self.a12fe, self.a12fb = (
            torch.tensor(V1_EDGE, dtype=torch.long, device=dev),
            torch.zeros(n, len(V1_EDGE) + 1, 4, dtype=torch.long, device=dev),
        )
        self.a11bad, self.a12bad, self.silv, self.nknob = (
            torch.zeros(k_, dtype=torch.long, device=dev) for k_ in (4, 3, 8, 5)
        )
        self.silb, self.sil0, self.sile = None, None, []
        self.apo, self.nopass, self.bso = None, False, None
        # the small foods for words in a free stretch
        self.l3gp, self.l3n, self.l3c = (
            torch.zeros(n, dtype=torch.bool, device=dev),
            zl(),
            torch.zeros(n, 3, dtype=torch.long, device=dev),
        )
        self.l3g = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9351)
        # the kind of the stretch (alone, caregiver near, new pattern; -1 none) and the pay due
        self.cgxk, self.cgxpm, self.cgxpk = (
            torch.full((n,), -1, dtype=torch.long, device=dev),
            torch.ones(n, device=dev),
            torch.full((n,), -1, dtype=torch.long, device=dev),
        )
        self.cgxn, self.cgxw = (
            torch.zeros(n, 3, 3, dtype=torch.long, device=dev),
            torch.zeros(n, 3, 4, dtype=torch.long, device=dev),
        )
        self.cgxs, self.cgxa, self.cgxab = torch.zeros(n, 3, 3, dtype=torch.float64, device=dev), zl(), None
        self.cgxg = torch.Generator().manual_seed(int(OPT.get("seed", 0)) + 9353)
        self.cgxcl = zl()  # (record)
        self.respawn(everyone)
        self._onew(everyone)
        self._oframe()
        self.sight = torch.full((n,), SIGHT[-1], device=dev)
        self.colour = torch.ones(n, device=dev)
        self.rok = torch.ones(n, dtype=torch.bool, device=dev)
        self.shs = torch.zeros(n, 5, device=dev)
        self.hden = torch.zeros(n, 4, device=dev)
        t = math.tan(FOV / 2)
        a = (torch.arange(32, device=dev) + 0.5) / 16 - 1
        yy, xx = torch.meshgrid(-a * t, a * t, indexing="ij")
        d = torch.stack([xx, yy, torch.ones_like(xx)], -1).view(-1, 3)
        self.ray = d / d.norm(dim=-1, keepdim=True)

    def _free(self, p, rows=None):
        """Is a point [..., n, 2] free of trees and rocks? rows: whose (default each body its own)."""
        tree, rock = (self.tree, self.rock) if rows is None else (self.tree[rows], self.rock[rows])
        dt = (p[..., None, :] - tree).norm(dim=-1).min(-1).values > R_TRUNK + BODY + 0.1
        dr = (p[..., None, :] - rock).norm(dim=-1).min(-1).values > R_ROCK + BODY + 0.1
        return dt & dr

    # TRY places are drawn at once and the first free one is taken, so the card never waits for an answer.
    def _place(self, arr, which):
        """The items chosen by which [n, K] move to a free random place; with groups one place per arena, for all its
        members."""
        G, K = self.n // GROUP, arr.shape[1]
        lead = torch.arange(0, self.n, GROUP, device=dev)
        p = 0.8 + torch.rand(TRY, K, G, 2, generator=self.gen, device=dev) * (L - 1.6)
        ok = self._free(p.view(TRY * K, G, 2), lead).view(TRY, K, G)
        pick = p.gather(0, ok.float().argmax(0)[None, ..., None].expand(1, K, G, 2))[0].transpose(0, 1)  # [G, K, 2]
        put = which.reshape(G, GROUP, K).any(1) & ok.any(0).T
        return torch.where(put[self.gi][..., None], pick[self.gi], arr)

    def respawn(self, which):
        """The bodies in `which` start anew: a free random place, energy E0, no fatigue."""
        self.energy = torch.where(which, torch.full_like(self.energy, E0), self.energy)
        self.hyd = torch.where(which, torch.full_like(self.hyd, E0), self.hyd)
        self.age = torch.where(which, torch.zeros_like(self.age), self.age)
        if hasattr(self, "v6n"):  # a new body is rested
            self.F = torch.where(which, torch.zeros_like(self.F), self.F)
        # a new body knows no places
        self.wk = torch.where(which, torch.zeros_like(self.wk), self.wk)
        self.swk = torch.where(which, torch.zeros_like(self.swk), self.swk)
        p = 1.0 + torch.rand(TRY, self.n, 2, generator=self.gen, device=dev) * (L - 2)
        ok = which & self._free(p)  # [TRY, n]
        pick = p.gather(0, ok.float().argmax(0)[None, :, None].expand(1, self.n, 2))[0]
        self.pos = torch.where(ok.any(0)[:, None], pick, self.pos)
        # the body stays at the centre
        self.pos = torch.where(which[:, None], self.ocen, self.pos)

    @torch.no_grad()
    def render(self, fr=None, lit=False):
        """What every body sees: one ray per pixel to the nearest surface, then light and fog. [n, 3, 32, 32]"""
        n, P = self.n, self.ray.shape[0]
        c, s = torch.cos(self.head), torch.sin(self.head)  # heading 0 looks along +z, forward = (sin, cos) in (x, z)
        rx, ry, rz = self.ray[:, 0], self.ray[:, 1], self.ray[:, 2]
        D = torch.stack([c[:, None] * rx + s[:, None] * rz, ry.expand(n, P), -s[:, None] * rx + c[:, None] * rz], -1)
        O = torch.stack([self.pos[:, 0], torch.full_like(self.pos[:, 0], H_EYE), self.pos[:, 1]], -1)
        INF = 1e9
        tbest = torch.full((n, P), INF, device=dev)
        up = D[..., 1:2].clamp(0, 1)
        colour = up * C("sky_top") + (1 - up) * C("sky_low")
        # ground
        tg = torch.where(D[..., 1] < -1e-4, -H_EYE / D[..., 1].clamp(max=-1e-4), torch.full_like(tbest, INF))
        hit = tg < tbest
        gx, gz = O[:, None, 0] + tg * D[..., 0], O[:, None, 2] + tg * D[..., 2]
        chk = ((gx.floor() + gz.floor()) % 2 == 0)[..., None]
        g1, g2 = C("grass"), C("grass2")
        # the neutral ground
        g1, g2 = C("grass_n"), C("grass2_n")
        colour = torch.where(hit[..., None], torch.where(chk, g1, g2), colour)
        tbest = torch.where(hit, tg, tbest)
        # walls (inside the box [0, L]^2, height 1.4)
        tx = torch.where(
            D[..., 0] > 0, (L - O[:, None, 0]) / D[..., 0].clamp(min=1e-6), -O[:, None, 0] / D[..., 0].clamp(max=-1e-6)
        )
        tz = torch.where(
            D[..., 2] > 0, (L - O[:, None, 2]) / D[..., 2].clamp(min=1e-6), -O[:, None, 2] / D[..., 2].clamp(max=-1e-6)
        )
        tw = torch.minimum(tx, tz)
        yw = H_EYE + tw * D[..., 1]
        hit = (tw < tbest) & (yw < 1.4) & (yw > 0)
        shade = torch.where(tx < tz, 0.85, 1.0)[..., None]
        colour = torch.where(hit[..., None], C("wall") * shade, colour)
        tbest = torch.where(hit, tw, tbest)
        light = torch.tensor([0.4, 0.8, -0.3], device=dev)

        def spheres(cen, rad, col):  # cen [n, K, 3]
            nonlocal colour, tbest
            oc = O[:, None] - cen
            b = torch.einsum("npd,nkd->npk", D, oc)
            cc = (oc * oc).sum(-1) - rad * rad
            disc = b * b - cc[:, None]
            t = torch.where(disc > 0, -b - disc.clamp(min=0).sqrt(), torch.full_like(b, INF))
            t = torch.where(t > 1e-3, t, torch.full_like(t, INF))
            tk, k = t.min(-1)
            if col.dim() == 3 and col.shape[1] > 1:  # one colour per item [n, K, 3]
                col = col.gather(1, k[..., None].expand(-1, -1, 3))
            hit = tk < tbest
            p = O[:, None] + tk[..., None].clamp(max=1e3) * D
            nrm = (p - torch.gather(cen, 1, k[..., None].expand(-1, -1, 3))) / rad
            lam = 0.55 + 0.45 * (nrm @ light).clamp(min=0)
            colour = torch.where(hit[..., None], col * lam[..., None], colour)
            tbest = torch.where(hit, tk, tbest)

        # upright, base on the ground, cen [n, K, 2]; bands [n, 1, 3 (lower, upper, rim), 3]: the colour goes by the
        # height of the hit
        def cylinders(cen, rad, height, col, bands=None):
            nonlocal colour, tbest
            ox, oz = O[:, None, None, 0] - cen[:, None, :, 0], O[:, None, None, 2] - cen[:, None, :, 1]
            dx, dz = D[..., 0:1], D[..., 2:3]
            a = (dx * dx + dz * dz).clamp(min=1e-8)
            b = dx * ox + dz * oz
            cc = ox * ox + oz * oz - rad * rad
            disc = b * b - a * cc
            t = torch.where(disc > 0, (-b - disc.clamp(min=0).sqrt()) / a, torch.full_like(b, INF))
            y = H_EYE + t * D[..., 1:2]
            t = torch.where((t > 1e-3) & (y > 0) & (y < height), t, torch.full_like(t, INF))
            tk = t.min(-1).values
            # lower band below NM_SPLIT, upper band below NM_RIM, the rim above (height of the hit point)
            if bands is not None:
                yk = (H_EYE + tk.clamp(max=1e3) * D[..., 1])[..., None]
                col = torch.where(
                    yk < NM_SPLIT, bands[:, :, 0], torch.where(yk < NM_RIM, bands[:, :, 1], bands[:, :, 2])
                )
            hit = tk < tbest
            colour = torch.where(hit[..., None], col, colour)
            tbest = torch.where(hit, tk, tbest)

        z0 = lambda p, y: torch.stack([p[..., 0], torch.full_like(p[..., 0], y), p[..., 1]], -1)  # noqa: E731
        cylinders(self.tree, R_TRUNK, TRUNK_H, C("trunk"))
        spheres(z0(self.tree, CROWN_Y), R_CROWN, C("crown"))
        spheres(z0(self.rock, 0.25), R_ROCK, C("rock"))
        # the three cups (a lifted cup stands far away, behind the walls)
        rc_, hc_ = (OP_RC, OP_HC)  # (tests only)
        # one colour and brightness per cup (cup k stands on slot k), one call each so the nearest wins
        cc3_ = OC_T[self.occ] * self.ocb[..., None]
        # a cup in a look shows its two hues and a grey rim; any other cup has one colour
        bd_ = cc3_[:, :, None, :].expand(-1, -1, 3, -1)
        hb_ = NM_HUES[NM_PAIRS[self.nref]] * self.nrb[..., None, None]  # [n, 3, 2 (upper, lower), 3]
        if self.novc is not None:  # (observers) the new cups' colours, by their brightness
            hb_ = torch.where(self.novc[0][..., None, None], self.novc[1] * self.nrb[..., None, None], hb_)
        # the run's new-pattern cups, by their brightness
        hb_ = torch.where(self.t2am[..., None, None], self.t2ac * self.nrb[..., None, None], hb_)
        lb_ = torch.stack([hb_[:, :, 1], hb_[:, :, 0], NM_GREY * self.nrb[..., None].expand(-1, -1, 3)], 2)
        # a covered cup shows grey bands
        lb_ = torch.where(self._ncov()[:, None, None, None], (NM_GREY * self.nrb[..., None, None]).expand_as(lb_), lb_)
        lkm_ = self.lk >= 0
        # a name trial shows its cups on every frame
        lkm_ = lkm_ | self.nmtr
        # so does the trial in which the body says what to take
        lkm_ = lkm_ | (self.oact == 5) | (self.oact == K_A12)  # and a free stretch
        # the box scene
        lb_, lkm_ = self._bx_bands(lb_, lkm_)
        bd_ = torch.where(lkm_[:, None, None, None], lb_, bd_)
        for k_ in range(3):
            cylinders(self.ocp[:, k_ : k_ + 1], rc_, hc_, cc3_[:, k_ : k_ + 1], bands=bd_[:, k_ : k_ + 1])
        # the grey ball that stands for the caregiver sitting near
        if self.apo is None and self.bso is None and int(self.nt87) < T_SILH:
            cm_ = (self.cgxk == 1) & (self.oact == K_A12)
            mk_ = self.ocen + (OP_R + 0.5) * torch.stack([torch.sin(self.oh0), torch.cos(self.oh0)], -1)
            cen_ = torch.stack([mk_[:, 0], torch.full_like(mk_[:, 0], 1.54), mk_[:, 1]], -1)
            spheres(
                torch.where(cm_[:, None], cen_, torch.full_like(cen_, 1e6))[:, None],
                0.2,
                torch.full((3,), 0.9, device=dev),
            )
        fr = self.fruit if fr is None else fr
        # the small fruit: on its cup while it is shown, hidden under it later; a blind body never sees it
        sh8_, nt8_ = self._bx_show()
        fv_ = torch.where((self.oblind & ~sh8_)[:, None, None], torch.full_like(fr, 1e6), fr)
        fy_ = torch.where(((self._ophase() == 0) & ~self.oblind & ~nt8_) | sh8_, hc_ + OP_RF, OP_RF)[:, None].expand(
            -1, fr.shape[1]
        )
        if state.TPV is not None:  # the bodies with two kinds of fruit get theirs below, with its colour and size
            tpm_ = state.TPV[0][:, None, None]
            tpc_ = torch.stack([fv_[..., 0], fy_ - OP_RF + state.TPV[2][:, None], fv_[..., 1]], -1)
            fv_ = torch.where(tpm_, torch.full_like(fv_, 1e6), fv_)
        spheres(torch.stack([fv_[..., 0], fy_, fv_[..., 1]], -1), OP_RF, C("fruit"))
        if state.TPV is not None:  # one sphere per body, each with its own radius; other bodies' pixels stay
            cen_ = torch.where(tpm_, tpc_, torch.full_like(tpc_, 1e6))[:, 0]
            oc_ = O - cen_
            b_ = (D * oc_[:, None]).sum(-1)
            disc_ = b_ * b_ - ((oc_ * oc_).sum(-1) - state.TPV[2] * state.TPV[2])[:, None]
            t_ = torch.where(disc_ > 0, -b_ - disc_.clamp(min=0).sqrt(), torch.full_like(b_, INF))
            t_ = torch.where(t_ > 1e-3, t_, torch.full_like(t_, INF))
            hit_ = t_ < tbest
            lam_ = 0.55 + 0.45 * (
                ((O[:, None] + t_[..., None].clamp(max=1e3) * D - cen_[:, None]) / state.TPV[2][:, None, None]) @ light
            ).clamp(min=0)
            colour = torch.where(hit_[..., None], state.TPV[1][:, None, :] * lam_[..., None], colour)
            tbest = torch.where(hit_, t_, tbest)
        # the farther, the more fog
        f = (tbest / self.sight[:, None].clamp(min=1e-3)).clamp(0, 1) ** 1.5
        f = torch.where(self.sight[:, None] <= 0, torch.ones_like(f), f)
        colour = colour * (1 - f[..., None]) + C("fog") * f[..., None]
        if not lit:  # lit: the view as if there were light
            # darkness: nothing seen
            colour = torch.where((self.dark > 0)[:, None, None], torch.tensor([0.04, 0.04, 0.07], device=dev), colour)
        img = colour.view(n, 32, 32, 3).permute(0, 3, 1, 2)
        grey = img.mean(1, keepdim=True)
        return grey + self.colour[:, None, None, None] * (img - grey)

    draw = render

    def _onsw(self):
        """_onsw0's answer, kept for the step."""
        if not torch.compiler.is_compiling():
            return _keep(_KEPT.d, "onsw", (self.otk,), None, self._onsw0)
        return self._onsw0()

    def _onsw0(self):
        """[n] swaps in the trial."""
        return (self.otk == 1).long() + (self.otk == 2).long() + 2 * (self.otk == 3).long()

    @torch.compiler.disable
    def _bx_kinds(self, which, kt6_, kl6_, bb6_, r6_, ua6_):
        """The test trial right after a box scene has no look and no babbling; a share of the looks becomes a box
        scene."""
        f8_ = which & self.bxp & (r6_ < 6)
        # (record)
        self.tkxb = self.tkxb + (which & self.bxp & (r6_ >= 6)).sum()
        kt6_, kl6_, bb6_ = torch.where(f8_, K_BXT, kt6_), torch.where(f8_, 0, kl6_), bb6_ & ~f8_
        self.bxp = self.bxp & ~which
        if BXS > 0:
            kl6_ = torch.where((r6_ >= 3) & (r6_ <= 5) & (ua6_[:, 1] < BXS) & (kt6_ != K_BXT), LK_BX, kl6_)
        return kt6_, kl6_, bb6_

    @torch.compiler.disable
    def _bx_sp(self, sp, kt6_):
        """The test trial of a box scene: no swap, the food under the cup at the end of the chain."""
        m8_ = (kt6_ == K_BXT)[:, None]
        z8_ = torch.zeros_like(sp[:, 0])
        return torch.where(
            m8_, torch.stack([z8_, sp[:, 1], self.bxcc.to(sp.dtype), sp[:, 3], sp[:, 4], sp[:, 5], z8_, z8_], -1), sp
        )

    @torch.compiler.disable
    def _bx_food(self, fr, cup, ar):
        """In the second pictures of a box scene the food sits on its cup."""
        f8_ = (self.lkk == LK_BX) & (self.lk >= 0) & (self.lk % 2 == 1)
        fr = fr.clone()
        fr[:, 0] = torch.where(f8_[:, None], cup[ar, self.bxfk], fr[:, 0])
        return fr

    @torch.compiler.disable
    def _bx_start(self, stl_):
        """A box scene starts like a look, with the head on the middle cup."""
        q8_ = stl_ & (self.lkk == LK_BX)
        if bool(q8_.any()):
            self._bxlook(q8_)
        self.nhd, self.lk = torch.where(q8_, 1, self.nhd), torch.where(q8_, 0, self.lk)
        return stl_ & ~q8_

    @torch.compiler.disable
    def _bx_count(self, end, cor, eat):
        """The test trials that end now: [trials, first bite right, bites]."""
        b8_ = (end & (self.oact == K_BXT) & (self.ocur < 0)).long()
        self.bxn = self.bxn + torch.stack([b8_, b8_ * cor.long(), b8_ * eat.long()], -1)

    @torch.compiler.disable
    def _bx_bands(self, lb_, lkm_):
        """The bands of the box scene: (lower hue or grey, upper hue, grey rim) x the cup's brightness."""
        bxl_, bxt_ = (self.lkk == LK_BX) & (self.lk >= 0), (self.oact == K_BXT) & (self.lk < 0)
        odd_ = (self.lk % 2 == 1)[:, None]
        up8_ = torch.where(bxl_[:, None], torch.where(odd_, self.bxm2, self.bxc1), self.bxc3)
        lo8_ = torch.where(bxl_[:, None] & ~odd_, self.bxh2m.gather(1, self.bxc1), torch.full_like(up8_, -1))
        gr8_ = (NM_GREY * self.nrb[..., None]).expand(-1, -1, 3)
        lb8_ = torch.stack(
            [
                torch.where((lo8_ >= 0)[..., None], NM_HUES[lo8_.clamp(min=0)] * self.nrb[..., None], gr8_),
                NM_HUES[up8_] * self.nrb[..., None],
                gr8_,
            ],
            2,
        )
        return torch.where((bxl_ | bxt_)[:, None, None, None], lb8_, lb_), lkm_ | bxl_ | bxt_

    @torch.compiler.disable
    def _bx_show(self):
        """(who sees the food of the box scene, who must not see it)."""
        return (self.lkk == LK_BX) & (self.lk >= 0) & (self.lk % 2 == 1), (self.oact == K_BXT) & (self.lk < 0)

    def _bxlook(self, m):
        """Draws a box scene for the bodies m. The first pictures show a hue with a mark below it, the second ones
        the marks with food on one of them; the test then asks for the hue whose mark had the food."""
        u = torch.rand(self.n, 16, generator=self.bxgen, device=dev)[self.sgpe]
        if self.bxnew:
            p6 = u[:, :6].argsort(1)
            h2m = torch.full((self.n, 6), -1, dtype=torch.long, device=dev).scatter(1, p6[:, :3], p6[:, 3:])
            self.bxcup, self.bxmk = (
                torch.where(m[:, None], p6[:, :3], self.bxcup),
                torch.where(m[:, None], p6[:, 3:], self.bxmk),
            )
            self.bxh2m = torch.where(m[:, None], h2m, self.bxh2m)
        c1, m2, c3 = (
            self.bxcup.gather(1, u[:, 6:9].argsort(1)),
            self.bxmk.gather(1, u[:, 9:12].argsort(1)),
            self.bxcup.gather(1, u[:, 13:16].argsort(1)),
        )
        fm = self.bxmk.gather(1, (u[:, 12:13] * 3).long().clamp(max=2))[:, 0]  # the mark that holds the food
        fk, cc = (m2 == fm[:, None]).long().argmax(1), (self.bxh2m.gather(1, c3) == fm[:, None]).long().argmax(1)
        self.bxc1, self.bxm2, self.bxc3 = (
            torch.where(m[:, None], v_, w_) for v_, w_ in ((c1, self.bxc1), (m2, self.bxm2), (c3, self.bxc3))
        )
        self.bxfk, self.bxcc, self.bxp = torch.where(m, fk, self.bxfk), torch.where(m, cc, self.bxcc), self.bxp | m

    def _ncov(self):
        """[n] are the cups covered now?"""
        return (self.a11k > 0) & (self.otc >= OP_PRES) & ((self.lk < 0) | (self.lkk == LK_A11Q))

    @torch.compiler.disable
    def _t2_cups(self, b, c, lf):
        """A free stretch starts for the bodies b (c the quad's count): some stretches show one cup in a pattern the
        body has never seen. Late in the run, in the silence, a fixed number of stretches is the test of learning
        from novelty."""
        if self.scfz or self.apo is not None or self.bso is not None:
            return
        rp, nt = b % NM_Q, int(self.nt87)
        hues = nov_hues()
        if nt < T_SIL:
            on = lf & (c % T2A == T2A - 1)
            if bool(on.any()):
                bo, ro, ko = b[on], rp[on], c[on] // T2A
                slot = (ko + ro) % 3
                pr = torch.tensor(T2_LIFE_PAIRS, device=dev)[(ko + 5 * ro) % len(T2_LIFE_PAIRS)]
                msk = torch.nn.functional.one_hot(slot, 3).bool()
                col = torch.stack([hues[pr[:, 0]], hues[pr[:, 1]]], 1)[:, None].expand(-1, 3, -1, -1)
                self.t2am[bo], self.t2ac[bo] = msk, torch.where(msk[..., None, None], col, torch.zeros_like(col))
                self.t2an[bo] += 1

    def _bso_put(self):
        """(observers) holds energy and fatigue at a value."""
        if self.bso["energy"] is not None:
            self.energy = (
                torch.as_tensor(self.bso["energy"], dtype=self.energy.dtype, device=dev).expand(self.n).clone()
            )
        if self.bso["F"] is not None:
            self.F = torch.as_tensor(self.bso["F"], dtype=self.F.dtype, device=dev).expand(self.n).clone()

    def _ophase(self):
        """_ophase0's answer, kept for the step."""
        if not torch.compiler.is_compiling():
            return _keep(_KEPT.d, "ophase", (self.otc, self.otk, self.otd, self.oact), None, self._ophase0)
        return self._ophase0()

    def _ophase0(self):
        """[n] the phase of the frame shown now: 0 the fruit is shown, 1 swap, 2 wait, 3 choice window, 4 between
        trials."""
        e1 = OP_PRES + 4 * self._onsw()
        e2, c = e1 + self.otd, self.otc
        ph_ = torch.where(
            c < OP_PRES, 0, torch.where(c < e1, 1, torch.where(c < e2, 2, torch.where(c < e2 + OP_WIN, 3, 4)))
        )
        # a free stretch is one long window, then one frame between trials
        ph_ = torch.where(self.oact == K_A12, torch.where(c < A12_LEN - 1, 3, 4), ph_)
        return ph_

    @torch.compiler.disable
    def _acw_new(self, which, kt6_, r6_, pm6_):
        """Some trials become action-word trials: the caregiver will say what to do."""
        on_ = which & (kt6_ == 1) & ~pm6_
        if not (bool(self.nmon) and 3 <= r6_ <= 5 and self.apo is None and self.bso is None):
            on_ = torch.zeros_like(on_)
        self.acwf = torch.where(which, on_, self.acwf)
        self.acwr = torch.where(which, torch.where(on_, torch.full_like(self.acwr, r6_), -1), self.acwr)
        self.acwj = torch.where(which, -1, self.acwj)

    @_sp5_disable
    def _onew(self, which):
        """A new trial for the bodies in which. The kind comes from the schedule, the scene from the decks; all four
        bodies of a quad get the same. Every draw is made for every body at every call, so the streams do not depend
        on who starts."""
        # the kind is drawn first; after a covered-cup trial comes its question
        ua6_ = torch.rand(self.n, 4, generator=self.agen, device=dev)[self.sgpe]
        kt6_, kl6_, bb6_, kt06_, kl06_, r6_ = v1_draw(self.nt87, ua6_)
        xu6_ = torch.rand(self.n, 3, generator=self.xgen, device=dev)[self.sgpe]
        if self.apo is not None:
            if self.apo[0] is not None:
                kt6_ = torch.as_tensor(self.apo[0], device=dev).long().expand(self.n).clone()
            if self.apo[1] is not None:
                kl6_ = torch.as_tensor(self.apo[1], device=dev).long().expand(self.n).clone()
        kt6_, kl6_, bb6_ = self._bx_kinds(which, kt6_, kl6_, bb6_, r6_, ua6_)  # the test trial of a box scene
        kl6_ = torch.where((kt6_ == K_A11) & (ua6_[:, 3] < A11_QP), LK_A11Q, kl6_)
        k11_ = 1 + (xu6_[:, 0] >= 0.5).long()
        u8_ = torch.rand(self.n, 8, generator=self.tgen, device=dev)
        sp = op_draw(u8_)
        # the spec of the quad's first body
        sp = sp[self.sgpe]
        # a covered-cup trial has one swap
        m11_ = (kt6_ == K_A11) & bool(self.nmon)
        sp = torch.where(m11_[:, None], op_draw(u8_, kind=k11_)[self.sgpe], sp)
        sp = self._bx_sp(sp, kt6_)  # the spec of the box test
        if self.ospec is not None:
            M = self.ospec.shape[1]
            has = self.oqi < M
            q = self.ospec[torch.arange(self.n, device=dev), self.oqi.clamp(max=M - 1)]
            sp = torch.where((which & has)[:, None], q, sp)
            self.ocur = torch.where(which, torch.where(has, self.oqi, -1), self.ocur)
            self.oqi = self.oqi + (which & has).long()
        new = [
            torch.where(which, sp[:, i], v)
            for i, v in enumerate((self.otk, self.otd, self.ota, self.otp1, self.otp2, self.otin, self.otfl, self.otnc))
        ]
        self.otk, self.otd, self.ota, self.otp1, self.otp2, self.otin, self.otfl, self.otnc = new
        self.ocs = torch.where(which[:, None], torch.arange(3, device=dev), self.ocs)
        self.ofc = torch.where(which, self.ota, self.ofc)
        self.otc = torch.where(which, 0, self.otc)
        # a new trial, nothing eaten yet, its look not done
        self.odone = self.odone & ~which
        self.nlkd = self.nlkd & ~which
        # the colours of the new trial
        arn = torch.arange(self.n, device=dev)
        uc = torch.rand(self.n, 8, generator=self.cgen, device=dev)  # the same number of draws at every call
        # those of the quad's first body
        uc = uc[self.sgpe]
        ip = OC_ALLOW[self.ota, (uc[:, 0] * 4).long().clamp(max=3)]  # the order must differ from the one held out
        lay, bri = OC_PERM[ip], 1 + OC_BRI * (2 * uc[:, 1:4] - 1)
        self.occ, self.ocb = torch.where(which[:, None], lay, self.occ), torch.where(which[:, None], bri, self.ocb)
        lf = (which & (self.ocur < 0)).float()  # run trials only
        tcol = self.occ[arn, self.ota]
        self.lho = self.lho + ((lf > 0) & (tcol == self.ota)).sum()
        self.ocn[0] += lf.sum()
        self.ocn[2:5].index_add_(0, tcol, lf)
        self.ocn[5:8].index_add_(0, self.ota, lf)
        self.ocn[8:17].index_add_(0, tcol * 3 + self.ota, lf)
        # the fruit's slot after the swaps, may the body see it, the heard word
        fs = self.ota
        fs = torch.where(self.otk >= 1, op_swap1(fs, self.otp1), fs)
        fs = torch.where(self.otk == 3, op_swap1(fs, self.otp2), fs)
        self.ofs = fs
        sga = torch.arange(self.n, device=dev)
        # a listener does not see the fruit but hears the colour of its cup; a speaker sees it and hears nothing
        url_ = torch.rand(self.n, generator=self.sgrg, device=dev)
        rl = url_ < OC_LISTEN  # n draws at every call
        if self.nmon:  # the share of listeners once names have begun
            rl = url_ < NM_LS
        # the role of the quad's first body
        rl = rl[self.sgpe]
        # the schedule decides the role
        if self.nmon:
            rl = V1_LISTEN_T[kt6_]
        wd_ = self.occ[sga, fs]
        # a listener's trial after NMT0 is a name trial: no colour word is heard in it
        nm87_ = V1_NAMETR_T[kt6_] & torch.full_like(rl, bool(self.nmon))
        if self.npo is not None:
            rl, nm87_ = rl | (which & (self.ocur >= 0)), nm87_ | (which & (self.ocur >= 0))
        # (tests have no schedule)
        pm6_ = which & (self.ocur >= 0)
        if not self.nmon:
            kt6_, kl6_, bb6_ = torch.where(rl, 0, 1), torch.zeros_like(kl6_), torch.zeros_like(bb6_)
        if self.npo is not None:
            kt6_, kl6_ = torch.where(pm6_, 3, kt6_), torch.where(pm6_, 0, kl6_)
        assert bool((rl == V1_LISTEN_T[kt6_])[which].all()) and bool((nm87_ == V1_NAMETR_T[kt6_])[which].all()), (
            "role / kind"
        )
        self.oact, self.lkk, self.obab = (
            torch.where(which, v_, w_) for v_, w_ in ((kt6_, self.oact), (kl6_, self.lkk), (bb6_, self.obab))
        )
        # is it an action-word trial?
        self._acw_new(which, kt6_, r6_, pm6_)
        self.ndsc = torch.where(which, ((kt6_ == 4) | ((kt6_ == K_A11) & (xu6_[:, 1] < A11_PW))) & ~pm6_, self.ndsc)
        self.a11k = torch.where(
            which, torch.where((kt6_ == K_A11) & ~pm6_ & torch.full_like(pm6_, bool(self.nmon)), k11_, 0), self.a11k
        )
        self.a12f = torch.where(which, (kt6_ == K_A12) & (xu6_[:, 2] < A12_PF), self.a12f)
        if self.a12nf:  # (observers) a stretch without food
            self.a12f = self.a12f & ~which
        lf6_ = (which & (self.ocur < 0)).long() * int(bool(self.nmon))  # the run's trials only
        self.acnt.index_add_(0, kt6_, lf6_)
        self.alkc.index_add_(0, kl6_, lf6_)
        self.astub[0].index_add_(0, kt06_, lf6_ * (V1_STR_T[kt06_] != kt06_).long())
        self.astub[1].index_add_(0, kl06_, lf6_ * (V1_SLK_T[kl06_] != kl06_).long())
        st12_ = which & (kt6_ == K_A12)
        # the last stretch is over
        self.cgxk = torch.where(which, -1, self.cgxk)
        # and its new cups are gone
        self.t2am = self.t2am & ~which[:, None]
        if bool(st12_.any()):  # the three cups of a free stretch
            b12_ = torch.nonzero(st12_)[:, 0]
            c12_, lf12_ = self.a12c[b12_], self.ocur[b12_] < 0
            assert int(c12_.max()) < self.A12_BRI.shape[1], "more A12 stretches than the deck holds"
            rp12_ = b12_ % NM_Q
            self.nref[b12_] = self.A12_DECK[rp12_, c12_ // 10].gather(
                1, 3 * (c12_ % 10)[:, None] + torch.arange(3, device=dev)
            )
            self.nrb[b12_] = self.A12_BRI[rp12_, c12_]
            # the run's new-pattern cups
            self._t2_cups(b12_, c12_, lf12_)
            self.a12c[b12_] = c12_ + lf12_.long()
            # the kind of the stretch, by the quad's count
            k12_ = torch.where(lf12_, torch.where(c12_ % CGX == CGX - 1, 2, torch.where(c12_ % CGX == 1, 1, 0)), -1)
            self.cgxk[b12_] = k12_
            if int(self.nt87) < T_SILH:
                lfb_, kb_ = b12_[lf12_], k12_[lf12_]
                self.cgxs[lfb_, kb_, 0] += 1
                self.cgxs[lfb_, kb_, 1] += self.energy[lfb_].double()
                self.cgxs[lfb_, kb_, 2] += self.F[lfb_].double()
            self.a12n[b12_, 0] += lf12_.long()
            self.a12n[b12_, 1] += (lf12_ & self.a12f[b12_]).long()
        # this age has no such kind
        self.aseg[5] += (lf6_ * ((V1_TR_T[r6_, kt06_] == 0) | (V1_LK_T[r6_, kl06_] == 0)).long()).sum()
        wd_ = torch.where(nm87_, -1, wd_)
        self.oblind = torch.where(which, rl, self.oblind)
        self.sgh = torch.where(which, torch.where(rl, wd_, -1), self.sgh)
        self.ocn[1] += (which & (self.ocur < 0) & rl).sum()
        # the clip of the heard word: voices 0-4 and repeats 0-5 in the run, the rest is held out for tests
        us_ = torch.rand(self.n, 2, generator=self.sgsg, device=dev)
        # that of the quad's first body
        us_ = us_[self.sgpe]
        sd_ = (wd_ * 13 + (us_[:, 0] * SC_NVTR).long().clamp(max=SC_NVTR - 1)) * 8 + (us_[:, 1] * 6).long().clamp(max=5)
        self.sgs = torch.where(which, torch.where(rl, sd_, -1), self.sgs)
        # a colour word reaches a listener
        self.cgn += (which & (self.ocur < 0) & rl & ~nm87_).long()
        self.sple = self.sple + (which & (self.ocur < 0) & rl & ~SC_ISTR[sd_.clamp(0, 311)]).sum()  # (record)
        # a name trial has no colour word
        self.sgs = torch.where(which & nm87_, -1, self.sgs)
        # the cups, the clip and the name of a name trial
        self._onew87(which, nm87_)
        # the cups of the trial in which the body says what to take
        self._onew3b(which)

    def _onew87(self, which, nm87_):
        """The name trials among the starting ones (nm87_): the fruit's cup and the two others from the decks, their
        brightness, the clip and the name the caregiver will say. In a description trial the caregiver says the two
        colours instead."""
        u2 = torch.rand(self.n, 2, generator=self.ntg, device=dev)[self.sgpe]
        us = torch.rand(self.n, generator=self.nsg, device=dev)[self.sgpe]
        self.nmtr = torch.where(which, nm87_, self.nmtr)
        # a body whose new trial is no name trial holds no clip any more
        self.nclp = torch.where(which & self.plwf & ~nm87_, -1, self.nclp)
        self.plwf = self.plwf & ~(which & ~nm87_)
        self.nph = torch.where(which, -1, self.nph)
        # the words heard last are forgotten at the start of a name trial
        self.nbuf = torch.where(which[:, None], -1, self.nbuf)
        st = which & nm87_
        if not bool(st.any()):
            return
        a3 = torch.arange(3, device=dev)
        b = torch.nonzero(st)[:, 0]
        lf = self.ocur[b] < 0
        ds = self.ndsc[b]  # the description game
        c = torch.where(lf, torch.where(ds, self.ndc[b], self.nlc[b]), 0)
        assert int(c.max()) < NM_NTR, "more name trials than the decks hold (nlc < 1920)"
        assert int(torch.where(ds, c, 0).max()) < NM_NDS, "more description trials than the deck holds"
        rp, fs, arm = b % NM_Q, self.ofs[b], b // NM_Q
        # a row of this deck holds 18 trials
        kk_ = 16
        tgt, dist, bri = self.NM_TDECK[rp, c // kk_, c % kk_], self.NM_DIST[rp, c], self.NM_BRI[rp, c]
        # a description trial takes the description decks
        cd_ = c.clamp(max=NM_NDS - 1)
        tgt = torch.where(ds, self.NM_DDECK[rp, cd_ // 18, cd_ % 18], tgt)
        dist, bri = (
            torch.where(ds[:, None], self.NM_DDIST[rp, cd_], dist),
            torch.where(ds[:, None], self.NM_DBRI[rp, cd_], bri),
        )
        fsp_ = torch.where(self.a11k[b] > 0, self.ota[b], fs)  # the target of a covered-cup trial moves with the swap
        ref = torch.where(
            a3[None] == fsp_[:, None],
            tgt[:, None],
            dist.gather(1, (a3[None] - (a3[None] > fsp_[:, None]).long()).clamp(0, 1)),
        )
        j = (self.nj[b] + 1 + (u2[b, 0] * 49).long().clamp(max=48)) % 50
        nml, nms = NM_PERM[tgt], NM_NAMES[(us[b] * 30).long().clamp(max=29)]
        clp = torch.where((arm == 1) | bool(NM_SHUF), nms, nml)
        clp = torch.where((arm == 2) | bool(NM_SIL), -1, clp)
        # in a trial for food every arm hears the right name; the arms differ in the looks only
        clp = torch.where(torch.full_like(lf, bool(NM_SIL)), -1, nml)
        clp0 = torch.full_like(clp, -1)
        # two colour words, the upper band first
        ds6_ = ds & ~torch.full_like(ds, bool(NM_SIL))
        clp0, clp = (
            torch.where(ds6_, NM_HUEW[NM_PAIRS[tgt, 0]], clp0),
            torch.where(ds6_, NM_HUEW[NM_PAIRS[tgt, 1]], torch.where(ds, -1, clp)),
        )
        if self.npo is not None:  # (tests bring their own scene)
            q = self.ocur[b].clamp(min=0)
            ref, bri = (
                torch.where(lf[:, None], ref, self.npo[0][b, q]),
                torch.where(lf[:, None], bri, self.npo[1][b, q]),
            )
            tgt, clp = torch.where(lf, tgt, ref.gather(1, fs[:, None])[:, 0]), torch.where(lf, clp, -1)
        # some name trials say where the fruit is instead
        clp = plw_trial(self, b, lf, ds, fs, c, arm, clp)
        self.nref[b], self.nrb[b], self.ntgt[b], self.nclp[b] = ref, bri, tgt, clp
        self.nj[b] = torch.where(lf, j, self.nj[b])
        self.nlc[b] = self.nlc[b] + (lf & ~ds).long()
        self.nclp0[b] = torch.where(lf, clp0, -1)
        self.ndc[b] = self.ndc[b] + (lf & ds).long()
        self.dcnt[6] += (lf & ds & self.NM_DFLIPU[rp, c.clamp(max=NM_NDS - 1)]).sum()
        self.aseg[0] += (lf & ds & NM_ISH[ref].any(1)).sum()  # a held-out cup
        # (must stay 0)
        self.aseg[1] += (
            lf & ds & ((clp[:, None] == NM_NAMES[None]).any(1) | (clp0[:, None] == NM_NAMES[None]).any(1))
        ).sum()
        self.nsame[b] += (lf & (arm == 1) & (nms == nml) & (NAME == 2)).long()
        self.nbrew += (lf & ~ds & (NM_ISB[ref].any(1) | (clp[:, None] == NM_BNAMES[None]).any(1))).sum()

    def _onew3b(self, which):
        """The trials in which the body will say which cup to take: the target on the fruit's slot and two others,
        from the decks. No name is said."""
        self.c6h = torch.where(which[:, None], -1, self.c6h)
        self.c6ns = torch.where(which, 0, self.c6ns)
        st = which & (self.oact == 5) & (self.ocur < 0)
        # one draw per call, whoever starts
        dm_ = st & (torch.rand(self.n, generator=self.a3dg).to(dev) < A3D)
        self.a3dm = torch.where(which, dm_, self.a3dm)
        self.a3dc[:, 0] += dm_.long()
        if not bool(st.any()):
            return
        b = torch.nonzero(st)[:, 0]
        assert bool((self.otk[b] == 0).all()) and not bool(self.oblind[b].any()), (
            "an A3b trial is a seeing body's trial without a swap"
        )
        c = self.c6k3[b]
        assert int(c.max()) < C6["n3"], "more A3b trials than the deck holds"
        rp, fs, a3 = b % NM_Q, self.ofs[b], torch.arange(3, device=dev)
        tgt, dist, bri = self.C6_3TG[rp, c // 18, c % 18], self.C6_3DI[rp, c], self.C6_3BR[rp, c]
        ref = torch.where(
            a3[None] == fs[:, None],
            tgt[:, None],
            dist.gather(1, (a3[None] - (a3[None] > fs[:, None]).long()).clamp(0, 1)),
        )
        self.nref[b], self.nrb[b], self.ntgt[b], self.nclp[b] = ref, bri, tgt, torch.full_like(tgt, -1)
        self.c6k3[b] = c + 1

    def _oframe(self):
        """What the frame shown now looks like. A swap moves two cups along arcs and exchanges their slots on its
        last step; the fruit sits under its cup. (flip and nocue are used by tests.)"""
        n, ar, a3 = self.n, torch.arange(self.n, device=dev), torch.arange(3, device=dev)
        ph, c = self._ophase(), self.otc
        self.ofc = torch.where((c == OP_PRES) & (self.otfl > 0), (self.ofc + self.otfl) % 3, self.ofc)
        i = (c - OP_PRES).clamp(min=0)
        k2 = i >= 4
        pr = torch.where(k2, self.otp2, self.otp1)
        inw = torch.where(k2, self.otin // 2, self.otin % 2) == 1
        s0, s1 = OP_PAIR[pr, 0], OP_PAIR[pr, 1]
        # the cups on the slots of the pair
        c0, c1 = (self.ocs == s0[:, None]).long().argmax(1), (self.ocs == s1[:, None]).long().argmax(1)
        sw = ph == 1
        done = sw & (i % 4 == 3)
        m0, m1 = a3 == c0[:, None], a3 == c1[:, None]
        self.ocs = torch.where(done[:, None] & m0, s1[:, None], torch.where(done[:, None] & m1, s0[:, None], self.ocs))
        mv = (sw & ~done)[:, None]
        s = ((i % 4) + 1).float() / 4
        bump = 0.3 * torch.sin(math.pi * s)
        r0, r1 = torch.where(inw, OP_R - bump, OP_R + bump), torch.where(inw, OP_R + bump, OP_R - bump)
        dth = ((s1 - s0).float() * TURN * s)[:, None]
        th = self.oh0[:, None] + (self.ocs.float() - 1) * TURN
        th = torch.where(mv & m0, th + dth, torch.where(mv & m1, th - dth, th))
        rad = torch.where(mv & m0, r0[:, None], torch.where(mv & m1, r1[:, None], torch.full((n, 3), OP_R, device=dev)))
        cup = self.ocen[:, None] + rad[..., None] * torch.stack([torch.sin(th), torch.cos(th)], -1)
        lm = (ph == 0) & (self.otnc == 0)
        # a blind body gets no sight of the fruit
        lm = lm & ~self.oblind
        # no cup is lifted, since that would hide its colour; who may see the fruit sees it on the cup
        lm = torch.zeros_like(lm)
        lift = lm[:, None] & (a3 == self.ofc[:, None])
        self.ocp = torch.where(lift[..., None], 50.0, cup)
        fr = torch.full_like(self.fruit, 1e4)
        fr[:, 0] = torch.where((ph == 4)[:, None], 1e4, cup[ar, self.ofc])
        # a stretch without food has none
        fr[:, 0] = torch.where(((self.oact == K_A12) & ~self.a12f)[:, None], 1e4, fr[:, 0])
        # the box scene's second pictures
        fr = self._bx_food(fr, cup, ar)
        self.fruit, self.poison = fr, torch.full_like(self.poison, 1e4)
        self.head = torch.where(ph == 3, self.head, self.oh0)
        # in a look the head turns to slot nhd
        self.head = torch.where(self.lk >= 0, self.oh0 + (self.nhd - 1).float() * TURN, self.head)
        # the caregiver points: the head turns to the fruit's cup
        self.head = torch.where(
            (self.oact == 5) & (ph == 0) & (self.lk < 0), self.oh0 + (self.ofs - 1).float() * TURN, self.head
        )

    def _opost(self, a, owin, ate):
        """The end of a step on the turntable: the first bite in the window decides the trial, no bite is a miss; the
        clock advances, looks begin and end, new trials start, and the next frame is set."""
        ar = torch.arange(self.n, device=dev)
        e3 = OP_PRES + 4 * self._onsw() + self.otd + OP_WIN
        # a free stretch ends with its window
        e3 = torch.where(self.oact == K_A12, A12_LEN - 1, e3)
        eat = owin & (a == 3)
        # did the last bite bring food? Without a bite the answer stays
        self.frat = torch.where(eat, ate, self.frat)
        end = eat | (owin & (self.otc == e3 - 1))
        # a body that has eaten is held until the window closes
        end = eat | (owin & (self.otc == e3 - 1) & ~self.odone)
        # a skip ends the trial without a bite
        end = end | self.v6sk
        cor = eat & ate
        rel = op_rel(self)
        sl = torch.where(eat & (rel.abs() <= 1), rel + 1, -1)
        m = (end & (self.rok & (self.oact != K_A12))).float()  # a free stretch is no trial
        di = (torch.log2(self.otd.float()).round().long() - 1).clamp(0, 3)
        self.ost.index_add_(0, self.otk * 4 + di, torch.stack([m, m * eat.float(), m * cor.float()], -1))
        hit = m * (sl >= 0).float()
        self.ocho[ar, sl.clamp(min=0)] += hit
        self.ocor[ar, sl.clamp(min=0)] += hit * cor.float()
        self._bx_count(end, cor, eat)
        if self.ores is not None:
            q = self.ocur.clamp(min=0)
            row = torch.stack([eat.float(), cor.float(), sl.float(), self.ostep.expand(self.n)], -1)
            self.ores[ar, q] = torch.where((end & (self.ocur >= 0))[:, None], row, self.ores[ar, q])
        # the name trials that end now: eaten, right, the learning curve
        ne_ = end & self.nmtr & (self.ocur < 0)
        # covered-cup trials and free stretches count apart
        e11_ = ne_ & (self.a11k > 0)
        ne_ = ne_ & (self.a11k == 0)
        self.a11n[ar, (self.a11k - 1).clamp(min=0) * 2 + self.ndsc.long()] += torch.stack(
            [e11_, e11_ & eat, e11_ & cor], -1
        ).long()
        e12_ = end & (self.oact == K_A12) & (self.ocur < 0)
        self.a12n[:, 2] += (e12_ & cor).long()
        self.a12n[:, 3] += (e12_ & eat).long()
        # (record)
        fbn_ = e12_ & self.t2am.any(1)
        fbc_ = torch.where(
            sl >= 0, 1 - self.t2am.gather(1, sl.clamp(min=0)[:, None])[:, 0].long(), torch.where(eat, 2, 3)
        )
        self.a12fb = (
            self.a12fb
            + torch.nn.functional.one_hot((self.a12fe <= self.nt87).sum() * 4 + fbc_, 4 * self.a12fb.shape[1]).view_as(
                self.a12fb
            )
            * fbn_.long()[:, None, None]
        )
        # the description game has its own curve
        de_ = ne_ & self.ndsc
        ne_ = ne_ & ~self.ndsc
        self.dcv[ar, (self.ndc - 1).clamp(min=0) // 100] += torch.stack([de_, de_ & cor, de_ & eat], -1).long()
        cn_ = (self.nlc - 1).clamp(min=0)
        self.neat, self.ncor = self.neat + (ne_ & eat).long(), self.ncor + (ne_ & cor).long()
        self.ncv[ar, cn_ // 100] += torch.stack([ne_, ne_ & cor, ne_ & eat], -1).long()
        if self.nrtr is not None:
            sb_ = self.nrsb
            rr_ = torch.stack(
                [torch.full_like(sl[sb_], self.nt87), self.ntgt[sb_], self.nph[sb_], sl[sb_], cor[sb_].long()], -1
            ).to(self.nrtr.dtype)
            ki_ = torch.arange(len(sb_), device=dev)
            self.nrtr[ki_, cn_[sb_]] = torch.where(ne_[sb_][:, None], rr_, self.nrtr[ki_, cn_[sb_]])
        # a bite does not move the clock: the quad stays in step
        otc0_ = self.otc
        self.otc = torch.where(eat, e3, self.otc + 1)
        self.otc = torch.where(self.lk >= 0, otc0_, otc0_ + 1)  # the clock stands still during a look
        self.odone = self.odone | eat
        # the window stays shut for a body that skipped or ate
        self.odone = self.odone | self.v6sk
        rdy = self.otc >= e3 + OP_ITI
        # one look after each trial, then the next trial
        rdy0_ = rdy
        adv_ = self.lk >= 0
        self.lk = torch.where(adv_, self.lk + 1, self.lk)
        lkend_ = adv_ & (self.lk == V1_LKN_T[self.lkk])
        self.lk = torch.where(lkend_, -1, self.lk)
        self.nhd = torch.where(lkend_, 1, self.nhd)
        self.nlkd = self.nlkd | lkend_
        # not while a test runs
        on_ = torch.full_like(rdy0_, bool(self.nmon) and (self.npo is None))
        # unless the schedule says none
        on_ = on_ & (self.lkk > 0)
        stl_ = rdy0_ & (self.lk < 0) & ~self.nlkd & on_
        new_ = (rdy0_ & (self.lk < 0) & ~stl_ & (self.nlkd | ~on_)) | lkend_
        rdy = rdy0_ & (self.lk < 0) & ~self.nlkd & ~lkend_  # the trial ends now
        # the question about a covered cup keeps its cups
        q11_ = stl_ & (self.lkk == LK_A11Q)
        self.nhd, self.lk = torch.where(q11_, 1, self.nhd), torch.where(q11_, 0, self.lk)
        self.nbuf = torch.where(q11_[:, None], -1, self.nbuf)
        stl_ = stl_ & ~q11_
        stl_ = self._bx_start(stl_)  # a box scene starts
        if bool(stl_.any()):  # a look starts: the next three cups of the deck, the head on the middle one
            b_ = torch.nonzero(stl_)[:, 0]
            # looks have decks and counts of their own
            lct_, ldk_, lbr_, lcap_ = (self.nlk, self.NM_LDECK, self.NM_LBRI, NM_NLOOK88)
            c_ = lct_[b_]
            assert int(c_.max()) < lcap_, "more looks than the deck holds (nlc < 600; W88: nlk < 1920)"
            rp_ = b_ % NM_Q
            self.nref[b_] = ldk_[rp_, c_ // 10].gather(1, 3 * (c_ % 10)[:, None] + torch.arange(3, device=dev))
            self.nrb[b_] = lbr_[rp_, c_]
            self.nhd[b_], self.lk[b_], lct_[b_] = 1, 0, c_ + 1
            # the words heard last are forgotten
            self.nbuf[b_] = -1
        # how the trial ended
        self.olc, self.ole = torch.where(end, cor, self.olc), torch.where(end, eat, self.ole)
        # the trial that finishes now (_onew rebinds ofs and oblind, no copy needed)
        self.sgfin, self.spfs, self.spbl = rdy, self.ofs, self.oblind
        # its word and its delay (the new trial makes new tensors, these stay)
        self.spsh, self.spdl = self.sgh, self.otd
        # its clip
        self.spss = self.sgs
        # the colour of its cup
        self.spfc = self.occ[ar, self.ofs]
        # the next trial starts after the look
        rdy = new_
        self._onew(rdy)
        self._oframe()
        self.ostep = self.ostep + 1

    def step(self, a):
        """One step of the world. a [n]: 0 forward, 1 left, 2 right, 3 eat, 4 skip, 5 ask, 6 speak -> (reward [n],
        died [n], ate fruit [n], ate poison [n])."""
        # outside the choice window the world holds the body
        owin = self._ophase() == 3
        a6r = a  # (the chosen action is kept as it was)
        a = torch.where(owin & (a != 0), a, torch.full_like(a, 4))
        # a body that has eaten in this window cannot bite again
        a = torch.where(self.odone, torch.full_like(a, 4), a)
        # what the action costs
        a = v6_act(self, a6r, a, owin)
        self.head = (self.head + TURN * ((a == 1).float() - (a == 2).float())) % (2 * math.pi)
        fwd = torch.stack([torch.sin(self.head), torch.cos(self.head)], -1)
        new = self.pos + STEP * fwd * (a == 0).float()[:, None] * 1.0
        ok = self._free(new) & (new > BODY).all(-1) & (new < L - BODY).all(-1)
        self.pos = torch.where(ok[:, None], new, self.pos)
        eat = a == 3
        k, dmin = {}, {}
        for name, arr in (("fruit", self.fruit), ("poison", self.poison)):
            v = arr - self.pos[:, None]
            dist = v.norm(dim=-1)
            front = (v * fwd[:, None]).sum(-1) > dist * math.cos(BITE)
            cand = torch.where((dist < REACH) & front, dist, torch.full_like(dist, 1e9))
            dmin[name], k[name] = cand.min(1)
        # one bite: the nearer item
        ate_f = eat & (dmin["fruit"] < 1e9) & (dmin["fruit"] <= dmin["poison"])
        ate_p = eat & (dmin["poison"] < 1e9) & ~ate_f
        for name, flag in (("fruit", ate_f),) + (("poison", ate_p),):
            arr = getattr(self, name)
            setattr(
                self,
                name,
                self._place(arr, flag[:, None] & (torch.arange(arr.shape[1], device=dev) == k[name][:, None])),
            )
        self.ate = ate_f
        gain = ate_f.float() - ate_p.float()
        self.age = self.age + 1
        dm = (self.age > CARE).float()  # a body still cared for loses less energy
        # care ends by the run's step, not by the body's age
        dm = torch.full_like(self.energy, float(self.nt87 > V6["care"]))
        oc = ORG_COST * (state.ORG.sum(1) - 0) if state.ORG is not None else 0
        dr_ = V6["lam"] * self.energy  # energy drains in proportion to what is there
        e_raw = self.energy - dr_ * dm - oc * dm + FOOD * gain
        self.energy = e_raw.clamp(max=E_MAX)
        # the effort costs energy too
        e_raw = e_raw - self.v6ea
        self.energy = e_raw.clamp(max=E_MAX)
        self.v6f[:, 0] += ((dr_ + oc) * dm).double()
        self.v6f[:, 1] += self.v6ea.double()
        self.v6f[:, 2] += (FOOD * gain).double()
        self.v6f[:, 4] += (e_raw - self.energy).double()
        self.drank = torch.zeros_like(eat)
        self.wp = torch.where(self.drank[:, None], self.pos, self.wp)
        self.wk = torch.maximum(self.wk, self.drank.float())
        died = (self.energy <= 0) | (self.hyd <= 0)
        self.tdeaths = self.tdeaths + (self.hyd <= 0).float()
        self.tdeaths_all = self.tdeaths_all + (self.hyd <= 0).float()
        # a new body starts at E0
        self.v6f[:, 5] += torch.where(died, E0 - self.energy, torch.zeros_like(self.energy)).double()
        self.v6n[:, 14] += died.long()
        self.respawn(died)
        # score the window, advance the trial clock, set the next frame
        self._opost(a, owin, ate_f)
        if self.bso is not None:  # (observers may hold the body's state)
            self._bso_put()
        return gain - died.float(), died, ate_f, ate_p


@torch.no_grad()
def develop(world, senses, steps, gen):
    """Before the run: each body walks and looks about at random, and the means and spreads of what it sees set the
    scale of its senses. No reward, no labels."""
    us, cs, ms = [], [], []
    for _ in range(steps):
        world.step(torch.randint(0, 3, (world.n,), generator=gen, device=dev))  # walk and look, no eating
        us.append(senses.raw(world))
        if senses.img is not None:
            cs.append(senses.ctx_raw())
            ms.append(senses.mouth_raw())
    u = torch.stack(us)
    senses.mu, senses.sd = u.mean(0), u.std(0).clamp(min=1e-3)
    if cs:  # the scale of the context sense
        c = torch.stack(cs)
        senses.cmu, senses.csd = c.mean(0), c.std(0).clamp(min=1e-3)
        m = torch.stack(ms)
        senses.mmu, senses.msd = m.mean(0), m.std(0).clamp(min=1e-3)
    world.energy.fill_(E0)
