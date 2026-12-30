"""The options of the run, the constants and tables made from them, and the sound banks: everything that is fixed
before the first step. Nothing here learns or moves."""

import functools
import hashlib as _hb
import hashlib as _hl
import hashlib as _hm
import hashlib as _hv1
import json
import math
import os as _os_sp5
import torch

from . import learner, options
from .options import OPT, dev

LRNORM_ = learner.LRNORM

# The options this text is cut to: every branch that needs another value is gone, so a run with another value would
# not be the run its command line says.
# fmt: off
_FOLDED = dict(
    cut={
        'a11mix': '0.3', 'a12fb': '1', 'a3c': '1', 'a3d': '0.5', 'a3o': '0.5', 'a3p': '0.25', 'a3q': '0.25',
        'a3s': '0.5', 'acw': '1', 'acwo': '1', 'babble': '1', 'beta': '0.05', 'bgene': '0', 'bil': '2', 'bite': '10',
        'bsm': '4.0', 'c2av': '1', 'c2hg': '1', 'c2hp': '1', 'c2hr': '1', 'c2la': '1', 'c2lt': '1', 'c2ow': '1',
        'c2sm': '1', 'c2smk': '50', 'c4mf': '1', 'care': '4000', 'cga3': '3', 'cgans': '1', 'cgask': '0.05',
        'cgras': '1', 'cgrec': '1', 'cgst': '1', 'cgsw': '0.07', 'cgx': '4', 'cgxcap': '1', 'cgxu': ('2.0', '2'),
        'co': '1', 'dark': '0', 'dclip': '1', 'direct': '1', 'dlam': '0.8', 'drain': '0.004', 'eps': '0.2',
        'evo': '1', 'exhc': '1', 'fastvis': '1', 'fdr': '1.0', 'fruit': '1', 'frx': '0.25', 'fsg': '2.5',
        'fsp': '0.9', 'fspa': '2', 'gamma': '0.9', 'group': '1', 'hz': '2', 'in_scale': '0.5', 'intero': '1',
        'k1b': (None, '0'), 'kctd': '1', 'kin': '0', 'l3s': '3', 'l3sx': '1', 'lam': '0.2', 'leak': '0.9',
        'lineage': '2001', 'lrnorm': '9.4', 'mand': '1', 'mfn': '1', 'mortal': '0', 'mutoff': '1', 'name': '6',
        'nm': '8', 'nmg': '10', 'nmrec': '1', 'noise': '0.25', 'nr': '16', 'nvh': '1', 'ocol': '1', 'ohold': '1',
        'op': '1', 'opat': '0', 'opv': '1', 'orand': '0', 'org': 'kc', 'orgcost': '0.0001',
        'orgset': 'co:0.5,intero:0.5,replay:0.5,lorg:1', 'oshow': '1', 'pay11': '0.5/-0.1/-0.1/-0.5', 'plrow': '2',
        'plw': '0.5', 'plwh': '1', 'poison': '1', 'probe': '0', 'q9h': '0.4', 'qhd': '1', 'rcn': '64', 'rcnq': '1',
        'rcp': '0.011911744717508554', 'rebirth': '1', 'replay': '200', 'revp': '0', 'rpk': '1', 'rsk': '0',
        'rskf': '0.35', 's2cb': '1', 's4dg': '4.0', 's4el': '1', 's4first': '1', 's4hab': '1', 's4j': '1',
        's4k': '0.5', 's4ml': '0.1', 's4mm': '10.0', 's4mmf': '1', 's4nf': '1', 's4pc': '1', 's4rec': '1',
        'say2': '1', 'say2c': '1', 'say2o': '1', 'scat': '1', 'scg': '1.0', 'sel': '1', 'sig': '1', 'sigcur': '0',
        'sigcx': '1', 'sige': '0.1', 'sigf': 'col', 'sigg': '4', 'sigl': '0.5', 'sigmode': 'tAB', 'signl': '1',
        'sigp': '0', 'sigpo': '0', 'sigpr': '0', 'spb': '1', 'spd': ('1', None), 'stb': '4.0', 'stbo': '1',
        'stbx': '1', 'stq': '1', 't2a': '4', 't2b': '1', 't2bb': '0.3', 't2fam': '1.0', 't2nf': '1', 't2nov': '1',
        'tdg': '5.14', 'tdr': '1', 'teach': '0.5', 'thad': '1', 'thd': '1', 'thdl': '1', 'thg': '4.0', 'thk': '1',
        'tile': '4', 'tkct': '1', 'tkr': '1', 'tkw': '1', 'top': '0.25', 'tp': '1', 'tpbal': '1', 'tpenv': '1',
        'tpinn': '1', 'trk': '1', 'trkg': '32', 'v6ca': '0.002', 'v6cs': '0.005', 'v6ema': '0.02', 'v6emf': '0.1',
        'v6emg': '1.0', 'v6emsl': '0.01', 'v6fk': '1.0', 'v6fl': '0.0085', 'v6food': '0.25', 'v6fq': '0.0',
        'v6fr': '0.01', 'v6fs': '0.03', 'v6ft': '0.02', 'v6lam': '0.006', 'v6rd0': '0.5', 'v6rd1': '1.5',
        'v6re': '1.0', 'v6ri': '0.05', 'v6sb': '0.1', 'v6u8q': '1', 'water': '0', 'whead': '1', 'win': '250',
        'wtab': '1', 'wtf': '1', 'zinit': '1',
    },
    free=[
        'ans20', 'bbbank', 'bbsha', 'bxs', 'ckpt', 'ckptdir', 'compile', 'day', 'dev', 'evs', 'gen', 'gpu', 'mandt0',
        'nmbank', 'nmsha', 'nmt0', 'rsave', 'rsdir', 'scbank', 'scsha', 'seed', 'steps', 'stop', 't2gt', 'tag',
        'v6care', 'vrec', 'vrecb', 'vrecdir', 'vrecimg', 'vstamp',
    ],
)
# fmt: on
_wrong = [
    key for key, val in _FOLDED["cut"].items() if OPT.get(key) not in (val if isinstance(val, tuple) else (val,))
] + [key for key in OPT if key not in _FOLDED["cut"] and key not in _FOLDED["free"]]
if _wrong:
    raise SystemExit(f"this text is cut to one set of options; not as given: {_wrong}")
# evs: the edges of the run's first ages and the lengths of the last two; the start of the calls, of the names and
# the end of care follow from them. evq: one gene value per quad.
EVS_RAW, EVQ_RAW = OPT.get("evs"), OPT.get("evq")
EVS_EDGE = None
if EVS_RAW:
    _evs = [int(v_) for v_ in EVS_RAW.split(":")]
    assert len(_evs) == 6 and 1 <= _evs[0] < _evs[1] < _evs[2] < _evs[3] and min(_evs[4:]) >= 1, (
        "evo evs: e0:e1:e2:e3:n4:n5 (ascending edges 0-3 from 1, then the steps of rows 4 and 5)"
    )
    EVS_EDGE = (_evs[0], _evs[1], _evs[2], _evs[3], _evs[3] + _evs[4], _evs[3] + _evs[4] + _evs[5])
    assert int(OPT.get("steps", 60000)) >= EVS_EDGE[5] + 56, (
        "evo evs: steps >= edge 5 + 56 (the silence: T_SILH + A12_LEN) and name=6"
    )
    OPT["mandt0"], OPT["nmt0"], OPT["v6care"] = str(EVS_EDGE[0]), str(EVS_EDGE[1]), str(EVS_EDGE[0])


# which small results are kept within a step (environment variable CREATURE_CACHE); the values are the same with and
# without


def _sp5_env():
    """The switch letters from the environment: absent = "bc", "none" or "0" = none."""
    v_ = _os_sp5.environ.get("CREATURE_CACHE", "bc")
    return "" if v_.strip().lower() in ("none", "0") else v_


SP5 = _sp5_env()  # written into every checkpoint and checked when it is read
# spd=1: the same values with fewer calls. While a function is being compiled the plain lines run.
SPD = int(OPT.get("spd", 1))
_sp5_disable = lambda f_: f_
L, H_EYE, FOV = 12.0, 0.6, math.radians(90)
N_FRUIT, N_POISON, N_TREE, N_ROCK = int(OPT.get("fruit", 6)), int(OPT.get("poison", 6)), 6, 5
TRY = 20  # places tried for a new item or body
R_ITEM, R_TRUNK, R_CROWN, R_ROCK, TRUNK_H, CROWN_Y = 0.25, 0.22, 0.9, 0.55, 1.6, 2.1
STEP, TURN, REACH, BODY = 0.35, math.pi / 8, 0.9, 0.25
# a bite takes the nearest item within REACH and within BITE of straight ahead
BITE = math.radians(float(OPT.get("bite", 45)))
FOOD, DRAIN, E0, E_MAX = 0.25, float(OPT.get("drain", 0.004)), 1.0, 1.5  # energy used per step
# evo=1: every body has fixed numbers of its own (genes), the strengths of its organs. In this run they are fixed at the
# start and nothing is selected.
CARE = int(OPT.get("care", 0))  # for the first CARE steps energy does not drain
# the strength of each organ times the organ's units enters the choice of action
RPRIO = int(OPT.get("rprio", 0))  # the night's replay: 0 draws scenes evenly
EVO, GEN, SEL, ORG_COST = (
    int(OPT.get("evo", 0)),
    int(OPT.get("gen", 4000)),
    int(OPT.get("sel", 1)),
    float(OPT.get("orgcost", 0.0005)),
)
SIGHT = (0.0, 2.5, 4.0, 6.5, 10.0)  # how far a body sees, by the size of its eye
COL = dict(
    sky_top=(0.35, 0.55, 0.85),
    sky_low=(0.75, 0.85, 0.95),
    grass=(0.30, 0.55, 0.22),
    grass2=(0.26, 0.48, 0.19),
    wall=(0.45, 0.40, 0.35),
    trunk=(0.40, 0.26, 0.14),
    crown=(0.12, 0.38, 0.12),
    rock=(0.50, 0.50, 0.52),
    fruit=(0.85, 0.15, 0.10),
    poison=(0.15, 0.25, 0.70),
    fog=(0.62, 0.66, 0.70),
    body=(0.92, 0.90, 0.85),
    grass_r=(0.62, 0.55, 0.22),
    grass2_r=(0.55, 0.48, 0.19),
    pred=(0.30, 0.05, 0.35),
    fence=(0.62, 0.50, 0.33),
    # neutral ground = midpoint of grass and grass_r
    unripe=(0.95, 0.80, 0.15),
    grass_n=(0.46, 0.55, 0.22),
    grass2_n=(0.405, 0.48, 0.19),
)
GAMMA_W = float(OPT.get("gamma", 0.95))
# gene: strength of the hunger sense (energy as 8 population-coded units read by Q; 0 = none)
GI = float(OPT.get("intero", 0))
GCO = float(OPT.get("co", 0))  # the strength of the red-green sense of the present view
TASTEF, CXM = OPT.get("tastef", "x"), int(OPT.get("cxm", 1024))  # what the taste sense reads
# the units of the context sense
NBIN = 8
GHID = float(OPT.get("hid", 0))  # how strongly the organs also enter the hidden units (0 = Q only)
# the extra organ: a fixed sparse random code of picture and senses (org=kc)
SPERM, SMASK = None, None
KC_N, KC_K, KC_SEED, R_TCARD = int(OPT.get("kcn", 1024)), 0.05, 4242, 0.15  # (chosen once, before the runs)
KC_ON = max(1, int(KC_N * KC_K))  # 51 of the units are on
NAMES = ["co", "pi", "intero", "replay"] + ["lorg"]  # the genes, in this order
NG = len(NAMES)
GROUP = int(OPT.get("group", 1))  # bodies that share an arena; 1 = each alone
RIPEN, BRUISE = int(OPT.get("ripen", 0)), int(OPT.get("bruise", 10))
LADDER = [int(x) for x in OPT.get("ladder", "").split(",") if x]
learner.EPS = float(OPT.get("eps", learner.EPS))  # the share of tries
learner.LAM = float(OPT.get("lam", learner.LAM))  # how much of a choice's trace is left after a step
LORG = NAMES.index("lorg")
wkc_make = lambda: torch.randn(64, KC_N, generator=torch.Generator(device=dev).manual_seed(KC_SEED), device=dev) / 8
WKC = wkc_make()
# kctd: the sparse code also reads the change of the picture's trace
WKCT = torch.randn(64, KC_N, generator=torch.Generator(device=dev).manual_seed(KC_SEED + 1), device=dev) / 8
# kcmt: and two slower traces. bil: the products of two traces enter Q as well.
BIL, BILK, BILG = int(OPT.get("bil", 0)), int(OPT.get("bilk", 16)), float(OPT.get("bilg", 1))
WBP = torch.randn(64, BILK, generator=torch.Generator(device=dev).manual_seed(KC_SEED + 3), device=dev) / 8
BIL_N = BILK * 192
OPERM = None
# distance of the slots, radius and height of a cup (higher than the eye), radius of the fruit
OP_R, OP_RC, OP_HC, OP_RF = 0.8, 0.14, 0.7, 0.09
# steps the fruit is shown, steps of the choice window, steps between trials (a swap takes 4)
OP_PRES, OP_WIN, OP_ITI = 2, 4, 1
# shares of trials without a swap, with a swap of the fruit's cup, of the others; the delays
OP_KP, OP_D = (0.4, 0.7, 0.9), (2, 4, 8, 16)
# no swaps in the ordinary trials; the draws are made all the same
OP_KP = (1.0, 1.0, 1.0)
# sig=1: some bodies see where the fruit is, some do not and hear a word instead
SIGK, SIGM, SIGX = int(OPT.get("sigk", 4)), OPT.get("sigmode", "tA"), int(OPT.get("sigx", 0))
# learning rate of the calls, share of tries, weight of the listener's success
SIGL, SIGE, SIGPW = float(OPT.get("sigl", 0.05)), float(OPT.get("sige", 0.2)), float(OPT.get("sigp", 1))
SIGNL, SIGF = int(OPT.get("signl", 0)), OPT.get("sigf", "h")  # the call head learns by a normalised step
# how loud a heard word is: without a gain one unit among hundreds would hardly move Q
SIGG = float(OPT.get("sigg", 1))
# three cup colours in a new order and brightness in every trial; the pairs (colour c on slot c) are held out of the
# run for tests
SIGCX, LSHUF, LPREP = int(OPT.get("sigcx", 0)), int(OPT.get("lshuf", 0)), int(OPT.get("lprep", 12))
OPSHAPE = False  # (tests only)
# purple, teal and sand: chosen so that no cup looks red like the fruit
OC_RGB = ((0.30, 0.05, 0.35), (0.10, 0.60, 0.60), (0.55, 0.60, 0.30))
# and so that the three are far apart as colours
OC_BRI, OC_LISTEN = 0.15, 0.7  # brightness varies by 15% per cup; the share of listeners
OC_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))  # slot -> colour
OC_PERM = torch.tensor(OC_PERMS, device=dev)
# [3, 4] the orders whose colour on the target slot is not the held-out one
OC_ALLOW = torch.tensor([[i for i, p in enumerate(OC_PERMS) if p[fs_] != fs_] for fs_ in range(3)], device=dev)
# [3, 2] the held-out ones
OC_HELD = torch.tensor([[i for i, p in enumerate(OC_PERMS) if p[fs_] == fs_] for fs_ in range(3)], device=dev)
# [2] the orders with no colour on its own slot
OC_CYC = torch.tensor([i for i, p in enumerate(OC_PERMS) if all(p[k_] != k_ for k_ in range(3))], device=dev)
# the three patches of the view, the rows where the fruit appears, the least red that counts
FOV_C, FOV_R, ATT_R, ATT_EPS = ((7, 11), (14, 18), (21, 25)), (22, 29), (9, 14), 1.0
CXW = {0: 0, 1: 6, 2: 9, 3: 64}.get(SIGCX, -1)  # the width of what a word is multiplied with
SGX = CXW * SIGK
# scat=1: the body hears sounds, not labels: four units per body sort the clips of the bank by their sound alone
SCAT, SCG, SCFRZ0 = int(OPT.get("scat", 0)), float(OPT.get("scg", 1.0)), int(OPT.get("scfrz0", 0))
SCBANK, SCSHA = OPT.get("scbank"), OPT.get("scsha")
assert SCBANK, "scat needs op=1 sig=1 ocol=1 sigmode=tAB sigcx=1 sigk=4 and scbank"
# babble=1: in the first part of the run the body says random syllables and learns how its own voice sounds
BABBLE, BBBANK, BBSHA = int(OPT.get("babble", 0)), OPT.get("bbbank"), OPT.get("bbsha")
BB_NP, BB_NVB, BB_NR, BB_T, BB_B = 36, 4, 4, 8, 20
BB_D = BB_T * BB_B
assert BBBANK, "babble needs scat=1 and bbbank"
# mand=1: from MAND_T0 on it calls for food by saying a plan; what the caregiver was heard to say gives the first
# guess (imitation), and being understood teaches the rest
MAND = int(OPT.get("mand", 0))
MAND_T0 = int(OPT.get("mandt0", int(OPT.get("steps", 60000)) // 2))
MAND_ALPHA, MAND_EPS, MAND_PRIOR = (
    float(OPT.get("manda", 0.3)),
    float(OPT.get("mande", 0.2)),
    float(OPT.get("mandp", 0.5)),
)
assert 1 <= MAND_T0 < int(OPT.get("steps", 60000)), "mand values"
# name: the caregiver names two-coloured cups. The population is 256 quads; body i, i + 256, i + 512 and i + 768 see
# the same scenes and differ only in what the caregiver says.
NAME = int(OPT.get("name", 0))
NMBANK, NMSHA = OPT.get("nmbank"), OPT.get("nmsha")
NM_T0 = int(OPT.get("nmt0", 1000))
NM_ALPHA, NM_ASD, NM_DELTA, NM_TAU = (
    float(OPT.get("nma", 0.3)),
    float(OPT.get("nmasd", 0.5)),
    float(OPT.get("nmd", 0.002)),
    float(OPT.get("nmtau", 0.5)),
)
NM_SHUF, NM_SIL, NM_OUT = int(OPT.get("nmshuf", 0)), int(OPT.get("nmsil", 0)), int(OPT.get("nmout", 1))
# name=6: the whole run: 14 actions, a buffer of the last three words, fatigue, costs of moving and speaking, food
# from the caregiver, a schedule by age
V6_DEF = dict(
    care=9360,
    ca=0.002,
    cs=0.01,
    fk=1.0,
    ft=0.02,
    fs=0.03,
    fr=0.01,
    fl=0.0,
    fq=0.0,
    food=0.25,
    rd0=0.5,
    rd1=1.5,
    re=1.0,
    ema=0.02,
    emf=0.1,
    emsl=0.01,
    emg=1.0,
    ri=0.05,
    sb=0.1,
    u8q=1,
    lam=0.006,
)  # recovery from fatigue; the energy drain in proportion to the energy
V6 = {k_: type(v_)(OPT.get("v6" + k_, v_)) for k_, v_ in V6_DEF.items()}
V6LOG = int(OPT.get("v6log", 0))
# counters [n, 17]
V6_COLS = (
    "act0",
    "act1",
    "act2",
    "act3",
    "act4",
    "act5",
    "act6",
    "acc123",
    "skip",
    "ask",
    "say",
    "drop_exh",
    "drop_frame",
    "fed",
    "deaths",
    "exh_steps",
    "ask_rec",
)
# the energy ledger [n, 7]: end = start - drain - effort + eaten + fed - cut off at the top + restart
V6_FCOLS = ("drain", "e_act", "eat", "fed", "clamp", "rebirth", "reward")
V6_NF = 31  # what the memory of names keeps: hues 12, place 3, hunger 8, fatigue 8
assert all(k_ in ["v6" + j_ for j_ in V6_DEF] + ["v6log"] for k_ in OPT if k_.startswith("v6")), (
    "name=6: unknown v6 option"
)
assert V6["care"] >= 0, "name=6: v6 values"
assert GEN > int(OPT.get("steps", 60000)), (
    "name=6 needs no rew option, intero > 0, no water, gen > steps (one generation: no second brain, no teacher)"
)
learner.N_A = 7  # the brain reads this when it is called
# in a name trial the caregiver says the name of the fruit's cup, and nothing else tells where the fruit is
NM_G, NM_LS, NM_REC = float(OPT.get("nmg", 10)), float(OPT.get("nmls", OC_LISTEN)), int(OPT.get("nmrec", 0))
NM_PT = tuple(int(v_) for v_ in str(OPT.get("nmpt", "")).split(",") if v_)
# how strong the band colours are: at this strength no cup looks red like the fruit
NM_NX, NM_NTR, NM_PM, NM_AMP87 = 864, 1920, 60, 0.21
# after each trial the caregiver points at a cup and names it; that is where the memory of names learns
NM_IN, NM_NLOOK88 = str(OPT.get("nmin", "c")), 1920
NM_NX, NM_NTR, NM_PM = 36, 1926, 54
# one block per place of the buffer, then the recalled place, hunger and fatigue
NM_NX = 108 + 57 * V6["u8q"]
# thk=1: the lookup chain (see body.think_step); thd how many links it follows, thg its gain
THK, THD, THG = int(OPT.get("thk", 0)), int(OPT.get("thd", 1)), float(OPT.get("thg", 1.0))
TK_COL, TK_GREY = 0.1, 0.03  # a band has a hue above TK_COL and is grey below TK_GREY
# the inputs for the expected worth and the shortfall; the share of looks that become box scenes
THAD, BXS = int(OPT.get("thad", 1)), float(OPT.get("bxs", 0.0))
assert 0 <= BXS <= 1, "thad / bxs"
# tkw: the store of the lookup chain is cleared at the start of a trial, except right after a look; tkr: the cursor
# starts at a random patch
assert THD in (-1, 0, 1), "dev t1: thk / thd / thg"
NM_NX = NM_NX + 6
# say2=1: speaking is eight actions, one for each thing to speak about: the name, the upper colour, the lower colour,
# the place, and two words each for hunger and fatigue. The reflex finds the word, Q chooses what to speak about.
SAY2 = int(OPT.get("say2", 0))
SAY_CMIN = 1  # a state word must have been heard this often
assert isinstance(SAY_CMIN, int), "SAY_CMIN"
# the two state words of an axis are fixed: hungry / full, tired / fresh
learner.N_A = 14  # 0-5 as before, 6-13 speak
# cgans=1: the caregiver answers what a body says: food or rest for a true state word, the corrected word after a
# wrong one. rcp: how strongly a correction pulls the body's next choice
CGANS, CGREC, RCP = int(OPT.get("cgans", 0)), int(OPT.get("cgrec", 0)), float(OPT.get("rcp", 0))
# the caregiver gives food only to a body that is hungry, and rest only to one that is tired; a false word brings no
# gain
CGST = int(OPT.get("cgst", 0))
# plw: the share of name trials in which the caregiver says the place instead of the name
PLW, PLROW, PLWH = float(OPT.get("plw", 0)), int(OPT.get("plrow", 3)), int(OPT.get("plwh", 0))
PLW_COLS = ("trial", "said", "off_drop", "right", "w42", "w43", "w44")
# stb: hunger and fatigue are sensed more strongly on the frames that ask the body to speak
STB = float(OPT.get("stb", 0))
# stbx: also on the frame of the call and in a free stretch; bsm: the gain of the two senses at all other times
STBX = int(OPT.get("stbx", 0))
BSM = float(OPT.get("bsm", 0))
BSM_GH, BSM_GF = BSM / 0.5, BSM
# cgsw: a small reward for a true state word; cgask: one for a question that was heard; rsk: one for skipping
RSK, CGSW, CGASK = float(OPT.get("rsk", 0)), float(OPT.get("cgsw", 0)), float(OPT.get("cgask", 0))
RCN, A3O = int(OPT.get("rcn", 0)), float(OPT.get("a3o", 0))
# rcn: a word heard within the last RCN words that fits what is seen goes before the best known one; rcnq: only when
# it really fits better
NQ_RCN = int(OPT.get("rcnq", 0))
# rskf: skipping is worth this share of a right bite. mfn: a call the caregiver understands is fed on the next step
RSKF, MFN = float(OPT.get("rskf", 0)), int(OPT.get("mfn", 0))
# s4el: an answer about the body's state is judged by the state before the answer, not after its food
S4EL = int(OPT.get("s4el", 0))
# s4k: a small reward for a state word the caregiver confirms
S4K = float(OPT.get("s4k", 0))
# a3s: in this share of trials one other cup has the same upper colour, so one colour word is not enough
A3S, A3U = float(OPT.get("a3s", 0)), int(OPT.get("a3u", 0))
# fsp, fspa: a food is worth less the fuller the body is, and less than nothing above the set point
FSP, FSPA, EXHC = float(OPT.get("fsp", 0)), int(OPT.get("fspa", 0)), int(OPT.get("exhc", 0))
FSP_H = 1 - FSP / E_MAX  # the hunger at the set point
# fsg: how steep that is
FSG = float(OPT.get("fsg", 1))
# fdr: resting while tired is rewarding, and effort while tired costs more
FDR = float(OPT.get("fdr", 0))
# a3d: in this share of the trials the body is made to say the two colours (a demonstration); a3c: there only words
# with a colour in them are fed
A3D, A3C, CGA3 = float(OPT.get("a3d", 0)), int(OPT.get("a3c", 0)), int(OPT.get("cga3", 0))
# s2cb: a colour slice says colour words only
S2CB = int(OPT.get("s2cb", 0))
# stbo: that stronger sense acts only on the extra frames
STBO = int(OPT.get("stbo", 0))
# a3p: a small reward for the right first colour word
A3P = float(OPT.get("a3p", 0))
# a3q: and for the right second one
A3Q = float(OPT.get("a3q", 0))
# s4mm: how well each state word fits the body's own state is an input of Q on the answer frames
S4MM = float(OPT.get("s4mm", 0))
# s4ml: before some 'how' questions the body is fed, so that its state varies
S4ML, S4NF, S4MMF = float(OPT.get("s4ml", 0)), int(OPT.get("s4nf", 0)), int(OPT.get("s4mmf", 0))
# s4dg: the same fit is added straight to the action that says the word (innate)
S4DG = float(OPT.get("s4dg", 0))
# (record)
S4J = int(OPT.get("s4j", 0))
# s4hab: the caregiver gets used to a state word the caregiver hears often and rewards it less; the habit fades
S4HAB = int(OPT.get("s4hab", 0))
S4FIRST = int(OPT.get("s4first", 0))
S4REC = int(OPT.get("s4rec", 0))
S4HAB_ETA, S4HAB_HALF = 0.5, 1200
S4HAB_KEEP = 0.5 ** (1 / S4HAB_HALF)


def food_val(e, sp):
    """What a food is worth at energy e: RD0 + RD1 x hunger, or with a set point RD1 x (hunger - the hunger at the
    set point), which is negative for a full body."""
    if sp:
        return (FSG * V6["rd1"]) * ((1 - e / E_MAX).clamp(0, 1) - FSP_H)
    return V6["rd0"] + V6["rd1"] * (1 - e / E_MAX).clamp(0, 1)


V2B_COLS = ("sw_set", "sw_paid", "sw_drop", "ask_set", "ask_paid", "ask_drop", "rsk_paid", "rsk_drop", "rec_pick")
CG_RW = 4  # how many steps the credit for rest lasts
CG_COLS = (
    "said_on",
    "said_off",
    "echo",
    "recast",
    "recast_none",
    "food_set",
    "food_given",
    "food_dropped",
    "rest_set",
    "rest_given",
    "rest_dropped",
    "rest_expired",
    "pull",
    "pull_none",
)
# cgras: a corrected word also enters the memory of names; say2o: one known state word is enough to use its axis
CGRAS, SAY2O = int(OPT.get("cgras", 0)), int(OPT.get("say2o", 0))
# stq: the caregiver's limits for tired and fresh
STQ = int(OPT.get("stq", 0))
# acw: four words for actions (left, right, bite, skip), taught by doing them
ACW = int(OPT.get("acw", 0))
# the ages of the run: V1_EDGE their edges in steps. Kinds of trial: 0 hears a colour word, 1 sees the fruit, 2 calls
# for food, 3 hears a name, 4 hears a description, 5 says which cup to take, 6 covered cups, 7 free stretch. Kinds
# of look: the caregiver names, describes, asks, answers.
STEPS_ = int(OPT.get("steps", 60000))
NM_NP, NM_NK = (56, 51)
NM_NX = NM_NX + 3 * NM_NP  # the word identities at the end of the word inputs
V1_AGE = (0.13, 0.26, 0.45, 0.62, 0.83, 0.944) if EVS_EDGE is None else tuple(e_ / STEPS_ for e_ in EVS_EDGE)
V1_EDGE = tuple(round(a_ * STEPS_) for a_ in V1_AGE) if EVS_EDGE is None else EVS_EDGE
V1_TR = (
    (0.63, 0.27, 0, 0, 0, 0, 0, 0.10, 0),
    (0.60, 0, 0.30, 0, 0, 0, 0, 0.10, 0),
    (0.10, 0, 0.25, 0.55, 0, 0, 0, 0.10, 0),
    (0.10, 0, 0.10, 0.10, 0.40, 0.20, 0, 0.10, 0),
    (0.10, 0, 0.10, 0.15, 0.15, 0.10, 0.30, 0.10, 0),
    (0.15, 0, 0.15, 0.15, 0.15, 0.15, 0.15, 0.10, 0),
    (0, 0, 0, 0, 0, 0, 0, 1, 0),
)
V1_LK = (
    (1, 0, 0, 0, 0, 0, 0, 0, 0),
    (1, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.1, 0.6, 0.3, 0, 0, 0, 0, 0, 0),
    (0, 0.1, 0.1, 0.4, 0.3, 0, 0, 0, 0.1),
    (0, 0.075, 0.075, 0.075, 0.075, 0.35, 0.25, 0, 0.10),
    # the last column is the box scene
    (0.10, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0, 0.15),
    (1, 0, 0, 0, 0, 0, 0, 0, 0),
)
# the share of action-word trials
# the action of each of the four words (1 left, 2 right, 3 bite, 4 skip)
ACW_ACT, ACW_SH = (1, 3, 2, 4), {1: 0.10, 2: 0.05}[ACW]
ACW_COLS = ("pair_trials", "word_said", "word_heard_own", "decided", "did_act", "fed", "food_lost")  # counters
assert all(
    V1_TR[r_][1] == 0 and V1_TR[r_][7] == 0.10 and V1_TR[r_][8] == 0 and abs(sum(V1_TR[r_]) - 1) < 1e-9
    for r_ in (3, 4, 5)
), "r5's rows 3-5 hold no SEE trial"
V1_TR = tuple(
    tuple((ACW_SH if k_ == 1 else p_ if k_ == 7 else p_ * (0.9 - ACW_SH) / 0.9) for k_, p_ in enumerate(row_))
    if r_ in (3, 4, 5)
    else row_
    for r_, row_ in enumerate(V1_TR)
)
assert all(
    V1_TR[r_][1] == ACW_SH and V1_TR[r_][7] == 0.10 and V1_TR[r_][8] == 0 and abs(sum(V1_TR[r_]) - 1) < 1e-9
    for r_ in (3, 4, 5)
) and V1_TR[6] == (0, 0, 0, 0, 0, 0, 0, 1, 0), "the pair share"
K4_B, K4_N = 0.1, 550  # how fast the reward for something new shrinks with the number already paid
# t2fam: a sense of novelty: each body remembers the colour patterns it has looked at and how often
T2FAM, T2NOV, T2NF, T2LP0 = (
    float(OPT.get("t2fam", 0)),
    int(OPT.get("t2nov", 0)),
    int(OPT.get("t2nf", 0)),
    int(OPT.get("t2lp0", 0)),
)
# slots of that memory, how near is the same, how many looks make a pattern half familiar
FAM_K, FAM_R, FAM_C0, FAM_HALF = 64, 0.25, 20.0, 9360
FAM_KEEP = 0.5 ** (1 / FAM_HALF)
# t2a: every 4th free stretch shows one cup in a pattern never seen; t2b: looking at something new is rewarding;
# t2deck: the test at the end of the run
T2A, T2B, T2DECK = int(OPT.get("t2a", 0)), int(OPT.get("t2b", 0)), int(OPT.get("t2deck", 0))
T2B_B, T2B_N, T2B_TH = K4_B, K4_N, 0.5
# t2bb: how large that reward is
T2B_B = float(OPT.get("t2bb", T2B_B))
assert 0 < T2B_B <= 2, "t2bb: 0 < t2bb <= 2, needs t2b=1 (the pair run t2lp0=1 carries it unused)"
T2G_K, T2G_L, T2G_SEED = int(OPT.get("t2gk", 36)), int(OPT.get("t2gl", 48)), 20261222
T2_JUDGE_PAIRS = tuple((u_, l_) for u_ in range(6) for l_ in range(6) if u_ > l_)  # the patterns kept for the test
T2_LIFE_PAIRS = tuple((u_, l_) for u_ in range(6) for l_ in range(6) if u_ < l_)  # the patterns shown in the run
# tp: two kinds of fruit and the taste for them; tpenv and tpinn: the kinds differ in the food given and in the innate
# preference
TP = int(OPT.get("tp", 0))
TPENV, TPINN, TPFRZ = int(OPT.get("tpenv", 0)), int(OPT.get("tpinn", 0)), int(OPT.get("tpfrz", 0))
TPB = float(OPT.get("tpb", 0.667))  # the weight of the learned preference
# how fast preference grows, how much bodies differ at the start, the range of the kinds and sizes
TP_RF, TP_RN, TP_ISD, TP_P, TP_S, TP_FAM0, TP_NUA0 = 0.01, 0.01, 0.3, (0.1, 0.9), (0.5, 1.0), 0.5, 0.75
TP_COLB = (0.85, 0.25, 0.0)  # kind B looks as red as kind A, so both are fruit to the eye
# c2hp: colour words are compared band by band with what is seen
C2HP = int(OPT.get("c2hp", 0))
# c2hg: a colour word's recalled hues are squared before they are compared with the cups
C2HG = int(OPT.get("c2hg", 0))
C2OR_EA, C2OR_ER, C2OR_OFF = 1e-6, 1e-4, 9343  # the margin by which the best patch must win
C2LA = int(OPT.get("c2la", 0))
# c2lt: the look-ahead of a turn also uses the values the lookup chain found
C2LT = int(OPT.get("c2lt", 0))
# c2hr: a colour word means the same in the upper and the lower band
C2HR = int(OPT.get("c2hr", 0))
# c2ow: the body knows its own words from another's
C2OW = int(OPT.get("c2ow", 0))
C2OW_NX = 3 * (36 + 19 + NM_NP)
# c2sm: bites are rare, so they get a long memory of their own that the night replays
C2SM = int(OPT.get("c2sm", 0))
C2SM_M, C2SM_K = 128, 100
# how many scenes of it a night replays per body
C2SM_K = int(OPT.get("c2smk", C2SM_K))
assert 1 <= C2SM_K <= 100, "c2smk: 1..100, needs c2sm=1"
C2AV = int(OPT.get("c2av", 0))
# c2av2, acwo: what cannot be done on a frame cannot be chosen there; the answer to an action word may be any action
ACWO = int(OPT.get("acwo", 0))
V1_BAB = (1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0)
V1_LISTEN, V1_NAMETR, V1_LKN = (1, 0, 0, 1, 1, 0, 1, 0, 0), (0, 0, 0, 1, 1, 0, 1, 0, 0), (0, 5, 5, 6, 5, 7, 5, 7, 4)
V1_STUB = dict(tr={}, lk={})
V1_FLIP = 0.5
V1_N4, V1_ND, V1_NL = (STEPS_ - V1_EDGE[1]) // 9 + 1, (STEPS_ - V1_EDGE[2]) // 9 + 1, (STEPS_ - V1_EDGE[1]) // 14 + 1
# covered cups, the question about them, and the free stretch: shares, length, how often with food; the silence starts
# at T_SILH
K_A11, K_A12, LK_A11Q, A11_PW, A11_QP, A12_LEN, A12_PF, SIL_GRACE = 6, 7, 7, 0.5, 1 / 3, 16, 0.5, 40
K_BXT, LK_BX = 8, 8  # the box scene and its test
V1_NA = STEPS_ // A12_LEN + 1
T_SIL, T_SILH = V1_EDGE[5], V1_EDGE[5] + SIL_GRACE
# t2gt: the step at which the small rewards for novelty and progress stop
T2GT = int(OPT["t2gt"]) if "t2gt" in OPT else None
assert T2GT is None or (T2GT >= T_SILH), "t2gt: a T2 run (t2fam > 0), t2gt >= T_SILH"
T2G0 = T_SILH if T2GT is None else T2GT
# c4mf: the body keeps a picture of the cup it was told about while it is covered
C4MF = int(OPT.get("c4mf", 0))
C4M_T = 4 + max(OP_D) + OP_WIN + OP_ITI + V1_LKN[LK_A11Q]
A11MIX = float(OPT.get("a11mix", 0))
# frx: the strength of the innate holding back after a shortfall
FRX = float(OPT.get("frx", 0))
# hz: the innate hesitation: which measure of a near tie it uses
HZ_DEF = {1: (1.1, 0.125), 2: (1.28, 0.145)}
HZ = int(OPT.get("hz", 0))
HZG, HZT = (float(OPT.get(k_, HZ_DEF.get(HZ, (0, 0))[i_])) for i_, k_ in enumerate(("hzg", "hzt")))
# nvh: the novelty reward has a small value head of its own, so it does not blur the values of food
NVH, NV_LR, NV_EPS = int(OPT.get("nvh", 0)), 0.47, 0.1
# qhd: so has the caregiver's question
QHD, QH_LR, QH_EPS = int(OPT.get("qhd", 0)), 0.47, 0.1
# q9h: the share of 'how are you' among its questions
Q9H = float(OPT["q9h"])
ANS20 = OPT.get("ans20", "")
# small corrections: the gain of the question words, what a covered-cup 'how' look may pay, and their records
QWG, A11HF, C2LTG, FRXH, A12FB = (
    float(OPT.get("qwg", 1)),
    int(OPT.get("a11hf", 0)),
    float(OPT.get("c2ltg", 1)),
    int(OPT.get("frxh", 0)),
    int(OPT.get("a12fb", 0)),
)
# pay11: what the answer to 'how are you' at a covered cup brings: right / silent / I do not know / wrong
PAY11 = tuple(float(v_) for v_ in OPT["pay11"].split("/"))
PAY11_COLS = ("right", "silent", "other", "wrong", "no_true_state", "too_tired")
L3S = int(OPT["l3s"])
# l3sx: no pay for words in a stretch with a new pattern
L3SX = int(OPT["l3sx"])
# cgx: small foods for words in a free stretch, by whether the caregiver is near; none in the silence and in an
# observer's scene
CGX = int(OPT["cgx"])
CGXR = 2.0
# cgxu: how much a paid word brings
UCGX = float(OPT.get("cgxu", 1))
# cgxcap: a stretch pays no more than this
CGCAP = int(OPT.get("cgxcap", 0))
CGCAPN = int((A12_LEN - 1) / UCGX)
CGX_COL = torch.tensor([0, 1, 2, 3, 3, 3])  # word class -> column of the record
# (observers) the question to ask, instead of the drawn one
C4BQ = None
HOLDTD, V1ALOG = int(OPT.get("holdtd", 0)), int(OPT.get("v1alog", 0))  # (tests)
# the lengths of the decks
NM_NTR, NM_NLOOK88, NM_NDS = (V1_N4 // 16 + 1) * 16, (V1_NL // 10 + 1) * 10, (V1_ND // 18 + 1) * 18
assert (
    all(abs(sum(V1_TR[r_]) - 1) < 1e-9 and abs(sum(V1_LK[r_]) - 1) < 1e-9 for r_ in range(7))
    and len(V1_EDGE) == 6
    and list(V1_EDGE) == sorted(set(V1_EDGE))
), "schedule rows"
assert all(V1_TR[r_][3] == 0 for r_ in range(2)) and all(V1_TR[r_][4] == 0 for r_ in range(3)), (
    "schedule: the name kinds start at the edges"
)
assert MAND_T0 == V1_EDGE[0] and NM_T0 == V1_EDGE[1] and V6["care"] == V1_EDGE[0], (
    "mandt0 / nmt0 / v6care must be the schedule's edges"
)
assert T_SILH + A12_LEN <= STEPS_ and all(1 <= int(c_) <= STEPS_ for c_ in str(OPT.get("ckpt", "")).split(",") if c_), (
    "the silence"
)
assert V1_TR[6] == (0, 0, 0, 0, 0, 0, 0, 1, 0) and all(r_[K_BXT] == 0 for r_ in V1_TR), (
    "the last row is A12 only, A11q is never drawn; dev bx: BXT is never drawn"
)
V1_TRC, V1_LKC = (torch.tensor(T_, dtype=torch.float64, device=dev).cumsum(1) for T_ in (V1_TR, V1_LK))
V1_TRC[:, -2:], V1_LKC[:, -1] = 1.0, 1.0  # the trial table's column 8 (BXT) is 0, so its column 7 ends the row
V1_TR_T, V1_LK_T = (torch.tensor(T_, dtype=torch.float64, device=dev) for T_ in (V1_TR, V1_LK))
V1_LISTEN_T, V1_NAMETR_T = (torch.tensor(T_, dtype=torch.bool, device=dev) for T_ in (V1_LISTEN, V1_NAMETR))
V1_LKN_T = torch.tensor(V1_LKN, dtype=torch.long, device=dev)
V1_STR_T = torch.tensor([V1_STUB["tr"].get(k_, k_) for k_ in range(9)], dtype=torch.long, device=dev)
V1_SLK_T = torch.tensor([V1_STUB["lk"].get(k_, k_) for k_ in range(9)], dtype=torch.long, device=dev)
V1_SHA = _hv1.sha256(json.dumps([V1_AGE, V1_TR, V1_LK, V1_BAB, V1_LKN], sort_keys=True).encode()).hexdigest()[:16]


def v1_draw(t, u):
    """What happens in a trial that starts at run step t: (kind of trial, kind of look, does it babble), the kinds
    before replacement, and the age. u [n, 4] are the draws."""
    r = sum(int(t >= e_) for e_ in V1_EDGE)
    # the number of cumulative shares <= u, written out: the compiled search on a table gave wrong kinds
    kt0 = (u[:, 0:1].double() >= V1_TRC[r][None, :]).sum(1).clamp(max=8)
    kl0 = (u[:, 1:2].double() >= V1_LKC[r][None, :]).sum(1).clamp(max=8)
    return V1_STR_T[kt0], V1_SLK_T[kl0], u[:, 2] < V1_BAB[r], kt0, kl0, r


# the arm that nobody points for, and the test of saying names
NM89_CFG = dict(arms=["H", "Hs", "N", "X"], say=dict(reps=[6, 53], score="cos", tie="first", m_B=36, m_A=18))
# (tests)
NM89_REC = {}
# the arms: I hears the right names, Hs random ones for some cups, N none, I2 is a copy of I. First babbling and
# colour words, then calls, then names and looks
REG_PT = tuple(int(v_) for v_ in str(OPT.get("regpt", "")).split(",") if v_)
# ckpt=a,b,..: write the body at these steps, for tests
CKPT = tuple(int(v_) for v_ in str(OPT.get("ckpt", "")).split(",") if v_)
CKPTDIR = OPT.get("ckptdir")
# rsave=t: write the whole state after step t, so the run can go on from there
# one file per step
RSAVE, RSDIR, RLOAD = (
    tuple(int(v_) for v_ in str(OPT.get("rsave", "")).split(",") if v_),
    OPT.get("rsdir"),
    OPT.get("rload"),
)
RS_FREE = ("rsave", "rsdir", "rload", "tag", "ckpt", "ckptdir", "gpu", "k1", "k1b", "k2", "k4")
RS_FREE = RS_FREE + ("k5",)
RS_FREE = RS_FREE + ("t2deck", "t2gt", "frx", "c2lt", "stop", "t2gk", "t2gl")
RS_FREE = RS_FREE + tuple(k_ for k_ in ("qwg", "a11hf", "c2ltg", "frxh", "a12fb") if k_ in OPT)
RS_FREE = RS_FREE + ("pay11",)
RS_FREE = RS_FREE + ("acwo",)
RS_FREE = RS_FREE + ("t2bb",)
# wtab: a small table per body: which word was fed for what is seen. wtk and wtb the weight and the lead of the
# reflex's word, wtf forgetting, wte and wtx the share of tries (usual, stuck), wtm how many misses in a row count as
# stuck
WTAB_K, WTAB_B, WTAB_F = float(OPT.get("wtk", 0.25)), float(OPT.get("wtb", 0.5)), float(OPT.get("wtf", 0.9))
WTAB_E, WTAB_X, WTAB_M = float(OPT.get("wte", 0.1)), float(OPT.get("wtx", 0.6)), int(OPT.get("wtm", 2))
RS_FREE = RS_FREE + tuple(k_ for k_ in ("wtab", "wtk", "wtb", "wtf", "wte", "wtx", "wtm") if k_ in OPT)
# whead: the head that chooses the word by five learned weights; whlr its learning rate, whe the share of tries
WHEAD, WH_LR, WH_E = int(OPT.get("whead", 0)), float(OPT.get("whlr", 0.1)), float(OPT.get("whe", 0.1))
# whpr: praise for an answer that was not right, while the body is rarely right; whsk: the same for the penalties
# (both 0 here)
WHPR, WHSK = float(OPT.get("whpr", 0)), int(OPT.get("whsk", 0))
RS_FREE = RS_FREE + tuple(k_ for k_ in ("whead", "whlr", "whe", "whpr", "whsk") if k_ in OPT)
assert all(1 <= v_ < int(OPT.get("steps", 60000)) for v_ in RSAVE), (
    "dev rsave: steps in 1..steps-1, needs rsdir; rsave and rload not together"
)
# stop=t: the run ends after step t and writes its records; the schedule stays that of the full run
L12R_STOP = int(OPT["stop"]) if "stop" in OPT else None
assert L12R_STOP is None or (
    L12R_STOP in CKPT and L12R_STOP < int(OPT.get("steps", 60000)) and all(v_ < L12R_STOP for v_ in RSAVE)
), "stop: a ckpt step before the end, after every rsave step"
NM89_CFG = dict(NM89_CFG, arms=["I", "Hs", "N", "I2"])
assert NMBANK, "name needs op=1 sig=1 opv=1 ocol=1 oshow=1 scat=1 babble=1 sigmode=tAB mand=0 sigpr=0 and nmbank"
assert NM_T0 >= 1, "name values"
assert MAND_T0 < NM_T0, "name=5 needs mandt0 < nmt0 (segment B before the name segment)"
# the decks must be long enough: a trial and its look take 14 steps at least
assert (int(OPT.get("steps", 60000)) - NM_T0 + 1) // 14 + 1 <= min(NM_NTR, NM_NLOOK88), (
    "name=5: the name segment is longer than the decks hold"
)
assert V1_N4 <= NM_NTR and V1_ND <= NM_NDS and V1_NL <= NM_NLOOK88, "the decks hold the schedule's most trials"
_mo = torch.tensor(OC_RGB)
_mo = _mo - _mo.mean(1, keepdim=True)
MD_U = (_mo / _mo.norm(dim=1, keepdim=True)).to(dev)  # [3, 3] the three cup colours as unit vectors
# this run is on the turntable, and nothing the world computes reaches the body as an input
assert abs(BITE - math.radians(10)) < 1e-9, "op needs bite=10"
OC_T = torch.tensor(OC_RGB, device=dev)  # [3, 3] the three cup colours
# the ear: 4 units, 4 frames x 20 bands; the first 4 clips become the units; clip = (word * 13 + voice) * 8 + repeat
SC_NU, SC_NF, SC_NB, SC_D, SC_NINIT, SC_LRMIN, SC_PRATE = 4, 4, 20, 80, 4, 0.02, 0.01
SC_NVTR = 5
SC_TR = [(w_ * 13 + v_) * 8 + r_ for w_ in range(3) for v_ in range(5) for r_ in range(6)]  # clips the run plays
# clips never played in the run
SC_TR2 = [(w_ * 13 + v_) * 8 + r_ for w_ in range(3) for v_ in range(5) for r_ in range(6, 8)]
# voices and repeats never played in the run
SC_HO = [(w_ * 13 + v_) * 8 + r_ for w_ in range(3) for v_ in range(5, 13) for r_ in range(8)]
SC_TRALL = [(w_ * 13 + v_) * 8 + r_ for w_ in range(3) for v_ in range(5) for r_ in range(8)]
SC_ISTR = torch.zeros(312, dtype=torch.bool, device=dev)  # (for the check that no held-out clip is played)
SC_ISTR[SC_TR] = True
SC_LAB = {
    g_: torch.tensor([c_ // 104 for c_ in ids_], device=dev)
    for g_, ids_ in (("tr", SC_TR), ("tr2", SC_TR2), ("ho", SC_HO))
}
SCAUD = {}
# a path relative to the folder of the pack
_bp = options.ROOT / SCBANK
_sb = torch.load(_bp, weights_only=True)
SC_SHA = _hl.sha256(_bp.read_bytes()).hexdigest()
assert SCSHA is None or SC_SHA.startswith(str(SCSHA).lower()), f"bank sha {SC_SHA} does not start with scsha={SCSHA}"
SC_META = json.loads(_sb["meta_json"])
assert tuple(_sb["bank"].shape) == (3, 13, 8, SC_NF, SC_NB) and SC_META["shape"] == [3, 13, 8, SC_NF, SC_NB], (
    "bank shape"
)
assert SC_META["seed"] == int(OPT.get("seed", 0)), "bank is for another seed"
BANKF = _sb["bank"].float().reshape(312, SC_D).to(dev)  # [clips, 4 frames x 20 bands]
SC_SPK = _sb["spk"].tolist()
_x = BANKF[SC_TRALL].double()
_iu = torch.triu_indices(len(SC_TRALL), len(SC_TRALL), 1)
# the usual distance between two clips
SC_GREF = float(torch.quantile(((_x[:, None] - _x[None]) ** 2).sum(-1)[_iu[0], _iu[1]], 0.5))
SC_GAM = SCG * SC_GREF
# (record) how well labels could sort the clips
_proto = torch.stack([BANKF[[c_ for c_ in SC_TR if c_ // 104 == w_]].mean(0) for w_ in range(3)])
_pred = lambda ids_: ((BANKF[ids_][:, None] - _proto[None]) ** 2).sum(-1).argmin(1)  # noqa: E731
SC_SUP = {
    g_: round(float((_pred(ids_) == SC_LAB[g_]).float().mean()), 4) for g_, ids_ in (("tr2", SC_TR2), ("ho", SC_HO))
}
print(
    "scbank",
    json.dumps(
        dict(
            path=_bp.name,
            sha256=SC_SHA,
            seed=SC_META["seed"],
            gam_ref=round(SC_GREF, 4),
            gamma=round(SC_GAM, 4),
            scg=SCG,
            spk=[[round(v_, 4) for v_ in r_] for r_ in SC_SPK],
            sup=SC_SUP,
        )
    ),
    flush=True,
)
# a path relative to the folder of the pack
_bq = options.ROOT / BBBANK
_bd = torch.load(_bq, weights_only=True)
BB_SHA = _hb.sha256(_bq.read_bytes()).hexdigest()
assert BBSHA is None or BB_SHA.startswith(str(BBSHA).lower()), f"bank sha {BB_SHA} does not start with bbsha={BBSHA}"
BB_META = json.loads(_bd["meta_json"])
assert tuple(_bd["own"].shape) == (BB_NP, BB_NVB, BB_NR, BB_T, BB_B) and tuple(_bd["cg"].shape) == (
    3,
    13,
    8,
    BB_T,
    BB_B,
), "bank shape"
assert (
    BB_META["shape_own"] == list(_bd["own"].shape)
    and BB_META["shape_cg"] == list(_bd["cg"].shape)
    and BB_META["words"] == SC_META["words"]
), "bank meta"
assert BB_META["seed"] == int(OPT.get("seed", 0)) and BB_META["cseed"] == SC_META["seed"], (
    "bank is for another seed (or its caregiver clips are another W83 bank's)"
)
# [plan, voice of the body, repeat, 8 frames x 20 bands]
BB_OWN = _bd["own"].float().reshape(BB_NP, BB_NVB, BB_NR, BB_D).to(dev)
BB_CG = _bd["cg"].float().reshape(3, 13, 8, BB_D).to(dev)  # the caregiver's clips as the imitating ear hears them
BB_WP = torch.tensor(BB_META["word_plan"], device=dev)  # [3] the plan of each colour word
assert BB_META.get("w83_bank_sha256") == SC_SHA, (
    "bank's caregiver clips come from another W83 bank than the one in use (scbank)"
)
print(
    "bbbank",
    json.dumps(
        dict(
            path=_bq.name,
            sha256=BB_SHA,
            seed=BB_META["seed"],
            cseed=BB_META["cseed"],
            mode=BABBLE,
            own_voices=[[round(v_, 4) for v_ in r_] for r_ in BB_META["own_voices"]],
            w83_ear_maxdiff=BB_META.get("w83_ear_maxdiff"),
        )
    ),
    flush=True,
)
# the caregiver's ear: the mean of each word, and how far a sound may lie from it to be understood
MD_T = BB_CG[:, 0:5, 0:6].reshape(3, -1, BB_D).mean(1)


def mand_ear(x):
    """[K] the word 0..2 heard in the sounds x [K, D], -1 when none is near enough."""
    d = (x.double()[:, None, :] - MD_T.double()[None]).norm(dim=-1)
    mn, k = d.min(1)
    return torch.where(mn < MD_TH, k, torch.full_like(k, -1))


MD_TH = float(
    torch.quantile((BB_CG[:, 5:13].reshape(3, -1, BB_D) - MD_T[:, None]).norm(dim=-1).flatten().double(), 0.95)
)
MD_REC = mand_ear(BB_OWN.reshape(-1, BB_D)).view(BB_NP, BB_NVB, BB_NR)
# the bank of names
# a path relative to the folder of the pack
_nq = options.ROOT / NMBANK
_nd = torch.load(_nq, weights_only=True)
NM_SHA = _hm.sha256(_nq.read_bytes()).hexdigest()
assert NMSHA is None or NM_SHA.startswith(str(NMSHA).lower()), f"bank sha {NM_SHA} does not start with nmsha={NMSHA}"
NM_META = json.loads(_nd["meta_json"])
assert NM_META["seed"] == int(OPT.get("seed", 0)), "bank is for another seed"
NM_KP, NM_N30 = (NM_META["keep51"], NM_META["names30_old"])
assert (
    len(NM_KP) == NM_NK and len(NM_N30) == 30 and sorted(NM_META["name_perm"]) == NM_N30 and NM_META["qplan"] in NM_KP
), "bank meta"
assert not set(NM_META["dropped5"]) & set(NM_KP) and len(NM_META["dropped5"]) == 5, "bank meta (dropped plans)"
assert (
    NM_META["plans"][:BB_NP] == BB_META["plans"] and len(NM_META["new20"]) == 20 and len(NM_META["plans"]) == NM_NP
), "the v1 bank's first 36 plans are the W84 bank's"
# [plan, voice, repeat, 160]: the caregiver's clips, the ones held out for tests, the body's own voices
NM_CGZ, NM_HOZ, NM_OWNZ = (_nd[k_].float().to(dev) for k_ in ("cg_z", "ho_z", "own_z"))
# [plan, voice of the body, repeat] what the caregiver's ear makes of the body's clips (-1 not understood)
NM_CGREC = _nd["cg_rec"].long().to(dev)
NM_TABS = {k_: _nd[k_].clone() for k_ in ("tmpl", "cg_rec", "zmu", "zsd")}
NM_QP = int(NM_META["qplan"])
NM_PERM = torch.tensor(NM_META["name_perm"], device=dev)  # [30] cup -> the plan of its name
NM_NAMES = torch.tensor(NM_N30, device=dev)
NM_KEEPM, NM_ISNAME, NM_DROPM = (torch.zeros(NM_NP, dtype=torch.bool, device=dev) for _ in range(3))
NM_KEEPM[NM_KP], NM_ISNAME[NM_N30], NM_DROPM[NM_META["dropped5"]] = True, True, True
# the other words: 36-41 colours, 42-44 places, 45-48 states, 49-51 questions, 52-55 actions; the letters of each plan
NM_HUEW, NM_PLW, NM_STW, NM_QW = (
    torch.arange(a_, b_, device=dev) for a_, b_ in ((36, 42), (42, 45), (45, 49), (49, 52))
)
assert bool(NM_KEEPM[36:52].all()) and not (set(range(36, 52)) & (set(NM_N30) | {int(NM_META["qplan"])})), (
    "the word classes"
)
# the four action words
NM_ACW = torch.arange(52, 56, device=dev)
assert (
    NM_ACW.tolist() == [52, 53, 54, 55]
    and bool(NM_KEEPM[NM_ACW].all())
    and not bool(NM_DROPM[NM_ACW].any())
    and not (set(range(52, 56)) & (set(NM_N30) | {int(NM_META["qplan"])} | set(range(36, 52))))
), "the spare plans"
ACW_ACT_T = torch.tensor(ACW_ACT, device=dev)
NM_PLANC = torch.tensor([[ord(c_) for c_ in p_] for p_ in NM_META["plans"]], device=dev)
NM_Q, NM_NLOOK, NM_LKN = 256, 600, 5  # the quad and the arm of body i, looks per deck, frames of a look
NM_C, NM_TH = (25, 50, 100, 150, 200, 300, 400), (0.5, 0.4, 0.6, 0.7)  # (record)
NM_CAPW, NM_CAPK, NM_JREP = 30, 3, 5  # the caregiver names no cup more than 3 times in 30
# the heights of the bands on a cup, and the rows of the view where they appear
NM_SPLIT, NM_RIM, NM_UP, NM_LO = 0.33, 0.66, (15, 21), (24, 30)
_nu1, _nu2 = torch.tensor([2.0, -1, -1]) / math.sqrt(6), torch.tensor([0.0, 1, -1]) / math.sqrt(2)
NM_GREY = 0.45
# the strength of the band colours
_namp = NM_AMP87
NM_HUES = torch.stack(
    [
        NM_GREY + _namp * (math.cos(math.radians(60 * k_)) * _nu1 + math.sin(math.radians(60 * k_)) * _nu2)
        for k_ in range(6)
    ]
)
_nmo = NM_HUES - NM_HUES.mean(1, keepdim=True)
NM_PROTO = (_nmo / _nmo.norm(dim=1, keepdim=True)).to(dev)  # [6, 3] the six hues as unit vectors
NM_HUES = NM_HUES.to(dev)
# [30, 2] cup -> (upper hue, lower hue)
NM_PAIRS = torch.tensor([(u_, l_) for u_ in range(6) for l_ in range(6) if l_ != u_], device=dev)
print(
    "namecfg",
    json.dumps(
        dict(
            path=_nq.name,
            sha256=NM_SHA,
            seed=NM_META["seed"],
            t0=NM_T0,
            alpha=NM_ALPHA,
            asd=NM_ASD,
            delta=NM_DELTA,
            tau=NM_TAU,
            shuf=NM_SHUF,
            sil=NM_SIL,
            out=NM_OUT,
            qplan=NM_QP,
            kappa0=NM_META["kappa0"],
            nlook=NM_NLOOK,
            snaps=NM_C,
            thetas=NM_TH,
            cap=[NM_CAPW, NM_CAPK],
            jrep=NM_JREP,
        )
    ),
    flush=True,
)
# the 30 cups in two sets: A (18, their names are also played for food) and B (12, named in looks only)
NM_ISB = (NM_PAIRS[:, 1] - NM_PAIRS[:, 0]) % 6 >= 4
NM_A18, NM_B12 = torch.nonzero(~NM_ISB)[:, 0], torch.nonzero(NM_ISB)[:, 0]
assert len(NM_A18) == 18 and len(NM_B12) == 12, "split"
# H12: cups that are never described; D18: those that are; NM_FLIP the cup with the colours swapped; NM_ISU two cups
# nobody may name right (a check); NM_A16 the A cups without them
_df6 = (NM_PAIRS[:, 1] - NM_PAIRS[:, 0]) % 6
NM_ISH = (_df6 == 2) | (_df6 == 3)
NM_D18, NM_H12 = torch.nonzero(~NM_ISH)[:, 0], torch.nonzero(NM_ISH)[:, 0]
NM_FLIP = torch.tensor(
    [
        int(((NM_PAIRS[:, 0] == NM_PAIRS[r_, 1]) & (NM_PAIRS[:, 1] == NM_PAIRS[r_, 0])).nonzero()[0, 0])
        for r_ in range(30)
    ],
    device=dev,
)
NM_ISU = (_df6 == 3) & (NM_PAIRS[:, 0] % 3 == 0)
NM_A16 = torch.nonzero(~NM_ISB & ~NM_ISU)[:, 0]
assert len(NM_D18) == 18 and len(NM_H12) == 12 and len(NM_A16) == 16, "split sizes"
assert (
    not bool((NM_ISH & NM_ISB).any())
    and int(NM_ISU.sum()) == 2
    and not bool((NM_ISU & NM_ISB).any())
    and bool(NM_ISU[NM_H12].sum() == 2)
), "split: H, B, U"
assert bool((NM_FLIP[NM_FLIP] == torch.arange(30, device=dev)).all()) and bool(
    (NM_FLIP != torch.arange(30, device=dev)).all()
), "flip"
V1CFG = dict(
    age=list(V1_AGE),
    edge=list(V1_EDGE),
    sha=V1_SHA,
    lkn=list(V1_LKN),
    stub={k_: {str(a_): b_ for a_, b_ in v_.items()} for k_, v_ in V1_STUB.items()},
    flip=V1_FLIP,
    np=NM_NP,
    nk=NM_NK,
    huew=NM_HUEW.tolist(),
    split=dict(D18=NM_D18.tolist(), H12=NM_H12.tolist(), U2=torch.nonzero(NM_ISU)[:, 0].tolist()),
    decks=dict(n4=V1_N4, nd=V1_ND, nl=V1_NL, ntr=NM_NTR, nds=NM_NDS, nlook=NM_NLOOK88),
    holdtd=HOLDTD,
)
print("v1cfg", json.dumps(V1CFG), flush=True)
# the caregiver's word classes: 0 name, 1 colour, 2 place, 3 state, 4 question, 5 anything else; its limits for hungry
# and tired; the counters
C6 = dict(eh=0.5, ef=1.2, ft=0.6, ff=0.1, p8=0.5, q9=(0.4, 0.3, 0.3), n3=900)
# its limits for tired and fresh
C6.update(ft=0.46, ff=0.23)
C6.update(q9=(round(1 - C6["q9"][1] - Q9H, 6), C6["q9"][1], Q9H))
C6_COLS = (
    "b3_tr",
    "b3_s1",
    "b3_s2",
    "b3_nm",
    "b3_c1",
    "b3_c2",
    "b3_rnd",
    "b3_hit",
    "b3_mis",
    "a8_pl",
    "a8_st",
    "a8_fb",
    "a8_clip",
    "a8_bx",
    "a9_what",
    "a9_where",
    "a9_how",
    "a9_s1",
    "a9_s2",
    "a9_ok_what",
    "a9_ok_where",
    "a9_ok_how",
    "a9_fb",
    "a9_noel",
    "a10_lk",
    "a10_turn",
    "a10_ask",
    "a10_rec",
    "a10_ans",
    "a10_ansB",
    "a10_unl",
    "drop_lk",
    "sil",
)
C6_CI = {k_: i_ for i_, k_ in enumerate(C6_COLS)}
C6_VCOLS = (
    "food outside A3b frame 1 / A9 frame 4",
    "W-c clip voice or repeat outside the life pool",
    "nH written at A9 frames 1-2",
    "W-c clip is a colour word",
    "a W-c look's nhn changed (W-b's look code ran)",
    "TD on in a look kind that must stay off",
)
C6_QD_KEYS = ("c6k3", "c6sub", "c6q", "c6ax")
C6_QPL = torch.cat([torch.tensor([NM_QP], device=dev), NM_QW])  # the question words: what, where, how, before
C6_CLS, C6_VAL = (
    torch.full((NM_NP,), 5, dtype=torch.long, device=dev),
    torch.full((NM_NP,), -1, dtype=torch.long, device=dev),
)
C6_CLS[NM_NAMES], C6_VAL[NM_PERM] = 0, torch.arange(30, device=dev)
for c_, w_ in ((1, NM_HUEW), (2, NM_PLW), (3, NM_STW), (4, C6_QPL)):
    C6_CLS[w_], C6_VAL[w_] = c_, torch.arange(len(w_), device=dev)
assert [int((C6_CLS == c_).sum()) for c_ in range(5)] == [30, 6, 3, 4, 4] and set(BB_WP.tolist()) <= set(
    NM_NAMES.tolist()
), "word classes"
# class 6: action words
C6_CLS[NM_ACW], C6_VAL[NM_ACW] = 6, torch.arange(4, device=dev)
assert [int((C6_CLS == c_).sum()) for c_ in range(7)] == [30, 6, 3, 4, 4, NM_NP - 47 - 4, 4] and C6_VAL[
    NM_ACW
].tolist() == [0, 1, 2, 3], "word classes with the action class"
V6_LKLIVE = (5, 6, 7)
V6_LKLIVE_T = torch.tensor([k_ in V6_LKLIVE for k_ in range(9)], dtype=torch.bool, device=dev)
print(
    "v1ccfg",
    json.dumps(
        dict(
            c6=C6,
            lklive=list(V6_LKLIVE),
            qd_keys=list(C6_QD_KEYS),
            seeds=[9111, 9112],
            cls=C6_CLS.tolist(),
            val=C6_VAL.tolist(),
        )
    ),
    flush=True,
)
V1DCFG = dict(
    k_a11=K_A11,
    k_a12=K_A12,
    lk_a11q=LK_A11Q,
    a11_pw=A11_PW,
    a11_qp=A11_QP,
    a12_len=A12_LEN,
    a12_pf=A12_PF,
    na=V1_NA,
    sil_grace=SIL_GRACE,
    t_sil=T_SIL,
    t_silh=T_SILH,
    xgen=9103,
    lam=V6["lam"],
)
V1D_SCOLS = ("clip", "not A12", "look", "fed or pending food", "babble", "head turned", "mand pending", "name trial")
print("v1dcfg", json.dumps(V1DCFG), flush=True)
NM_BNAMES = NM_PERM[NM_B12]
print(
    "name90cfg",
    json.dumps(
        dict(
            path=_nq.name,
            sha256=NM_SHA,
            seed=NM_META["seed"],
            t0=NM_T0,
            g=NM_G,
            ls=NM_LS,
            pt=list(NM_PT),
            rec=NM_REC,
            shuf=NM_SHUF,
            sil=NM_SIL,
            inp=NM_IN,
            nx=NM_NX,
            ntr=NM_NTR,
            nlook=NM_NLOOK88,
            pm=NM_PM,
            amp=NM_AMP87,
            grey=NM_GREY,
            split=_hm.sha256(NM_ISB.cpu().numpy().tobytes()).hexdigest()[:16],
            **NM89_CFG,
            **dict(mandt0=MAND_T0, regpt=list(REG_PT)),
        )
    ),
    flush=True,
)
# the sounds of the calls in the space of the bank of names, so that all three banks sound alike
assert (
    BB_META["own_voices"] == NM_META["voices"]["own"]
    and BB_META["plans"] == NM_META["plans"][:BB_NP]
    and SC_META["train_voices"] == NM_META["voices"]["cg"]
    and SC_META["ho_voices"] == NM_META["voices"]["ho"]
), "name=5: the W83 / W84 banks and the name bank are not one seed's set (voices, plans)"
NM_ZMU, NM_ZSD, NM_RMU, NM_RSD = (_nd[k_].float().to(dev) for k_ in ("zmu", "zsd", "ref_mu", "ref_sd"))
MD_CGZ = (BB_CG - NM_ZMU[:13, None]) / (NM_ZSD[:13, None] + 1e-6) * NM_RSD + NM_RMU
MD_REC5 = torch.full((NM_NP, BB_NVB, 48), -1, dtype=torch.long, device=dev)
for wd90_ in range(3):
    MD_REC5 = torch.where(NM_CGREC[:, :, 6:54] == BB_WP[wd90_], wd90_, MD_REC5)
assert tuple(MD_CGZ.shape) == (3, 13, 8, BB_D) and len(set(BB_WP.tolist())) == 3
MD90_CFG = dict(
    mode=MAND,
    t0=MAND_T0,
    alpha=MAND_ALPHA,
    eps=MAND_EPS,
    prior=MAND_PRIOR,
    space="z",
    ear="cg_rec",
    reps=[6, 53],
    word_plans=BB_WP.tolist(),
    rec_share=[
        [round(float((MD_REC5[BB_WP[k_], v_] == k_).float().mean()), 4) for k_ in range(3)] for v_ in range(BB_NVB)
    ],
    plans_understood=int(((MD_REC5 >= 0).float().mean((1, 2)) > 0.5).sum()),
    md_rec5=_hm.sha256(MD_REC5.cpu().numpy().tobytes()).hexdigest()[:16],
)
print("mand90cfg", json.dumps(MD90_CFG), flush=True)


@functools.lru_cache(maxsize=None)
def C(k):  # made once: a new tensor per call would copy to the card each time
    """A colour of the world as a tensor."""
    return torch.tensor(COL[k], device=dev)


INTERO_C = torch.linspace(0.0, 1.5, 8, device=dev)
# trk=1: the tracking map: where the red of the fruit was last seen, moved along with what the eye sees moving (see
# body.trk_step)
TRK_TH, TRK_EPS = 0.3, 0.05  # innate: the red of the fruit; cups and ground stay below the limit
# shifts tried, size of the patch, gain of the match, spread of the speed, least variance
TRK_D, TRK_PH, TRK_PW, TRK_K, TRK_S, TRK_EV = 9, 1, 3, 16.0, 2.5, 5e-4
TRK_GB = 1e-3  # a tie goes to the smaller shift
TRK_L = 0.5  # how fast the speed follows
TRK_G = float(OPT.get("trkg", 4.0))  # the gain of the map as an input of Q
TRK_TG, TRK_N = 0.002, 5  # nothing moves in the picture for some frames: the map stays where it is
TRK_SP = 2.0  # the map is sharpened while something moves, or it would smear over a swap
TRKLOG = {}  # (record)
# ---- the eight speaking actions: the reflex finds the word for each, Q chooses among them
# the slices of a row of the memory of names: hues 12 (name), upper band 6, lower band 6, place 3, hunger 8, fatigue 8
SAY_SL = ((0, 12), (0, 6), (6, 12), (12, 15), (15, 23), (23, 31))
SAY_OH = (1, 2, 3)  # the slices of which one unit is on
SAY_HEAD = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 11)  # which column of the first draw each action starts from
SAY_TIE = 1e-6  # two state words closer than this in Q are a tie
S2N_COLS = (
    "picks",
    "said",
    "silent",
    "a6_name",
    "a7_upper",
    "a8_lower",
    "a9_place",
    "a10_hunger0",
    "a11_hunger1",
    "a12_fatigue0",
    "a13_fatigue1",
    "own_pushed",
    "frames_buf0",
    "state_none",
)


def say2_brain(*a_, **k_):
    """The brain at the start: drawn with 12 actions, then the two words of each state axis start equal, so that no body
    starts with a bias for one of them."""
    learner.N_A = 12
    try:
        b_ = learner.Brain(*a_, **k_)
    finally:
        learner.N_A = 14
    b_.W = b_.W[..., list(SAY_HEAD)].contiguous()
    return b_


# ---- name trials
NM87_QD_KEYS = (
    "otc",
    "otk",
    "otd",
    "ota",
    "otp1",
    "otp2",
    "ofs",
    "ofc",
    "ocs",
    "occ",
    "ocb",
    "oblind",
    "sgs",
    "sgh",
    "oh0",
    "lk",
    "nlkd",
    "nmtr",
    "nlc",
    "nj",
    "nref",
    "nrb",
    "ntgt",
    "bbc",
    "bbm",
)
# what the four bodies of a quad must share
NM87_QD_KEYS = NM87_QD_KEYS + ("oact", "lkk", "obab", "ndsc", "ndc", "nclp0", "a11k", "a12f", "a12c")
# ---- looks
NM88_QD_KEYS = ("nlk", "nlj", "nT", "nhd", "nhist", "nhn", "nlkB")
# the memory of the day keeps the parts of the last layer and multiplies them again when read: the same bits in less
# room
RPK, RPK0, RPKS = int(OPT.get("rpk", 0)), learner.N_R + learner.N_M + 64 + 8 + 8 + 15, ("", "k", "a", "v")
# ---- the turntable
# the pairs of slots a swap exchanges (pair 2 - s is the one without slot s)
OP_PAIR = torch.tensor([[0, 1], [0, 2], [1, 2]], device=dev)
OP_DT = torch.tensor(OP_D, device=dev)
OP_KN = ("V", "T1", "T0", "T2")
# module names that run() sets
LIFE_GLOBALS = ("ORG", "FWD", "BRUISE", "SPERM", "SMASK", "OPERM", "OPSHAPE", "TRKLOG", "NM89_REC", "SCAUD")
# left out of a checkpoint because they are made again from the options
CKPT_DERIVED = dict(senses=("fast",))
