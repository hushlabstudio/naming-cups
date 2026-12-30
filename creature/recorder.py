"""A record of single bodies, step by step, and stamps of the whole population. It only reads: with it off the run
is the same."""

import torch
from pathlib import Path
from . import learner
from .knobs import CKPT, FOOD, L12R_STOP, OPT, SAY_TIE, V6, dev


# With vrec=1 the sample bodies (vrecb) are written down on every step: the picture, Q before and after each reflex,
# the choice and whether it was a try, the heard words and what they recall, hunger and fatigue, the parts of the
# reward, what was said and what the caregiver heard. With vstamp=1 two 64-bit stamps a step cover the whole
# population, so another run can be compared bit for bit. Rows gather on the device and go to a file every VREC.N
# steps.
class VREC:
    """The recorder. All of its state is kept in the class, so no save of a run sees it."""

    REC = str(OPT.get("vrec", "0")) not in ("0", "")
    STAMP = str(OPT.get("vstamp", "0")) not in ("0", "")
    ON = REC or STAMP
    DIR = OPT.get("vrecdir")
    SB = tuple(int(v_) for v_ in str(OPT.get("vrecb", "0:1:2:3:4:5:6:7")).split(":") if v_ != "")
    IMG = str(OPT.get("vrecimg", "u8"))
    N = 400
    K = (0x1E35A7BD, 0x6C8E9CF5)
    live, qf, qh, qn, qq, g0, g2, mix = False, None, None, None, None, None, None, None
    I16 = (
        "araw",
        "atie",
        "ab",
        "aw",
        "nbuf",
        "cgw",
        "s2own",
        "said",
        "c6h0",
        "c6h",
        "c6clp",
        "ntry",
        "nsaid",
        "otc",
        "oact",
        "lk",
        "lkk",
        "c4ma",
        "imgclip",
    )
    F16 = ("recall", "c4mh")

    @classmethod
    def start(C, world, t0, tag, seed, steps, policy, day, mem, replay):
        """A new folder, the ring and the head that every file carries."""
        assert policy == "brain", "vrec: the brain's own run of body v2 (name=6, say2)"
        assert C.IMG in ("u8", "f16"), "vrec: vrecimg u8 / f16"
        assert C.SB and len(set(C.SB)) == len(C.SB) and min(C.SB) >= 0 and max(C.SB) < world.n, (
            "vrec: vrecb, distinct bodies of this world"
        )
        C.t0, C.a, C.t, C.j, C.steps, C.n = int(t0), int(t0) + 1, int(t0), -1, int(steps), int(world.n)
        C.sel = (
            slice(C.SB[0], C.SB[-1] + 1)
            if C.SB == tuple(range(C.SB[0], C.SB[-1] + 1))
            else torch.tensor(C.SB, dtype=torch.long, device=dev)
        )
        root, k_ = Path(C.DIR) / f"{tag}_s{seed}", 0
        while (root / f"L{t0}_r{k_}").exists():
            k_ += 1
        C.out = root / f"L{t0}_r{k_}"
        C.out.mkdir(parents=True)
        C.ring, C.w, C.nights, C.wst, C.host, C.bank, C.pend, C.s2n0, C.skip = (
            {},
            {},
            [],
            [],
            ({}, {}),
            0,
            None,
            None,
            set(),
        )
        C.slog = torch.zeros(int(steps) + 1, 4, dtype=torch.int64, device=dev) if C.STAMP else None
        v6_ = {k2_: float(v2_) for k2_, v2_ in V6.items() if isinstance(v2_, (int, float))}
        C.meta = dict(
            fmt="vrec2",
            tag=str(tag),
            seed=int(seed),
            L=int(t0),
            run=k_,
            steps=int(steps),
            sb=list(C.SB),
            img=C.IMG,
            n=C.n,
            n_a=int(learner.N_A),
            eps=float(learner.EPS),
            say_tie=float(SAY_TIE),
            food=float(FOOD),
            v6=v6_,
            day=int(day),
            mem=int(mem),
            replay=int(replay),
            vstamp=int(C.STAMP),
            opt={k2_: str(v2_) for k2_, v2_ in OPT.items()},
            world_sha16=source_sha()[:16].upper(),
            device=str(dev),
            torch=torch.__version__,
        )

    @classmethod
    def step(C, t):
        """A new step begins."""
        C.t, C.j = int(t), int(t) - C.a
        assert 0 <= C.j < C.N, ("vrec: row out of the ring", t, C.a)
        C.qf = C.qh = C.qn = C.qq = None

    @classmethod
    def put(C, k, x, sel=True):
        """One row of key k for this step: x of the sample bodies (sel) or x as given. Copied now, so a later change
        of x does not reach it."""
        if not torch.is_tensor(x):
            return
        x = x.detach()
        if sel:
            if x.dim() == 0 or x.shape[0] != C.n:
                C.skip.add(k)
                return
            x = x[C.sel]
        ring = C.ring.get(k)
        if ring is None:
            kind = (
                (torch.uint8 if C.IMG == "u8" else torch.float16)
                if k == "img"
                else torch.int16
                if k in C.I16
                else torch.float16
                if k in C.F16
                else torch.bool
                if x.dtype == torch.bool
                else torch.float32
                if x.is_floating_point()
                else torch.int32
            )
            ring = C.ring[k] = torch.zeros((C.N,) + tuple(x.shape), dtype=kind, device=dev)
            C.w[k] = bytearray(C.N)
        ring[C.j].copy_(x)
        C.w[k][C.j] = 1

    @classmethod
    def reward0(C, world, r, af, ap, died, e0, lp6):
        """The parts of this step's reward: food, reset, effort, progress, fatigue."""
        for k_, v_ in (
            ("r_body", r),
            ("af", af),
            ("ap", ap),
            ("died", died),
            ("e0", e0),
            ("lp6", lp6),
            ("v6ea", getattr(world, "v6ea", None)),
            ("v6fd", getattr(world, "v6fd", None)),
        ):
            C.put(k_, v_)

    @classmethod
    def frame(C, world, senses, s2, nov):
        """The frame the next action is chosen on: its Q, the body's state, the heard words and what they recall."""
        C.live = False
        img = senses.img[C.sel]
        C.put("img", (img.float().clamp(0, 1) * 255).round() if C.IMG == "u8" else img, False)
        C.put("imgclip", ((img < 0) | (img > 1)).flatten(1).sum(1), False)
        for k_, v_ in (("q0", s2.get("q0")), ("qf", C.qf), ("qh", C.qh), ("qn", C.qn), ("qq", C.qq), ("q", s2["q"])):
            C.put(k_, v_[:, 0] if torch.is_tensor(v_) else None)
        for k_ in (
            "energy",
            "hyd",
            "F",
            "otc",
            "oact",
            "lk",
            "lkk",
            "odone",
            "nbuf",
            "nown",
            "s2own",
            "cgw",
            "c4ma",
            "c4mh",
        ):
            C.put(k_, getattr(world, k_, None))
        nb, H = world.nbuf[C.sel], world.nH[C.sel]
        C.put(
            "recall", H.gather(1, nb.clamp(min=0)[..., None].expand(-1, -1, H.shape[2])) * (nb >= 0)[..., None], False
        )
        C.put("nov", nov)
        C.qf = C.qh = C.qn = C.qq = None

    @classmethod
    def before(C, gen):
        """Notes the state of the random stream before the brain chooses."""
        C.g0 = gen.get_state()

    @classmethod
    def chose(C, qs2, a2, gen):
        """The Q chosen from, the choice, and was it a try: the brain's two draws are made again from the state
        before, on a generator of this class, and written only when that generator then stands where the run's own
        stands."""
        C.put("qs2", qs2[:, 0])
        C.put("araw", a2)
        C.g2 = C.g2 or torch.Generator(device=dev)
        C.g2.set_state(C.g0)
        # as torch.multinomial draws one sample
        torch.empty(C.n, qs2.shape[-1], dtype=qs2.dtype, device=dev).exponential_(1, generator=C.g2)
        coin = torch.rand(qs2.shape[:2], generator=C.g2, device=dev)[:, 0] < learner.EPS
        if torch.equal(C.g2.get_state(), gen.get_state()):
            C.put("xpl", coin)
        else:
            C.skip.add("xpl")

    @classmethod
    def pre_v1c(C, world, r):
        """Before the caregiver's turn."""
        C.put("r_pre", r)
        C.put("pay", getattr(world, "pay11p", None))
        C.put("c6h0", world.c6h)
        C.s2n0 = world.s2n[C.sel, :2].clone()

    @classmethod
    def post_v1c(C, world, r, gp6):
        """After the caregiver's turn: what was said, heard and paid."""
        C.put("r_v1c", r)
        C.put("gp6", gp6)
        d_ = world.s2n[C.sel, :2] - C.s2n0
        C.put("ntry", d_[:, 0], False)
        C.put("nsaid", d_[:, 1], False)
        C.put("said", world.s2own)
        C.put("c6h", world.c6h)
        C.put("c6clp", getattr(world, "c6clp", None))

    @classmethod
    def td(C, t, r, a2, a2b, qs2, dlt, gam):
        """The reward, the choice and the error of this step."""
        if C.REC:
            for k_, v_ in (("r", r), ("aw", a2), ("ab", a2b), ("dlt", dlt), ("gam", gam)):
                C.put(k_, v_)
        if C.STAMP:
            C.slog[t].copy_(C.st4(qs2, a2b))

    @classmethod
    def night(C, t, k):
        """Which moments the night replayed."""
        C.nights.append((int(t), k[C.sel].to(torch.int16)))

    @staticmethod
    def _mixed(b, m):
        """b int64 [N] (32 bits of each value), m int64 [2, N] (the place, mixed) -> [2, N]"""
        z = b ^ m
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        return z ^ (z >> 16)

    @classmethod
    def _places(C, a, b):
        """A different odd-looking number for each place a..b, so that order counts in a stamp."""
        return (torch.arange(a, b, dtype=torch.int64, device=dev) * torch.tensor(C.K, device=dev)[:, None]) & 0xFFFFFFFF

    @classmethod
    def pair(C, x, chunk=1 << 22):
        """Two int64 stamps of x's bits, in parts; order counts, and so do +0 / -0."""
        x = x.detach().contiguous().reshape(-1)
        v = x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[x.element_size()])
        out = torch.zeros(2, dtype=torch.int64, device=dev)
        for a in range(0, v.numel(), chunk):
            b = v[a : a + chunk].long() & 0xFFFFFFFF
            out += C._mixed(b, C._places(a + 1, a + 1 + b.numel())).sum(1)
        return out

    @classmethod
    def st4(C, q, a):
        """The stamps of this step: two of Q's bits, two of the choice."""
        q = q.detach().contiguous().reshape(-1)
        b = torch.cat([q.view(torch.int32), a.to(torch.int32)]).long() & 0xFFFFFFFF
        if C.mix is None:
            C.mix = C._places(1, 1 + b.numel())
        z = C._mixed(b, C.mix)
        return torch.cat([z[:, : q.numel()].sum(1), z[:, q.numel() :].sum(1)])

    @classmethod
    def wstamp(C, t, kind, br, world):
        """The stamps of the weights and of the memory of names. kind 0 at a checkpoint, 1 before the night's replay,
        2 after it."""
        C.wst.append((int(t), int(kind), torch.stack([C.pair(br.W), C.pair(world.nH), C.pair(world.nHc)])))

    @classmethod
    def tail(C, t, br, world):
        """The end of a step: a stamp at a checkpoint, and a file when the ring is full."""
        if C.STAMP and t in CKPT:
            C.wstamp(t, 0, br, world)
        last = t == C.steps or t == L12R_STOP
        if t % C.N == 0 or last:
            C.flush(t, last)

    @classmethod
    def flush(C, upto, wait):
        """The rows a..upto go to the host now; the file of the part before is written now. wait: this part's file
        too."""
        if upto >= C.a:
            m = upto - C.a + 1
            tens = {k_: v_[:m] for k_, v_ in C.ring.items()}
            if C.slog is not None:
                tens["stamp"] = C.slog[C.a : upto + 1]
            if C.nights:
                tens["night_k"] = torch.stack([k_ for _, k_ in C.nights])
            if C.wst:
                tens["wstamp"] = torch.stack([v_ for _, _, v_ in C.wst])
            meta = dict(
                C.meta,
                t0=C.a,
                t1=int(upto),
                wrote={k_: bytes(v_[:m]) for k_, v_ in C.w.items()},
                skipped=sorted(C.skip),
                night_t=[t_ for t_, _ in C.nights],
                wstamp_t=[[t_, k_] for t_, k_, _ in C.wst],
            )
            host, ev = C._to_host(tens)
            C._write()
            C.pend = (host, ev, C.out / f"vrec_t{C.a}_{int(upto)}.pt", meta)
            C.nights, C.wst, C.a = [], [], int(upto) + 1
            for v_ in C.w.values():
                v_[:] = bytes(C.N)
        if wait:
            C._write()

    @classmethod
    def _to_host(C, tens):
        """Starts the copy of some tensors to the host."""
        if dev.type != "cuda":
            return {k_: v_.clone() for k_, v_ in tens.items()}, None
        bank, out = C.host[C.bank], {}
        C.bank ^= 1
        for k_, v_ in tens.items():
            if k_ in C.ring:  # a pinned buffer of the ring's size per key and bank, made once
                if k_ not in bank:
                    bank[k_] = torch.empty(tuple(C.ring[k_].shape), dtype=v_.dtype, pin_memory=True)
                out[k_] = bank[k_][: v_.shape[0]]
                out[k_].copy_(v_, non_blocking=True)
            else:  # the small ones: stamps, nights
                out[k_] = v_.to("cpu", non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return out, ev

    @classmethod
    def _write(C):
        """Writes the part whose copy is done."""
        if C.pend is None:
            return
        host, ev, path, meta = C.pend
        C.pend = None
        if ev is not None:
            ev.synchronize()
        doc = dict(meta=meta, **{k_: v_.clone() for k_, v_ in host.items()})
        with open(path, "xb") as fh_:
            torch.save(doc, fh_)


def source_sha():
    """One sha256 over the world's own files, in the order of their names."""
    import hashlib

    whole = hashlib.sha256()
    for file in sorted(Path(__file__).resolve().parent.glob("*.py")):
        whole.update(file.read_bytes())
    return whole.hexdigest()
