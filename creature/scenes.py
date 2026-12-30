"""The scenes of observe.py. Every look is the same question, "what is it?", about a cup the head turns to. The
memories and the weights are put back after every step, so nothing is learned from one look for the next."""

import itertools
import time
import torch
from . import brain, cache, caregiver, knobs, words
from .knobs import FSPA, NM_NP, NM_PERM, V1_EDGE, dev, food_val
from .restore import put

COLUMNS = ("body", "tick", "cup", "right", "said", "heard", "told_right", "told_wrong", "place")
CUES = ("similarity", "times heard", "share fed here", "times not fed here", "times told here")
SEED = 1221
# the sets of five numbers that are tried, written down before any result was seen
GRID = tuple((1.0, *rest) for rest in itertools.product((-1.0, 0.0, 1.0), repeat=4))  # 81 fixed sets
SIMILARITY, EQUAL = (1.0, 0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, -1.0, 1.0)
N_RANDOM = 8  # random positive sets per body
MISMATCH = 0.001  # the share of answers that may differ when a choice is made again from its cues
MEMORIES = ("nH", "nHc", "v2bh", "v2bn")  # what was heard with what in view, and what was heard just now
LEARNED = ("wh", "wtL", "wtN", "whtd")  # the five weights, and the counts behind the last three cues


class Scene:
    """One condition: the saved state, set to the same calm start for every body, then step after step."""

    def __init__(self, saved, weights=None):
        """weights [n, 5] stand in for the bodies' own."""
        saved.reset()
        self.saved, self.world, self.br, self.senses = saved, saved.world, saved.br, saved.senses
        world = self.world
        for store in (cache._KEPT.d, cache._KEPT.pic, cache._MEMO.d):
            store.clear()
        put("C4BQ", torch.zeros(world.n, dtype=torch.long, device=dev))  # every question is "what"
        self.act = saved.args["a"]
        world.t2am.zero_()
        world.energy.fill_(0.5)
        world.F.zero_()
        self.senses.gen = world.pgen
        # the clock stands at the start of the silence, and every look is a question
        world.scfz, world.nt87, world.apo = True, int(V1_EDGE[4]), (None, 5)
        world.tkd = torch.zeros_like(world.tkd)
        # an answer from the last steps of the run is not learned here
        world.wtfl.zero_(), world.wtpy.zero_(), world.wtr.fill_(-1)
        self.fresh = torch.zeros(world.n, dtype=torch.bool, device=dev)  # has a look begun inside this scene?
        self.told = torch.zeros(world.n, NM_NP, 2, dtype=torch.long, device=dev)
        self.tick, self.rows = 0, []
        if weights is not None:
            world.wh.copy_(weights)
        self.fixed = {name: getattr(world, name).clone() for name in MEMORIES + LEARNED}
        self.fixed_brain = self.br.W.clone(), world.qhw.clone()

    def step(self):
        """One step of the run without learning. On frames 3 and 4 of a look the body says the name."""
        world, n = self.world, self.world.n
        world.energy, world.F = torch.full_like(world.energy, 0.5), torch.zeros_like(world.F)
        s = brain.feed_all(self.br, self.senses, world, self.saved.args["alive1"], self.act)
        q = brain.say2_mask(world, s["q"])
        act, _ = brain.say2_split(world, brain.say2_tie(world, q, self.br.act(q, world.gen, False)[:, 0]))
        lk, asks, what = world.lk.clone(), world.lkk == 5, world.c6q == 0
        answers = asks & (lk >= 3) & (lk <= 4)
        act = torch.where(answers, 6, act)
        world.sysl = torch.where(answers, 0, world.sysl)
        cup = world.nref.gather(1, world.nT.clamp(min=0)[:, None])[:, 0]
        body, right = torch.arange(n, device=dev), NM_PERM[cup]
        heard, place = world.nHc[body, right].clone(), (world.nH[body, right, 12:15] ** 2).sum(1)
        phase, energy = world._ophase(), world.energy.clone()
        caregiver.v1c_step(world, self.senses.img, int(V1_EDGE[4]), act, torch.zeros(n, device=dev))
        self.fresh = self.fresh | (asks & (lk == 0))
        pick = torch.nonzero(asks & what & (lk == 3) & self.fresh)[:, 0]
        if len(pick):
            said = torch.where(world.c6ns[pick] > 0, world.c6clp[pick], -1)
            told = self.told[pick, right[pick]]
            row = [pick, torch.full_like(pick, self.tick), cup[pick], right[pick], said, heard[pick], *told.T]
            self.rows.append(torch.stack([one.double() for one in (*row, place[pick])], 1))
        pick = torch.nonzero(asks & what & (lk == 5) & self.fresh & ~world.c6ok & (world.c6ph >= 0))[:, 0]
        if len(pick):
            self.told[pick, world.c6ph[pick], (world.c6ph[pick] != right[pick]).long()] += 1
        for name in MEMORIES:
            getattr(world, name).copy_(self.fixed[name])
        ate = world.step(act)[2]
        # what a bite was worth minus what was expected of the cup, as in run.py
        gain = ate.float() * food_val(energy, FSPA == 2) - world.tka
        world.tkd = torch.where((act == 3) & (phase == 3), gain, world.tkd * 0.95)
        self.act = act
        self.tick += 1

    def table(self):
        """[looks, 9] the looks so far (COLUMNS). Stops when something that had to stay the same has moved."""
        moved = [name for name in MEMORIES + LEARNED if not torch.equal(getattr(self.world, name), self.fixed[name])]
        same = torch.equal(self.br.W, self.fixed_brain[0]) and torch.equal(self.world.qhw, self.fixed_brain[1])
        assert not moved and same, f"learned during a test: {moved}"
        return torch.cat(self.rows).cpu() if self.rows else torch.zeros(0, len(COLUMNS), dtype=torch.float64)


class Listener:
    """Stands around the head that chooses the word (words.wh_choose) and notes, per body, the cues and the
    candidates of every choice of this step. The choice itself is not touched."""

    def __init__(self):
        """now: body -> its choices on this step, each (cues [words, 5], candidates [words], the word)."""
        self.now, self.last = {}, None
        self.pick, self.choose = caregiver.say2_pick, words.wh_choose

    def __enter__(self):
        """Puts the two functions in place."""

        def choose(cues, weights, candidates, u, e):
            out = self.choose(cues, weights, candidates, u, e)
            assert self.last is None, "one choice at a time"
            self.last = [one.detach().cpu().clone() for one in (cues, candidates, out[0])]
            return out

        def pick(world, b, img):
            self.last = None
            out = self.pick(world, b, img)
            if self.last is not None:
                bodies = b[world.wtcur[b] >= 0].tolist()
                assert len(bodies) == len(self.last[2])
                for k, body in enumerate(bodies):
                    if body < knobs.NM_Q:
                        self.now.setdefault(body, []).append((self.last[0][k], self.last[1][k], int(self.last[2][k])))
            self.last = None
            return out

        caregiver.say2_pick, words.wh_choose = pick, choose
        return self

    def __exit__(self, *error):
        """Takes them out again."""
        caregiver.say2_pick, words.wh_choose = self.pick, self.choose


def listen(scene, steps, note):
    """Plays a scene and joins every answer of arm I to the choice it came from: the last one on that step with the
    same word. An answer counts when the right word was heard before and something was said."""
    found = {key: [] for key in ("body", "tick", "cup", "right", "said", "cues", "candidates")}
    lost, began = 0, time.time()
    with Listener() as ear:
        for step in range(steps):
            ear.now, had = {}, len(scene.rows)
            scene.step()
            for line in [one for block in scene.rows[had:] for one in block.tolist()]:
                body, tick, cup, right, said, heard = (int(one) for one in line[:6])
                if body >= knobs.NM_Q or heard == 0 or said < 0:
                    continue
                choices = [one for one in ear.now.get(body, []) if one[2] == said]
                if not choices:
                    lost += 1
                    continue
                for key, value in zip(found, (body, tick, cup, right, said, *choices[-1][:2])):
                    found[key].append(value)
            if (step + 1) % 400 == 0:
                print(f"  {note}: step {step + 1}, {time.time() - began:.0f} s", flush=True)
    out = {key: torch.tensor(found[key], dtype=torch.long) for key in ("body", "tick", "cup", "right", "said")}
    out["cues"] = torch.stack(found["cues"]) if found["cues"] else torch.zeros(0, NM_NP, 5)
    out["candidates"] = torch.stack(found["candidates"]) if found["candidates"] else torch.zeros(0, NM_NP).bool()
    return out, lost


def choose_again(looks, weights):
    """[looks] the word that the weights [looks, 5] choose from the kept cues; a tie goes to the smallest number."""
    out = [torch.zeros(0, dtype=torch.long)]
    for at in range(0, len(looks["body"]), 2048):
        cues, some, wt = (one[at : at + 2048].to(dev) for one in (looks["cues"], looks["candidates"], weights))
        out.append(words.wh_choose(cues, wt, some, None, 0)[0].cpu())
    return torch.cat(out)


def per_body(body, right, bodies):
    """The mean over the bodies of the share of right answers; bodies without an answer are left out."""
    shares = [int(right[body == one].sum()) / int((body == one).sum()) for one in bodies if bool((body == one).any())]
    return sum(shares) / len(shares) if shares else None


def settled(cues):
    """[5] where the learning rule of the five weights would come to rest if the food did not depend on the word:
    the solution of A w = b, with A the mean of v v' / (|v|^2 + 0.1) and b the mean of v / (|v|^2 + 0.1) over the
    spoken words' cues v. A tiny ridge keeps a cue that is always 0 at weight 0."""
    v = cues.double()
    size = 1 / ((v**2).sum(1) + 0.1)
    A = (size[:, None, None] * v[:, :, None] * v[:, None, :]).mean(0)
    b = (size[:, None] * v).mean(0)
    ridge = 1e-6 * float(A.trace()) / 5 + 1e-12
    return torch.linalg.solve(A + ridge * torch.eye(5, dtype=A.dtype), b).float()


def settled_choice(looks, front, first, rounds=20):
    """settled() for the words the own weights chose, and again for the words that this set chooses, until the words
    stay the same. Reads the front half of the bodies only. Returns (the first set, the last set)."""
    part = {key: value[front] for key, value in looks.items()}
    at, picks = torch.arange(len(part["body"])), first[front]
    if not len(at):
        return torch.zeros(5), torch.zeros(5)
    start = now = settled(part["cues"][at, picks])
    for _ in range(rounds):
        new = choose_again(part, now.expand(len(at), 5))
        if torch.equal(new, picks):
            break
        picks = new
        now = settled(part["cues"][at, picks])
    return start, now


def words_scene(saved, steps):
    """The scene "words": which other five numbers would have chosen as well as the bodies' own?"""
    own = saved.world.wh[: knobs.NM_Q].detach().cpu().float().clone()
    scene = Scene(saved)
    looks, lost = listen(scene, steps, "own weights")
    table, n, half = scene.table(), len(looks["body"]), knobs.NM_Q // 2
    body, right, front = looks["body"], looks["right"], looks["body"] < half
    same = lambda five: torch.tensor(five).expand(n, 5)  # noqa: E731
    sets = dict(own=own[body], zero=same((0.0,) * 5), similarity=same(SIMILARITY), equal=same(EQUAL))
    sets["mean"] = own[:half].mean(0).expand(n, 5)  # the mean of the front half
    said = choose_again(looks, sets["own"])
    wrong = int((said != looks["said"]).sum())
    assert wrong <= MISMATCH * n, f"{wrong} of {n} answers cannot be found again from their cues"
    # the fixed set that is best on the front half of the bodies; the first one of equals
    grid = torch.stack([choose_again(looks, same(five)) for five in GRID], 1)
    shares = [per_body(body[front], grid[front, k] == right[front], range(half)) for k in range(len(GRID))]
    best = max(range(len(GRID)), key=lambda k: (shares[k] or 0.0, -k))
    sets["fixed"] = same(GRID[best])
    for name, five in zip(("settled", "settled_again"), settled_choice(looks, front, said)):
        sets[name] = five.expand(n, 5)
    random = torch.rand(N_RANDOM, knobs.NM_Q, 5, generator=torch.Generator().manual_seed(SEED + 13))
    sets.update({f"random{k}": random[k][body] for k in range(N_RANDOM)})
    picks = {name: choose_again(looks, five) for name, five in sets.items()}
    # the best fixed set once more, in a scene of its own
    five = torch.tensor(GRID[best], dtype=saved.world.wh.dtype, device=dev).expand(saved.world.n, 5).contiguous()
    second = Scene(saved, five)
    looks2, lost2 = listen(second, steps, "the fixed set")
    again = choose_again(looks2, torch.tensor(GRID[best]).expand(len(looks2["body"]), 5))
    wrong2 = int((again != looks2["said"]).sum())
    assert wrong2 <= MISMATCH * len(looks2["body"]), f"{wrong2} answers of the second scene cannot be found again"
    parts = range(half), range(half, 2 * half)
    halves = lambda who, good: [per_body(who, good, part) for part in parts]  # noqa: E731
    share = {name: halves(body, pick == right) for name, pick in picks.items()}
    share["fixed_second_scene"] = halves(looks2["body"], looks2["said"] == looks2["right"])
    counts = dict(
        looks=n,
        looks_second=len(looks2["body"]),
        lost=[lost, lost2],
        not_found_again=[wrong, wrong2],
        fixed=GRID[best],
        right_front_back=share,
    )
    arrays = {key: value.numpy() for key, value in looks.items()}
    arrays |= dict(own=own.numpy(), cue_names=CUES, columns=COLUMNS, table=table.numpy())
    arrays |= dict(table_second=second.table().numpy(), grid=torch.tensor(GRID).numpy(), grid_picks=grid.numpy())
    arrays |= {f"pick_{name}": pick.numpy() for name, pick in picks.items()}
    return counts, arrays


def swaps_scene(saved, steps):
    """The scene "swaps": the same questions with the weights of the neighbour in the arm, or in a shuffled order."""
    own = saved.world.wh.clone()
    order = torch.rand(own.shape, generator=torch.Generator().manual_seed(SEED + 7)).argsort(1).to(dev)
    plans = dict(
        own=None, neighbour=own.view(4, -1, 5).roll(1, 1).reshape(-1, 5).clone(), shuffled=own.gather(1, order)
    )
    counts, arrays = {}, dict(columns=COLUMNS)
    for name, weights in plans.items():
        scene = Scene(saved, weights)
        for _ in range(steps):
            scene.step()
        table = scene.table()
        body, right, said, heard = (table[:, COLUMNS.index(key)] for key in ("body", "right", "said", "heard"))
        count = (body < knobs.NM_Q) & (heard > 0) & (said >= 0)
        share = per_body(body[count], (said == right)[count], range(knobs.NM_Q))
        counts[name] = dict(looks=int(count.sum()), right=share, right_word_never_heard=int((heard == 0).sum()))
        arrays[f"table_{name}"] = table.numpy()
        print(f"  {name}: {counts[name]}", flush=True)
    return counts, arrays


def play(saved, name, steps):
    """One of the two scenes, between two checks that the saved state came back as it was."""
    before = saved.digest()
    with torch.no_grad():
        out = dict(words=words_scene, swaps=swaps_scene)[name](saved, steps)
    put("C4BQ", None)
    saved.reset()
    assert saved.digest() == before and saved.file_unchanged(), "the saved state did not come back as it was"
    return out
