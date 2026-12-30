"""Opens a saved state and puts it back exactly, for tests. The file on disk is only read. The options the run was
started with must stand in sys.argv before this file is imported (observe.py sees to that)."""

import hashlib
import pickle
import torch
import types
from pathlib import Path
from . import brain, body, cache, caregiver, knobs, record, recorder, run, state, trial, words, world
from .knobs import LIFE_GLOBALS, V6, V6LOG
from .options import DATA, dev
from .record import ckpt_rebuild, ckpt_vars, every_name, state_digest

MODULES = (state, knobs, cache, trial, world, body, recorder, brain, words, caregiver, record, run)
# names that may differ from the save: the size of a small population; two rules of praise and one of listening that
# this text was cut without (they act on learning, and nothing is learned in a test)
SMALL, CUT = {"NM_Q"}, {"WHPR", "WHSK", "WHLS"}
PLACES = {"SCBANK", "BBBANK", "NMBANK"}  # where the sound banks lie (their sha256 is compared)
TABLES = {"OPT", "RS_FREE"}  # the options themselves, and a list made from them


def put(name, value):
    """Sets a name of the package in every module that has it."""
    for module in MODULES:
        if name in vars(module):
            setattr(module, name, value)


class _Reader(pickle.Unpickler):
    """Reads plain data and tensors. A class of a program that is not here becomes an empty network of that name."""

    def find_class(self, module, name):
        """The class a save names."""
        if module.split(".")[0] in ("torch", "collections", "numpy", "_codecs") or module in (
            "builtins",
            "__builtin__",
        ):
            return super().find_class(module, name)
        return type(name, (torch.nn.Module,), {})


def read(path):
    """The content of a save, on the processor."""
    reader = types.ModuleType("reader")
    reader.__dict__.update({key: value for key, value in vars(pickle).items() if not key.startswith("__")})
    reader.Unpickler = _Reader
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=reader)


def to_card(root):
    """Moves a nested state to the card. Every storage moves once, so tensors that shared memory still share it, and a
    tensor or tuple met twice stays one object; random streams are made anew in the same state."""
    storages, moved, seen = {}, {}, set()

    def tensor(old):
        if id(old) not in moved:
            storage = old.untyped_storage()
            if storage.data_ptr() not in storages:
                storages[storage.data_ptr()] = storage.to(device=dev)
            new = torch.empty(0, dtype=old.dtype, device=dev)
            new.set_(storages[storage.data_ptr()], old.storage_offset(), old.shape, old.stride())
            moved[id(old)] = (old, new)
        return moved[id(old)][1]

    def go(x):
        if isinstance(x, torch.nn.Parameter):
            x.data = tensor(x.data)
            return x
        if torch.is_tensor(x):
            return tensor(x)
        if isinstance(x, torch.Generator):
            if x.device.type == "cpu":
                return x
            if id(x) not in moved:
                new = torch.Generator(device=dev)
                new.set_state(x.get_state())
                moved[id(x)] = (x, new)
            return moved[id(x)][1]
        if isinstance(x, tuple):
            if id(x) not in moved:
                moved[id(x)] = (x, type(x)(*map(go, x)) if hasattr(x, "_fields") else tuple(map(go, x)))
            return moved[id(x)][1]
        if id(x) in seen:
            return x
        if isinstance(x, dict):
            seen.add(id(x))
            for key in list(x):
                x[key] = go(x[key])
        elif isinstance(x, list):
            seen.add(id(x))
            x[:] = [go(one) for one in x]
        elif isinstance(x, torch.nn.Module):
            seen.add(id(x))
            for key, value in list(vars(x).items()):
                if key in ("_parameters", "_buffers", "_modules"):
                    go(value)
                else:
                    setattr(x, key, go(value))
        return x

    return go(root)


def check_cortex(old):
    """The three layers inside an older save hold the weights of data/cortex.pt."""
    file = torch.load(DATA / "cortex.pt", map_location="cpu", weights_only=True)
    for k, layer in enumerate(old):
        norm = layer._modules["bn"]._buffers
        for name, value in (("w", layer._buffers["w"]), ("mean", norm["running_mean"]), ("var", norm["running_var"])):
            assert torch.equal(value.cpu(), file[f"{name}{k}"]), f"the save was made with another cortex: {name}{k}"


class Saved:
    """A saved state, opened. reset() puts everything back to the moment of the save, as often as needed."""

    def __init__(self, path, index):
        """path the .pt file, index the content of the .json next to it."""
        self.path, self.sha = Path(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert self.sha == index["sha256"], "the save is not the file its .json was written for"
        if dev.type != "cpu":
            run.compile_paths()
        saved = read(path)
        self.head = saved["head"]
        assert self.head == index["head"], "the save and its .json differ"
        assert self.head["torch"] == torch.__version__, f"the save needs torch {self.head['torch']}"
        now = every_name()
        differ = {key for key, value in saved["gscal"].items() if key in now and now[key] != value}
        differ -= CUT | PLACES
        assert differ <= SMALL, f"other options than those of the save: {sorted(differ - SMALL)}"
        for key in differ:
            put(key, saved["gscal"][key])
        differ = [
            key
            for key, was in saved["gdig"].items()
            if key in now and key not in TABLES and state_digest(now[key]) != was
        ]
        assert not differ, f"other tables than those of the save: {differ}"
        random = saved["rng"]
        saved = {key: saved[key] for key in ("objs", "args", "life", "dig")}
        if dev.type != "cpu":
            saved = to_card(saved)
        for key, value in saved["life"].items():
            put(key, value)
        digests = dict(
            objs={key: state_digest(value) for key, value in saved["objs"].items()},
            args=state_digest(saved["args"]),
            life=state_digest({key: every_name()[key] for key in LIFE_GLOBALS}),
        )
        assert digests == saved["dig"], "the state read back is not the state that was saved"
        if "net" in saved["objs"]["senses"]:
            check_cortex(saved["objs"]["senses"].pop("net"))
        objs = {}
        kinds = dict(world=world.World, br=knobs.learner.Brain, senses=body.Senses)
        for key, value in saved["objs"].items():
            objs[key] = object.__new__(kinds[key])
            vars(objs[key]).update(value)
        ckpt_rebuild(objs)
        torch.set_rng_state(random)
        self.world, self.br, self.senses, self.args = objs["world"], objs["br"], objs["senses"], saved["args"]
        self.snapshot()

    def roots(self):
        """Everything a test may touch."""
        objs = dict(world=vars(self.world), br=vars(self.br), senses=ckpt_vars("senses", self.senses))
        return dict(objs, args=self.args, v6=dict(V6=V6, V6LOG=V6LOG), life={k: every_name()[k] for k in LIFE_GLOBALS})

    def digest(self):
        """One sha256 of the bodies, the world and the options that can move."""
        return state_digest({key: value for key, value in self.roots().items() if key != "life"})

    def snapshot(self):
        """Keeps a copy of every tensor, list, dict and random stream that can be reached."""
        copies, seen = [], set()

        def walk(x):
            if id(x) in seen:
                return
            seen.add(id(x))
            if torch.is_tensor(x):
                copies.append((x, x.detach().clone()))
            elif isinstance(x, torch.Generator):
                copies.append((x, x.get_state()))
            elif isinstance(x, dict):
                copies.append((x, dict(x)))
                for one in list(x.values()):
                    walk(one)
            elif isinstance(x, (list, tuple)):
                if isinstance(x, list):
                    copies.append((x, list(x)))
                for one in x:
                    walk(one)

        roots = self.roots()
        roots["senses"] = vars(self.senses)
        walk(roots)
        self.copies, self.random, self.keep = copies, torch.get_rng_state().clone(), roots
        self.life = dict(roots["life"])

    def reset(self):
        """Everything as it was at the last snapshot."""
        with torch.no_grad():
            for key, value in self.life.items():
                put(key, value)
            for x, copy in self.copies:
                if torch.is_tensor(x):
                    assert x.shape == copy.shape and x.dtype == copy.dtype, "a test changed the size of a tensor"
                    x.copy_(copy)
                elif isinstance(x, torch.Generator):
                    x.set_state(copy)
                elif isinstance(x, dict):
                    x.clear()
                    x.update(copy)
                else:
                    x[:] = copy
        torch.set_rng_state(self.random)

    def file_unchanged(self):
        """Is the file on disk still the one that was opened?"""
        return hashlib.sha256(self.path.read_bytes()).hexdigest() == self.sha
