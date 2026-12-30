"""Results that are asked for more than once in a step are kept and handed out again. The values are the same with
and without it; only the number of calls changes."""

import torch
from .knobs import SPD, dev


class _Memo:
    """The last value of a function of tensors, found again by the tensors' identity and version. Every call returns
    a clone. At most 8 entries."""

    def __init__(self):
        """d: name -> (inputs, their versions, the result)."""
        self.d = {}

    def get(self, name, keys, fn):
        """fn(), or a clone of its last result when the inputs are unchanged."""
        e = self.d.get(name)
        if (
            e is not None
            and len(e[0]) == len(keys)
            and all(k0 is k and v0 == k._version for (k0, v0), k in zip(e[0], keys))
        ):
            return e[1].clone()
        r = fn()
        if len(self.d) >= 8:
            self.d.clear()
        self.d[name] = (tuple((k, k._version) for k in keys), r)
        return r.clone()


_MEMO = _Memo()


class _BATCH:
    """What one v1c_step has gathered; empty outside it (a class, so no save sees it)."""

    on, pick, clips = False, None, []


class _Late:
    """stands for the heard plans of a clip that is still to be played"""

    def __init__(self):
        """todo: what has to be done once the clip was heard."""
        self.todo = []


def _then(ph, fn):
    """fn(ph) now, or when the clip has been heard"""
    ph.todo.append(fn) if isinstance(ph, _Late) else fn(ph)


class _KEPT:
    """The kept results (a class, so no save sees them). d: functions of the world, dropped after every step; pic:
    functions of a picture."""

    d, pic, cst, bad = {}, {}, {}, 0


def _live():
    """Are results kept now? Not while a function is being compiled."""
    return not torch.compiler.is_compiling() and SPD  # in this order, so that a traced frame never depends on SPD


def _keep(store, name, tens, plain, fn):
    """fn(), or its last result when the inputs are the same objects at the same version. The caller only reads it; a
    kept result that somebody wrote to is dropped and counted in _KEPT.bad."""
    e = store.get(name)
    if (
        e is not None
        and e[1] == plain
        and len(e[0]) == len(tens)
        and all(k0 is k and v0 == k._version for (k0, v0), k in zip(e[0], tens))
    ):
        if all(k._version == v0 for k, v0 in e[3]):
            return e[2]
        _KEPT.bad += 1
    r = fn()
    store[name] = (
        tuple((k, k._version) for k in tens),
        plain,
        r,
        tuple((k, k._version) for k in (r if isinstance(r, tuple) else (r,)) if torch.is_tensor(k)),
    )
    return r


def _calm(w):
    """Is no observer's switch set? (The functions that read them are kept in the run only.)"""
    return w.apo is None and w.bso is None and w.npo is None


def _ar(n):
    """torch.arange(n) on the run's device, made once (read only)"""
    if not _live():
        return torch.arange(n, device=dev)
    k = _KEPT.cst.get(n)
    if k is None:
        k = _KEPT.cst[n] = torch.arange(n, device=dev)
    return k


def _lg(x):
    """x.long() for a counter; a bool mask is added as it is (the same integers)."""
    return x if x.dtype is torch.bool else x.long()


def _ph_is(w, k):
    """Is the frame shown now in phase k?"""
    if not _live():
        return w._ophase() == k
    p = w._ophase()
    return _keep(_KEPT.d, ("ph", k), (p,), None, lambda: p == k)


def _looks(w):
    """The set of kind * 16 + frame over the bodies in a look now."""
    return _keep(
        _KEPT.d, "looks", (w.lk, w.lkk), None, lambda: frozenset(torch.where(w.lk >= 0, w.lkk * 16 + w.lk, -1).tolist())
    )


def _on(w, kk, lk, kind, frame):
    """The bodies in frame k of a look of this kind, None when there is none."""
    return (kk == kind) & (lk == frame) if kind * 16 + frame in _looks(w) else None


def _qd_bad(w, keys, nq):
    """How many bodies differ from the first of their quad, summed over keys."""
    one, some = {}, []
    for k_ in keys:
        x_ = getattr(w, k_)
        if x_.dim() == 1:
            one.setdefault(x_.dtype, []).append(x_)
        else:
            x_ = x_.reshape(4, nq, -1)
            some.append((x_ != x_[0:1]).any(-1))
    nd = torch.stack(some).sum() if some else torch.zeros((), dtype=torch.long, device=dev)
    for xs in one.values():
        x_ = torch.stack(xs).view(len(xs), 4, nq)
        nd = nd + (x_ != x_[:, 0:1]).sum()
    return nd
