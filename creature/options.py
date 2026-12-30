"""The command line, the folders of the pack and the device: read once, used by every module."""

import os
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# Options come as name=value words on the command line; a word @FILE stands for the words in that file. GLOSSARY.md
# says what the short names mean.
sys.argv[1:] = [
    word
    for given in sys.argv[1:]
    for word in (Path(given[1:]).read_text(encoding="utf-8").split() if given.startswith("@") else [given])
]
OPT = dict(word.split("=", 1) for word in sys.argv[1:] if "=" in word)


def device():
    """The card gpu=k (else the environment variable CREATURE_GPU, else 0), or the processor when there is no card."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    k = int(OPT.get("gpu", os.environ.get("CREATURE_GPU", 0)))
    if not 0 <= k < torch.cuda.device_count():
        raise SystemExit(f"gpu={k}: there are only {torch.cuda.device_count()} cards")
    return torch.device(f"cuda:{k}")


dev = device()
if dev.type == "cpu":
    OPT["compile"] = "0"  # compiling on the processor needs a C++ compiler; the card run compiles
