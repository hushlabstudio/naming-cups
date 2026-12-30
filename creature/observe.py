"""A test on a saved run: the bodies are asked "what is it?" about one cup after another, nothing is learned, and
every answer is written down.

    python -m creature.observe SAVE.pt --out NAME [--scene words|swaps] [--steps 1600] [--gpu K]

words   one scene with the bodies' own five weights. For every answer the five cues of all words are kept, and other
        sets of five numbers choose again from the same cues. A second scene is then played with the best fixed set.
swaps   three scenes: the own weights, those of the neighbour body, and the own ones in a shuffled order.
NAME.json holds the counts, NAME.npz the answers and the arrays that score.py reads."""

import argparse
import json
import os
import sys
from pathlib import Path


def options_of(index):
    """The options of a saved run, for this pack: the sound banks are read from data/, and the options of three rules
    this text was cut without are left out (see restore.CUT). Returns (options, those left out)."""
    keep, left = [], []
    for word in index["head"]["argv"]:
        name, _, value = word.partition("=")
        if name in ("scbank", "bbbank", "nmbank"):
            word = f"{name}=data/{value.replace(chr(92), '/').rpartition('/')[2]}"
        (left if name in ("whpr", "whsk", "whls", "gpu") else keep).append(word)
    return keep, left


def main():
    """Reads the command line, opens the save and plays the scenes."""
    ask = argparse.ArgumentParser(description="ask the bodies of a saved run for names")
    ask.add_argument("save")
    ask.add_argument("--out", required=True, help="NAME: writes NAME.json and NAME.npz")
    ask.add_argument("--scene", choices=("words", "swaps"), default="words")
    ask.add_argument("--steps", type=int, default=1600)
    ask.add_argument("--gpu", type=int, default=0, help="which card; -1 the processor")
    given = ask.parse_args()
    files = [Path(given.out + end) for end in (".json", ".npz")]
    assert not any(file.exists() for file in files), "the output is there already"
    index = json.loads(Path(given.save).with_suffix(".json").read_text(encoding="utf-8"))
    if given.gpu < 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    options, left = options_of(index)
    # the modules of the pack read their options from here when they are imported, so the imports come after it
    sys.argv = [sys.argv[0], *options, f"gpu={max(given.gpu, 0)}"]
    import numpy as np
    from .restore import Saved
    from .scenes import play

    saved = Saved(given.save, index)
    print(f"opened: step {saved.head['step']}, {saved.world.n} bodies, options left out: {left}", flush=True)
    counts, arrays = play(saved, given.scene, given.steps)
    np.savez_compressed(files[1], **arrays)
    doc = dict(scene=given.scene, steps=given.steps, step=saved.head["step"], left_out=left, save=saved.sha, **counts)
    files[0].write_text(json.dumps(doc), encoding="utf-8")
    print("OBSERVE DONE", *files)


if __name__ == "__main__":
    main()
