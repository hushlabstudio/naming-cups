"""python score.py LOOKS.npz 1 0 0 0 0      or      python score.py LOOKS.npz own

LOOKS.npz was written by creature/observe.py (scene "words"). For every answer it holds five cues for each of 56
words, which words were candidates, and the right word. Five numbers weigh the cues; the word with the largest sum is
chosen (a tie goes to the smallest word number). Printed first: for each of the four groups of bodies, how often it was
asked, how often it said a word and how often that word was right, as the scene was played with the bodies' own
weights (the given numbers do not change these counts). Then, for group I and the given weights: the share of right
words, as the mean share per body over the front half of the bodies and over the back half. "own" takes the five
weights each body has learned."""

import sys
import numpy as np

looks = np.load(sys.argv[1])
body, cues, right, own = (looks[name] for name in ("body", "cues", "right", "own"))
# one row per question; columns body, tick, cup, right word, said word (-1: silent), ...; group = body // group size
table = looks["table"].astype(np.int64)
for group, label in enumerate(("I", "Hs", "N", "I2")):
    rows = table[table[:, 0] // len(own) == group]
    spoke = rows[:, 4] >= 0
    print(f"group {label}: asked {len(rows)}, said {spoke.sum()}, right {(spoke & (rows[:, 4] == rows[:, 3])).sum()}")
weights = own[body] if sys.argv[2] == "own" else np.array([float(word) for word in sys.argv[2:7]], np.float32)[None]
total = sum(cues[:, :, k] * weights[:, k : k + 1] for k in range(5))
said = np.where(looks["candidates"], total, -np.inf).argmax(1)
for name, part in (("front", range(len(own) // 2)), ("back", range(len(own) // 2, len(own)))):
    share = [(said == right)[body == one].mean() for one in part if (body == one).any()]
    print(f"{name} half: {np.mean(share) if share else float('nan'):.4f} ({len(share)} bodies)")
