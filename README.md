This is purely a curiosity-driven experiment.

# Naming cups with examples and rewards

1024 simulated bodies sit in a small 3-D world with a scripted caregiver. The caregiver points at cups and names them,
asks "What is it?", and gives food for right answers. This pack holds the code, the data files to run it, and the
recorded answers of one full run (`example/`); it holds no saved state.

## The question

With their own five weights, what share of the "What is it?" questions does each group answer with the right cup name?
How does group I compare with groups Hs and N, and with its copy I2? On the back half of group I, how does the mean
share of right answers per body change when the recorded cues are weighed by similarity alone (`1 0 0 0 0`), or by the
set of five weights chosen on the front half, instead of each body's own weights?

The first two are read from the `group` lines of `score.py`, the third from its `back half` line and from the file
`NAME.json` that `creature.observe` writes (see below).

## The four groups

The 1024 bodies form four groups of 256. Each set of four bodies `i`, `i + 256`, `i + 512` and `i + 768` shares one row
of `data/genes.pt` (how far the bodies see, how well they see colours), one voice, and the draws that lay out the scenes
and the caregiver's looks. The starting weights of their networks, their choices of action and their word tries are
drawn for each body, so what the four see can drift apart during a run.

| Group | What the bodies hear from the caregiver |
|---|---|
| I | the right cup names, and the right colour, place, state and action words |
| Hs | as I, except: whenever one of the 12 cups of set B is named, the name is drawn at random from the 12 names of set B (so it is right 1 time in 12); colour, place, state and action words are drawn at random from their kind |
| N | no words in the caregiver's looks and answers; in a "Where is it?" question the cup's name is still said, but it is not stored in the memory of names |
| I2 | the same as I |

In every group, two cups are always given a wrong name; this is a check that no body can name them right.

## What changes during a run and what is fixed

- **Filled in during a run:** the memory of which view went with which heard word, the action network, and the five
  weights that choose among heard words. The five weights start at zero. When the food for an answer arrives (0 or 1),
  they are adjusted so that the said word's weighted sum comes closer to it; [METHODS](METHODS.md) gives the formula.
- **Fixed beforehand:** the visual features (trained without labels), the caregiver's script and voices, the rules that
  store words and compute the five cues, which words are candidates, and reflexes that are added to the action values.
  A reflex proposes the remembered word that fits the view best; for names, colours and places the five weights may
  put another heard word in its place.

Sound files are included for two seeds, 92247 and 92248, and both were used during development. The four bodies of a
set share the draws that lay out their scenes, so they are not independent of each other.

## Requirements

Python 3.12, PyTorch 2.11 and NumPy 2 are the versions used here. Install PyTorch for your machine (the build for your
CUDA card, or the processor build) as described on pytorch.org, then NumPy. The full run is meant for one CUDA card.
Every command is typed in the folder that holds this file.

## Result of one full run

Seed 92248, 72,000 steps, then 1600 steps of questions. The recorded answers are in `example/looks_92248.npz`, so these
numbers can be printed in a second, without a graphics card:

```sh
python score.py example/looks_92248.npz own
python score.py example/looks_92248.npz 1 0 0 0 0
```

| Group | Asked | Said a word | Right name |
|---|---|---|---|
| I | 16,557 | 16,296 | 7,629 |
| Hs | 16,557 | 16,296 | 1,144 |
| N | 16,557 | 0 | 0 |
| I2 | 16,557 | 16,296 | 7,967 |

| Group I, mean share of right words per body | Front half | Back half |
|---|---|---|
| each body's own five weights | 0.479 | 0.456 |
| similarity alone (`1 0 0 0 0`) | 0.893 | 0.862 |

The set that `creature.observe` chose on the front half, out of 81, was also `1 0 0 0 0`.

So the weights the bodies learned from food pick the right name about half as often as similarity alone does. **An open
question for anyone who likes a puzzle: what learning rule, run by each body on nothing but its own answers and food,
would do at least as well as similarity alone?** The five cues are enough for that: one set worked out afterwards from
the front half's records (`settled_again` in `example/looks_92248.json`) gets 0.865 on the back half. The cues, the
candidates and the right answer of every counted question are in the file, so an idea can be tried on them first.

On one 16 GB card (RTX 5060 Ti) the run took 5 hours 19 minutes and the questions 15 minutes.

## Check that it runs, without a graphics card

```sh
python -m creature.run @options_92248.txt steps=64 evs=1:2:3:4:1:1 dev=10 ckpt=64 tag=small
python -m creature.observe saves/ck_small_seed92248_t64.pt --out small --gpu -1 --steps 40
python score.py small.npz own
```

Without a CUDA card, `creature.run` uses the processor and does not compile. The words after the option file replace
the values in it:

- `steps=64`: the run is 64 steps long instead of 72,000.
- `evs=1:2:3:4:1:1`: the schedule squeezed to fit. The first four numbers are the steps at which the first four stages
  of the schedule end; the last two are the lengths of the last two stages. The body's calls start at the first edge
  and the caregiver's names at the second. `steps` must be at least the fourth number plus the last two plus 56.
- `dev=10`: before the run, each body walks and looks about at random for this many steps (200 if not given), and
  what it sees sets the scale of its senses. Fewer steps only save time. This has nothing to do with `--gpu -1`.
- `ckpt=64` saves the state at step 64; `tag=small` goes into the name of the saved file.
- In the second command, `--gpu -1` uses the processor, and `--steps 40` asks for 40 steps of questions (1600 if not
  given).

This only shows that the pieces fit together. The expected output of `score.py` ends with `nan (0 bodies)`: no body
of group I has an answer that counts (see "What `score.py` prints"). A processor is very slow at this: with two
threads on a machine busy with other work, the first command took about three hours and the second over two. An
idle machine was not timed.

## A full run

```sh
python -m creature.run @options_92248.txt
python -m creature.observe saves/ck_whead_seed92248_t72000.pt --out looks
python score.py looks.npz own
python score.py looks.npz 1 0 0 0 0
```

The run takes 72,000 steps. It writes its log and records to `results/` and its saved states to `saves/`. It asks
PyTorch to compile parts of the program; if that fails on your machine (on Windows it needs a C++ compiler), add
`compile=0` to the first command. For seed 92247, use `@options_92247.txt` and
`saves/ck_whead_seed92247_t72000.pt`, and give `--out` another name.

`creature.observe` writes `NAME.json` and `NAME.npz`. It plays the questions once with the bodies' own weights and
records every counted answer of group I with its cues and candidates. It then tries 81 fixed sets of five weights on
these records (the first weight 1, each of the others -1, 0 or 1), keeps the one with the highest mean share on the
front half, and plays the questions a second time with that set. In `NAME.json`, `fixed` is that set, and
`right_front_back` holds the front and back shares for the bodies' own weights, for that set (`fixed`, and
`fixed_second_scene` for the second playing) and for some other sets listed in `creature/scenes.py`.

## What `score.py` prints

```sh
python score.py NAME.npz own
python score.py NAME.npz W1 W2 W3 W4 W5
```

`own` uses each body's own five weights. Five numbers give one set for all bodies, in the order of the cues: similarity,
times heard, share fed here, times not fed here, times told here ([METHODS](METHODS.md#the-five-cues)).

First, for each group: how many questions its bodies were asked, how many times they said a word, and how many of those
words were the right name. These counts come from the first playing, with the bodies' own weights, and do not depend
on the numbers given.

Then two lines for group I, `front half` (bodies 0 to 127) and `back half` (bodies 128 to 255): the share of right
words when the given weights choose again from the recorded cues, as a mean per body. An answer counts when the body
said a word and had heard the right name at least once before (answers whose choice could not be traced are counted
as `lost` in `NAME.json`). Bodies without a counted answer are left out, and a half with none prints `nan (0 bodies)`.

## Where to look

[Methods](METHODS.md) · [Reading order](READING_ORDER.md) · [Glossary](GLOSSARY.md) · [Data files](data/DATA.md) ·
[Differences from the research file](CHANGES.md)

## Credits

- The visual weights in `data/cortex.pt` were trained on the pictures of CIFAR-10 (A. Krizhevsky, *Learning Multiple
  Layers of Features from Tiny Images*, 2009) with the learning rule of A. Journé and others, *Hebbian Deep Learning
  Without Feedback*, 2023. The pictures are not in this pack.
- The voices were made with a vocal tract model that follows Neil Thapen's Pink Trombone. The sound program is not in
  this pack; [THIRD_PARTY.md](THIRD_PARTY.md) holds the notice.

## License

MIT, see [LICENSE](LICENSE).

Built with AI assistance.
