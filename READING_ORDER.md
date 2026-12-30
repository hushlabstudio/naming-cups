# Reading order (about 30 minutes)

Keep `GLOSSARY.md` open. Each stop has one question; if you can answer it, go on. All files are in `creature/`.

1. `GLOSSARY.md`, the parts "The setting" and "One trial" (3 min)
   *Why does every body have three copies?*

2. `run.py`, from the line `for t in range(` to the night (8 min)
   *In which order do these happen in one step: the body acts, the caregiver speaks, the body learns?*

3. `world.py`: `World.step`, then `_opost`, `_oframe`, `_onew` (4 min)
   *What does the world do with an action chosen outside the choice window?*

4. `body.py`: `lang_hue`, `intero`, `v6_push`, `think_step` (4 min)
   *Which of these does a body have from the start, and which fill up during the run?*

5. `brain.py`: `feed_all`, `frx_add`, `hz_add` (4 min)
   *Which part of the action values is learned, and which part is wired in?*

6. `words.py`: `name_hear`, `_assoc`, `reflex_say2_pick`, `wh_say2_pick`, `wh_learn` (4 min)
   *When a body names a cup, where did the sound, the meaning and the choice of the word come from?*

7. `caregiver.py`: `name88_look`, `v1c_judge9`, `cg_respond1`, then skim `plain_v1c_step` (3 min)
   *What could the caregiver know that the body does not, and does any of it reach the body?*

For the question about the five weights only: `words.py` from `wh_see` to `wh_learn`, then `scenes.py`, then `score.py`
(10 min). *Which five numbers decide between two words that were both heard?*

Look up when needed:

- `learner.py`: the network and its learning rule. `cortex.py`: the fixed eye. *What in them never changes?*
- `knobs.py`: every option and table, one comment each. *Is this number learned, chosen by hand, or drawn?*
- `trial.py`: the price of an action, the taste of a fruit. *When does eating stop being worth it?*
- `cache.py`: results kept within a step. *What makes a kept result go stale?*
- `record.py`, `recorder.py`: records and saves; they only read. *Which counter would show a leak?*
- `restore.py`, `observe.py`: opening a save, and the test on it. *What is put back after every step?*
- `options.py`: the command line and the device. `state.py`: the three names that more than one file writes.

## What was cut, and what that means

This text is one run of a much longer research file. All branches for other option values are gone, and the program
refuses to start with values it was not cut for (`_FOLDED` in `knobs.py`). The arithmetic and the order of the random
draws were not touched. `CHANGES.md` lists what is different from the research file.
