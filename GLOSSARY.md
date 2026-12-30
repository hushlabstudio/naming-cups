# Glossary

The short names below are kept because saved states, logs and test programs look them up by name. Everything here is
an explanation; nothing has to be learned by heart.

## The setting

- **body**: one simulated body. 1024 of them run at the same time, side by side, without meeting.
- **run**: one simulation from the first step to the last. Some code names use an older word for it (`LIFE_GLOBALS`,
  `life_len`, the key `life` of a save). A body whose energy reaches 0 is set anew; the code counts it as `died`.
- **quad**: four bodies `i`, `i + 256`, `i + 512`, `i + 768` (`NM_Q` = 256). They have the same `genes.pt` row (how far
  they see, how well they see colours), the same voice, and the same draws for the layout of trials and looks
  (`sgpe`). Their network weights, actions and word tries are drawn for each body.
- **arm**: which of the four a body is. `I` hears the right names. `Hs` hears a random name of set `B` for the cups of
  set `B`, and random colour, place, state and action words. `N` hears no words in looks and answers. `I2` is a
  second copy of `I`.
- **R2**: the bodies whose eyes see far enough to take part in the counts (a mask in `run()`; `rok` in the world).
- **step**: one tick of the world. A run has `steps` of them. `DAY` steps make a day; a night is a replay of memories.
- **caregiver**: a script, not a learner. It hears only the sound a body makes, through `mand_ear` and `cg_rec`.
- **observer**: a test program that takes a saved state and shows the bodies scenes the run never had (`observe.py`).
  It switches some options (`apo`, `bso`, `npo`, `nopass`, `C4BQ`, `THD`); in a run they are all off.

## One trial

`_ophase()` gives the phase: 0 the fruit is shown, 1 cups are swapped, 2 waiting, 3 the choice window, 4 between trials.

- `otc` the clock of the trial, `otd` its waiting time, `ofs` the slot of the fruit, `ofc` its cup
- `ocs` the slot of each cup, `occ` the colour on each slot, `oblind` this body does not see the fruit
- `odone` the body has eaten or skipped in this window

Kinds of trial (`oact`), with the label used in records:

- 0 `A1` hears a colour word; the fruit is under the cup of that colour
- 1 `SEE` sees the fruit; some of these are action-word trials (`acw`)
- 2 `A3` sees the fruit and calls for food
- 3 `A4` hears a name; the fruit is under the cup with that name (or hears its place)
- 4 `A7b` hears two colour words that describe the cup
- 5 `A3b` says to the caregiver which cup to take
- 6 `A11` the cups are covered and swapped after the name was heard
- 7 `A12` a free stretch: nothing is asked
- 8 `BXT` the test of a box scene

## One look

Between trials the clock stands still and the caregiver takes over. `lk` is the frame of the look (-1: none), `lkk` its
kind, `nref` the three cups shown, `nhd` the slot the head turns to.

- 1 `A5` the caregiver points at a cup and names it
- 2 `A6` it names a cup without pointing
- 3 `A7a` it describes a cup with two colour words
- 4 `A8` it says a place, or the state of the body
- 5 `A9` it asks: what is it, where is it, how are you
- 6 `A10` the body asks and the caregiver answers
- 7 `A11q` it asks about the cup that was just covered
- 8 `BX` a box scene (two links that have to be put together)

## Words

A **plan** is one of 56 words a body can hear and say (`NM_NP`). 0-35 hold the 30 names of cups and the question
"what" (`NM_QP`); three of the names also serve as the colour words of the first trials (`BB_WP`). 36-41 hues
(`NM_HUEW`), 42-44 places (`NM_PLW`), 45-48 states: hungry, full, tired, fresh (`NM_STW`),
49-51 the questions where and how and the word before (`NM_QW`), 52-55 actions (`NM_ACW`).

- **cup / referent**: one of 30 cups, told apart by the hue of the upper and of the lower band. Set `A` (18) is also
  played for food. Set `B` (12) is named in looks only, so a body that uses a `B` name has carried it over.
- `nH` [body, plan, 31] the memory of names: what was in view when the plan was heard. 12 hue units, 3 for the place, 8
  for hunger, 8 for fatigue. `nHc` how often it was heard.
- `nbuf` the last three words heard; `nown` which of them the body said itself; `nph` the word of this trial
- `bbm` how the body's own babbling sounds; its ear compares every heard sound with it
- `sysl` what the body speaks about: 0 name, 1 upper colour, 2 lower colour, 3 place, 4-5 hunger, 6-7 fatigue
- **the word reflex** (`say2_*`) proposes the best remembered word. **The word head** (`wh_*`) learns, from five values
  per word (the cues) and the food an answer brought, which word to say instead. `wh` are its five weights.

## Actions of the network (14)

0 forward, 1 turn left, 2 turn right, 3 bite, 4 skip, 5 ask, 6-13 speak (about the eight things above). The world knows
only one "speak" (6); `say2_split` translates.

## The body's own state

- `energy`, `F` fatigue (0..1), `v6ea` effort of the last step, `v6sk` it skipped
- `emd` the last error of prediction, `emm` its running mean, `emf` / `ems` fast and slow mean of its size; `v6_lp`
  makes the progress out of the last two
- `tka` what the cup in front promises, `tkd` how much more or less than that a bite brought
- `tkn`, `tkf`, `tkg` the store and the values of the lookup chain (`think_step`)
- `famP`, `famC` the novelty memory; `tpi`, `tpfam`, `tpnua` the preference for two kinds of fruit: innate, by habit, by
  how much it fed

## The learner

- `br` is a `Brain` (`learner.py`). `br.W`: the action values Q are linear in `h`, the last layer; the learning rule is
  TD with a trace (`br.tag`, `br.learn`)
- `q0` Q as it is learned; `q` Q after the innate reflexes were added. Choices use `q`, learning uses `q0`.
- `r` the reward of a step: food by hunger, minus a reset, minus effort, plus the small rewards described in `run()`
- `nvw`, `qhw`, `wh` three small value heads of their own: novelty, the caregiver's questions, the choice of a word

## Prefixes and suffixes

- `op_` the turntable, `sc_` / `bb_` / `mand_` hearing, babbling, calling, `nm_` and `name8x_` names and looks
- `v6_` the body with hunger and fatigue, `v1c_` the caregiver's questions, `v1d_` covered cups and free stretches,
  `cg_` / `cgx_` the caregiver's answers and small foods
- `c2.._`, `s4.._`, `t2.._`, `a3._` options of one skill each: understanding words, speaking about oneself, novelty,
  asking for a cup. The comments in `knobs.py` say what each does.
- a name ending in `0` with a twin without it (`v1c_state0`, `v1c_state`): the plain function and the version that keeps
  its answer for the rest of the step
- a trailing `_` marks a helper inside one function

## Checks

`aseg`, `nseg`, `nqd`, `c6v`, `a11bad`, `a12bad`, `silv`, `nknob`, `lho`, `sgdb`, `sple` count things that must never
happen, such as a word leaking to a body that must not hear it. `run()` stops when one of them is not 0.
