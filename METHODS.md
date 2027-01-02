This is purely a curiosity-driven experiment.

# How naming is taught and tested

## The world

A scripted caregiver names cups that stand on a turntable. A cup is told apart by the colours of its upper and lower
band; there are 30 cups. The vocabulary has 56 words, among them the cup names. 1024 bodies run side by side and never
meet. They form four groups of 256 (I, Hs, N, I2, see [README](README.md#the-four-groups)).

## What the four bodies of a set share

Bodies `i`, `i + 256`, `i + 512` and `i + 768` share:

- one row of `data/genes.pt`, which sets how far they see and how well they see colours (`run.py`, `run()`);
- one voice (`world.nvoice`);
- the draws that lay out the trials and the looks: every such draw is made for all 1024 bodies and then the value of
  the set's first body is taken for all four (`world.sgpe`, in `world.py` and in `name88_look` in `caregiver.py`).

Each body has its own draws for the starting weights of its network (`learner.py`), for its choices of action, for
its word tries (`world.whgen`, below) and for the caregiver's words in question looks (`v1c_step`). Because their
actions can differ, the four bodies of a set can come to see different things.

## What each group hears

The caregiver's words go through one rule per kind of look (`caregiver.py`):

- **Names.** Group I hears the right name. Group Hs hears the right name for the 18 cups of set A; for the 12 cups of
  set B a name is drawn anew, each time, from the 12 names of set B, so it is right 1 time in 12. Group N hears no name.
  Group I2 is the same as group I.
- **Colour, place, state and action words.** I and I2 hear the right word, Hs a word drawn at random from the same
  kind (which may be the right one), N nothing.
- **"Where is it?"** The question is followed by the cup's name in every group, N included. This name goes into the
  buffer of heard words but not into the memory of names, and it does not count as heard for the word choice.
- **Two check cups.** In every group, two cups of set A are always given a wrong name, drawn from the 29 other names.
  A counter stops the run if a body ever hears their right name in an answer.

## Memory and candidates

When a body hears the caregiver in a look or an answer, its ear takes the clip for the word whose own babble sounds
nearest (`name_hear` in `words.py`); this can be another word than the one said. In the looks and answers that store
words (`assoc=True`), the heard word's count goes up by one and its memory row moves toward what is in view now:
`row ← row + η (view − row)` with `η = max(1 / count, 0.02)` (`_assoc`). The row holds 31 numbers: 12 for hues, 3 for
the place, 8 for hunger, 8 for fatigue.

A body speaks about one thing at a time: a name, the upper colour, the lower colour, a place, or its own state. For the
first four, if something of that kind is in view and the body has heard at least one word, the five weights choose the
word (`wh_say2_pick`). The candidates are all words heard at least once; for a colour, only the six colour words. In
every other case the reflex's word is said.

## The five cues

For each candidate word `w`, in the order `score.py` takes its weights (`wh_vals`, `wh_sim`, `wh_recent`):

1. **Similarity.** In the part of the memory row for what is spoken about, the cosine between the row of `w` and the
   current view, times `1 − m`, where `m` is the largest squared length of the row of `w` in one of the other parts
   listed in `SAY_OH`. For a name, a word among the last 64 words heard whose plain cosine beats that of the reflex's
   word gets its plain cosine instead.
2. **Times heard.** `min(count, 6) / 6`.
3. **Share fed here.** `L / (N + 0.5)`, where `N` is how often the body said `w` for this view and `L` how many of
   those times brought food.
4. **Times not fed here.** `min(N − L, 3) / 3`.
5. **Times told here.** `min(T, 3) / 3`, where `T` is how often the caregiver said `w` after a wrong answer to
   "What is it?" for this view (`wh_told`).

"This view" is a row of a small table per body, found from what the body sees (`wt_rows`): for a name, the pair of
hues of the upper and lower band (36 rows); for a colour, that one hue (6 rows each); for a place, the place (3 rows).
When the cup is covered, the hues kept from before are used. With the options of this pack the counts `L` and `N` do
not fade (`wtf=1`).

## The choice and the tries

The word with the largest weighted sum of its five cues wins (`wh_choose`). During a run, each choice comes with fresh
uniform draws `u0` and `u_w` for every word:

- with `u0 < 0.1` the body makes a try: the word with the largest `cue 1 + 0.5 u_w` among the candidates;
- otherwise the largest weighted sum wins, and a tie goes to the word with the largest `u_w`.

In the observer's scenes and in the silence at the end of a run no draws are made: there are no tries, and a tie goes
to the lowest word number.

## The weight update

When the food for an answer arrives (at the start of `v1c_step`), each word that was said learns (`wh_learn`):

    err = G − w · v
    w ← w + 0.1 · err · v / (|v|² + 0.1)

`w` are the body's five weights, `v` the five cues of the said word at the moment it was chosen, and `G` the food,
0 or 1. The rate 0.1 is the default of `whlr`, which the option file does not set. When an answer has two words, both
get the same `G`. In the trial where the body tells the caregiver which cup to take, only a colour word learns, and
nothing does when the caregiver heard a name in that trial (`wh_a3b`). The same food enters `L` and `N` above.

## The test on a saved state

`creature/observe.py` opens a saved state and asks "What is it?" about one cup after another. Every body starts from
the same calm state (energy 0.5, no fatigue), and the clock stands at the start of the silence at the end of the run
(`Scene` in `scenes.py`). The memory of heard words is put back after every step. The weights and the action network
are not changed by the scene, and the program stops if they have moved. At the two steps where the caregiver waits for
an answer, the scene itself makes the body speak, in all four groups alike; which word comes out is left to the body.
In the scene `words`:

- An answer of group I is recorded, with the cues and candidates of its choice, when the body said a word and had
  heard the right name at least once before. Answers whose choice cannot be found are counted as `lost`.
- The bodies' own weights must choose the same word again from the recorded cues in at least 99.9% of the answers,
  or the program stops.
- 81 fixed sets are tried on the records: the first weight 1, each of the others -1, 0 or 1. The set with the highest
  mean share on the front half wins; a set with no counted body there counts as 0, and among equals the first one in
  the order of `GRID` in `scenes.py` wins.
- The scene is played once more with that set choosing the words as it unfolds.

The front half is bodies 0 to 127 of group I, the back half bodies 128 to 255. A share is the mean over the bodies of
each body's share of right answers; bodies without a counted answer are left out.

The counts for all four groups in `score.py` come from the first playing, with the bodies' own weights. A question is
counted as "asked" at the step where a word can be said in a "What is it?" look that began inside the scene; "said"
means a word came out; "right" means it was the name of that cup. All 256 bodies of a group are counted.

Built with AI assistance.
