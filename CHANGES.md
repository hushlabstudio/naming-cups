# What is different from the research file

The runs behind this pack were made with one long research file and four helper files. This pack is the same computation cut
down to one set of options. Differences:

1. **Options.** Branches for other option values were removed. `knobs.py` refuses other values (`_FOLDED`).
2. **Learner.** `learner.py` holds the one form of the network that the runs use. Forms with other inputs, with a sparse
   layer or with a pathway switched off are not included.
3. **Cortex.** `cortex.py` was written for this pack from the formulas of the paper it names. It only computes the
   answer to a picture with fixed weights. The program that trained the weights is not included.
4. **Card.** The research files accepted one model of graphics card only and stopped on any other machine. Here
   `options.py` takes any CUDA card, or the processor when there is none.
5. **Data.** Weights and sound banks are read from `data/` by relative paths. Files were cut down to what is read
   (`data/DATA.md`).
6. **Saves.** A save no longer carries a copy of the fixed cortex weights, and two notes that named internal documents
   were dropped from its head. Saves made by the research file can still be read: `restore.py` compares the weights
   inside them with `data/cortex.pt` and then leaves them out.
7. **Compiling.** With `compile=2` the research file also compiled a second form of the cortex that no run calls. That
   form is not here; the form that runs call is compiled as before.
8. **Names.** `life.py` / `life()` became `run.py` / `run()`. Comments were rewritten; code names were kept.
9. **Processor.** Without a CUDA card nothing is compiled (`options.py` sets `compile=0`).
10. **Environment.** The two environment variables are now `CREATURE_GPU` and `CREATURE_CACHE`.
11. **Test.** On a processor the scene `words` wrote the weights of its second playing into `own`; it keeps a copy
    now. `score.py` also prints asked, said and right for all four groups.
