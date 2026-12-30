# Data

All files are read by relative path and are never written. Sound: no recordings of people are used; every clip was
computed, and only the band energies are stored. A run with `seed=S` needs the three banks of seed S.

| file | bytes | sha256 | what it holds | which program made it |
|---|---|---|---|---|
| `cortex.pt` | 22596681 | `b8cff9ba595085690331bfc39e853dfbc838e78ceaeabb476607dcaa296929a3` | weights, means and variances of the three cortex layers (`w0..w2`, `mean0..`, `var0..`) | trained beforehand on the CIFAR-10 training pictures without labels, with the learning rule of the SoftHebb paper (Journe et al. 2023), seed 0; the training program is not in this pack |
| `rest_view.pt` | 63017 | `7d5c7bb710793574b7c15708c36a19a92aee09f4859cb56fbbdbe28508778887` | [15, 2048], half precision: the cortex's answer to one fixed drawing, for each of 15 kinds of sight; it is taken off every answer | computed once from a cortex trained in the same way with seed 1 |
| `genes.pt` | 17961 | `81fa6405488b5d1379cd34924bffd6fdea596ec7f6f2efaac543f7a0ad6ba680` | [256, 16]: 16 fixed numbers per body, of which `run.py` reads the first two (how far a body sees, how well it sees colours) | the last generation of an earlier selection experiment, seed 2001 |
| `w83_bank_92247.pt` | 106845 | `348bb987751757e9a230946b41cc217fdd6ccd423fd0e37597d0c803a3dac0ba` | caregiver's clips of three colour words: 3 words x 13 voices x 8 repeats, 4 frames x 20 bands | our synthesiser (`w83_bank.py`: a tube model of the vocal tract after Pink Trombone, then a bank of 20 frequency bands) |
| `w83_bank_92248.pt` | 106845 | `198c9ca2eef74a6713946b0af636b297a31fa0ee303228dc05ed67d06550448e` | the same for seed 92248 | `w83_bank.py` |
| `w84_bank_92247.pt` | 572069 | `bfb914c769b07ebbfbeb07d72e45bc314077cce4e739d0567aab8301236a4baf` | clips of 36 words in the bodies' own voices, and the caregiver's three words as the imitating ear hears them, 8 frames x 20 bands | our synthesiser (`w84_bank.py`) |
| `w84_bank_92248.pt` | 572069 | `75f73d4ed97ec9363774905e3f945ee5c02a98ef1f05ec59df048b5b9136a0d8` | the same for seed 92248 | `w84_bank.py` |
| `v1_bank_92247.pt` | 14257861 | `8f0fed0ce6222ae5a45fb0d55110491751b354d40bd0532adde9c8fec050821a` | clips of 56 words: the caregiver's voices, voices kept for tests, the bodies' own voices; the word of each cup (in `meta_json`) | our synthesiser (`v1_bank.py`) |
| `v1_bank_92248.pt` | 14257861 | `dffad4da9fd4cd76abd8391aa386017679adcfee83fd5648e92caca88818aefe` | the same for seed 92248 | `v1_bank.py` |

The programs that made the banks are not in this pack. `cortex.pt`, `rest_view.pt` and `genes.pt` are cut out of larger
files without changing a bit.
