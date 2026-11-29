# The Kintsugi method

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24455575.svg)](https://doi.org/10.5281/zenodo.24455575)

**Task-gated repair reaches full-precision agent scores at 2.5 bits.**
Paper and evidence by Cary Palmer, version 1.4 (2026-11-28).

- Paper: [`paper/kintsugi-method.pdf`](paper/kintsugi-method.pdf) (source: [`paper/kintsugi-method.md`](paper/kintsugi-method.md))
- Every number in the paper cites a row of [`evidence/EVIDENCE.md`](evidence/EVIDENCE.md) as [E#.#].
- Every claim is judged by a line written before its run: [`evidence/LINES.md`](evidence/LINES.md).
- Related work with one-line differences: [`evidence/RELATED.md`](evidence/RELATED.md); the method step by step:
  [`evidence/ALGORITHM.md`](evidence/ALGORITHM.md).
- A patch proposal for per-call seeds in AppWorld runs: [`evidence/SEED-FIX.md`](evidence/SEED-FIX.md).

**Version 1.4 goes from the diagnosis of a habit to its lever, and to one repair** (Section 4.10, Table H5). Its claim:
repair at the decision point is shown outside the weights (a 141-word rule, confirmed on the held-out half of the
telecom tasks of tau3-bench and a second seed, with its cost on BFCL measured); repair inside the weights is open (the
first designed fits did not move the habit). For each of four habits,
the cheapest change that moves it (the prompt, then the serving stack, then the weights), what it buys and what it
costs. New results: the first-call confirm of Inkling 2 Mini on four seeds; the block that the server drops at that
call, and a serving-side test that gives it back (the dead turns go; a pass gain is not shown); a depth test of the
return turn to about 118,000 tokens; seed twins, which give the noise of one fit; a second sealed read whose
control failed; families of four fit draws for each file; the cost of stripped thinking on the earlier turns; and a
workaround on the client side (one code tool declared, and its calls executed), with a check that the native tool calls of our Inkling map are as correct as the official weights' when tools are declared. Section 4.11 gives the serving defect that an independent
test of the 27B build found (the drafter with more than one request on a server) and our fix; the lab's report is not
quoted in this version, pending the lab's permission. `scripts/v14_habits.py` repeats the counts that `data/habits/` holds.

**Version 1.3 made decision-point habits the central result** (Section 4.10 of the paper): a procedure to detect a
habit that a benchmark total hides, to freeze it and replay it, and to locate it by tensor copies, on two model
families, with a blind recount of every cell count. The paper says plainly which step is open: no build was made to remove
a habit; on a fresh private set the gap between the two same-map files of the locate step is not shown on the development half, and a graft chosen there was not confirmed on the sealed half. The per-unit outcomes are in `data/habits/`, and `scripts/v13_habits.py` repeats the counts.

**Version 1.2 added the mechanism of the agent result** (one end-of-task habit of the base model; Section 4.3 of the
paper), the repair split, a held candidate map and the review changes. Version 1.1 corrected the statistics of
versions 1.0.x: the task-runs of one AppWorld seed share one random stream, so every AppWorld claim is at the seed
level. Appendix B of the paper and [`CHANGELOG.md`](CHANGELOG.md) list what each version changed.

The models the paper is about:

| Model | Code and bundles | Weights |
|---|---|---|
| Kintsugi-27B (Qwen3.8-27B at 2.47 bits per weight, one 12 GB GPU) | [github.com/professorpalmer/Kintsugi-27B](https://github.com/professorpalmer/Kintsugi-27B) | [huggingface.co/CaryPalmer/Kintsugi-27B](https://huggingface.co/CaryPalmer/Kintsugi-27B) |
| Kintsugi for Inkling 2 Mini (looped MoE, 9.07 GB) | [github.com/professorpalmer/Kintsugi-Inkling-2-Mini](https://github.com/professorpalmer/Kintsugi-Inkling-2-Mini) (release [v1.0](https://github.com/professorpalmer/Kintsugi-Inkling-2-Mini/releases/tag/v1.0)) | [huggingface.co/CaryPalmer/Kintsugi-Inkling-2-Mini](https://huggingface.co/CaryPalmer/Kintsugi-Inkling-2-Mini) |

## Recompute the statistics and the figures (CPU only, a few minutes)

```
python -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt          # Windows: .venv\Scripts\pip install -r scripts\requirements.txt
.venv/bin/python -X utf8 scripts/reproduce.py              # Windows: .venv\Scripts\python -X utf8 scripts\reproduce.py
```

`reproduce.py` runs the scripts below, writes `results/`, redraws `paper/figs/` and checks that every figure is
byte-identical to the one in this repository (Python 3.12 and the pinned packages of `scripts/requirements.txt`).

| What | Script | Data | Output | Paper |
|---|---|---|---|---|
| **Seed clustering and the seed-level test of every comparison on AppWorld test_challenge and of the Inkling comparisons of the second batch** (per-seed scores and differences, discordant counts, task-level p, design-effect p, cluster-robust 95 % interval, t-test across seeds; opening modes by seed) | `scripts/gg_seed.py` | `data/appworld/` (`t3-*`, `w2-*`, `w2d*`, `w2i*`), `data/appworld/openings/` | `results/gg-seed.txt`, `.json` | Sections 4.1-4.3, 4.6; Tables 1, 2, 6; Figures 2, 3; E5.1, E5.2, E5.4-E5.6, E5.12-E5.14, E5.17, E5.22, E5.23 |
| The same seed-level test for the test_normal comparisons of versions 1.0.x | `scripts/gg_seed_tn.py` | `data/appworld/` | `results/gg-seed-tn.txt`, `.json` | Sections 4.1, 4.5; Table 5; E5.28 |
| AppWorld counts and the task-level statistics of versions 1.0.x (Wilson and paired bootstrap intervals, sign tests, the selection effect) | `scripts/gg_stats.py` | `data/appworld/` | `results/gg-stats.txt` | E1.31, E1.32, E1.36, E3.x, E4.x (task-level values; the paper uses the two rows above for claims) |
| Flip maps of KL-table B on the held-out recall population (W2-C) | `scripts/w2c_score.py --dir data/w2c/out` | `data/w2c/`, `data/b1/`, `data/b1c/` | `results/w2c-result.txt` | Section 4.3; E5.15 |
| Graded recall of the Inkling baselines (W2-D) | `scripts/w2d_margin.py` | `data/margins/w2d/`, `data/margins/gc2/` | `results/w2d-margin-result.txt` | Section 4.6, Table 7; E5.21 |
| Temperature 1.0 minus temperature 0 lead (scenario bootstrap and design effect); each arm's T 1.0 runs split by its greedy result | `scripts/v12_t0.py` | `data/appworld/` (`t3-pv3ac*`, `w2-pv3ac*`, `w2-pbf16*`) | `results/v12-t0.txt`, `.json` | Section 4.2, Table 1b; E6.1, E6.2 |
| **Decision-point habits (version 1.3):** the return turn of BFCL miss_func under both miss rules (the 2 x 2, the parent check, stripped thinking, effort, wordings, sampling, the tensor-copy arms with both sets of labels) and the first call of an AppWorld task on Inkling 2 Mini (lines L1-L3, controls, the reference row) | `scripts/v13_habits.py` | `data/habits/` | `results/v13-habits.txt`, `.json` | Section 4.10; Tables H1-H3; Figures 8, 9; E7.2, E7.4-E7.9, E7.11 |
| **Decision-point habits (version 1.4):** the first call of an AppWorld task on Inkling 2 Mini on 4 seeds (the lines of the confirm on the fresh pair of seeds, the line with the seed as the unit), and the serving-side test (first call and 40 full tasks) | `scripts/v14_habits.py` | `data/habits/` | `results/v14-habits.txt` | Section 4.10; Tables H3, H5; E8.1, E8.3 |
| Free-generation check: thinking length per item | `scripts/freegen_summary.py` | `data/freegen/` | `results/freegen.txt` | Section 6; E5.26, E5.30 |
| Graded K/V margins on Inkling 2 Mini | `scripts/gc2_score.py` | `data/margins/gc2/` | `results/gc2-result.txt` | Section 4.4; E2.23 |
| Graded margins of the two baselines | `scripts/gb2_score.py` | `data/margins/gb2/` | `results/gb2-result.txt` | Section 4.3; E1.33 |
| B1 held-out recall population test | `scripts/b1/b1_score.py --dir data/b1/out` | `data/b1/` | `results/b1-result.txt` | Section 4.3, Figure 4; E1.34 |
| B1c same-box confirmation | `scripts/b1/b1c_score.py --dir data/b1c/out` | `data/b1c/` | `results/b1c-result.txt` | E1.35 |
| KL comparisons of the first batch | `scripts/kl/kl_docs.py <p1/p2> <base> <map>...` | `data/kl/` | `results/kl.txt` | Table 3; E1.1-E1.3, E1.8, E1.9, E1.28-E1.30 |
| Figures 1-9 | `scripts/make_figs.py` | the above | `paper/figs/` | Figures 1-9 |

### Numbers of version 1.4

| Number in the paper | Where to read it after `reproduce.py` |
|---|---|
| Table H3 on four seeds: 710, 772 and 180 of 1,668; the fresh pair of seeds: 352 / 834 and 85 / 834, by task 228 / 20; all four seeds: by task 306 / 17 | `results/v14-habits.txt`, parts (1a), (1b) |
| The seed as the unit: +27.3, +33.8, +27.8, +36.2 points, t 14.2, p 7.6e-4; the official weights against the public 2-bit file: mean +3.7 points, p 0.64, by task 161 / 121 | part (1c) |
| The serving-side test, first call: 178 / 417 to 7 / 417 and 62 / 417 to 3 / 417; 171 / 178 and 59 / 62 become code; 139 / 171 and 54 / 59 run; 22 / 171 and 36 / 59 show output | part (2a) |
| The serving-side test, 40 full tasks: dead turns 72 to 4; first reply dead 13 to 0; pass 29 against 26 (1 / 4, p 0.375) | part (2b) |
| One code tool declared: 0 dead first replies for each file (official weights 417 / 417 tool calls, the code runs in 417 / 417; M2 349 tool calls and 68 fenced blocks, 342 / 349 run; public 2-bit file 348 and 69, 327 / 348 run) | part 3 |
| Native tool calls with the tools declared (BFCL v3, 1,000 single-turn entries): 889 and 889 (official weights, M2); 373 / 368, 179 / 180, 177 / 179, 160 / 162 by category; paired 30 / 30, p 1.0; +0.0 points [-1.5, +1.5]; the public 2-bit file 888, paired 25 / 24, -0.1 points [-1.5, +1.3] | part 4 |

`data/scores/v14-habits-lab.txt` is the lab output of the same script. `data/scores/v14-recount-lab.txt` is the lab
recount of the results that cannot be recomputed here (the depth test, the seed twins, the second sealed read, the
block types, the families of fits, the cost of stripped thinking, the second stage of the serving-side test and
the tau3-bench trial): counts only. `data/scores/v14-recount-1128-lab.txt` is the lab recount of the results of
11-28 (the tool rule on tau3-bench and its release guards, the designed fits, BFCL in BF16's exact setup, the
Terminal-Bench 2.1 run): counts only. The per-entry BFCL rows of the same-setup run are public in the Kintsugi-27B
repository (`benchmarks/bfcl/`).

### Numbers of version 1.3

`data/habits/` holds one line per unit: the entry or task id and 0 / 1 outcome flags. It holds no prompt and no reply
text (`data/README.md` gives the columns and the cell names; Appendix A of the paper maps the names).

| Number in the paper | Where to read it after `reproduce.py` |
|---|---|
| Live return turns 32 / 200 against 57 / 198 (35 / 10, p 2.5e-4); replay noise 0 of 200; replay equal to the live call 95.0 % and 89.4 % | `results/v13-habits.txt`, parts (1b), (1c) |
| Table H1: every pair under rule 1 and rule 2 (the 2 x 2, BF16 against the shipped file on one 80 GB card 61 / 36 and 77 / 59, the setup effect 36 against 40, stripped thinking, effort xhigh, wordings (a)-(c)) | part (1d) |
| Sampling on three seeds: +49, +49, +42; by entry +140 (91 / 22) | part (1e) |
| Prompt-length halves | part (1f) |
| Locate, part 1 (the common raises and cuts; single kinds) and Table H2 (tensor copies, both rules, the half-gap label and the plan label) | part (1g) |
| Table H3 and lines L1-L3: 350 / 834; 95 / 834, ratio 0.27, by task 223 / 22; 18 / 168 in [6, 20]; controls 11 / 168 and 18 / 168; the official weights 261 and 125 on the two seeds of the confirm (386 / 834; part (2a) now also lists seeds 104 and 105) | part 2 |

`data/scores/v13-habits-lab.txt` is the lab output of the same script, for comparison with your `results/`.

### What cannot be recomputed from this repository, and why

`reproduce.py` repeats every count that comes from per-unit outcomes (Tables H1 to H3 of the paper). The items below
need material that this repository does not hold. Their counts are in the paper and in `evidence/EVIDENCE.md`. The lab
record named in each row holds the raw material.

| What | Why it is not here | Evidence rows | Lab record |
|---|---|---|---|
| The benchmark totals of the candidate map, and the first find of the return turn | the per-entry transcripts of the BFCL and AppWorld runs hold benchmark content | E7.1 | the records "better map" and "BFCL runs" |
| What the return-turn misses say (keyword counts) | they are counts over the reply text | E7.3 | the record "return-turn hunt" |
| The Inkling turn split | it reads the full transcripts of the AppWorld runs | E7.10 | the record "Inkling turn split" |
| The Inkling probes (the no-thinking probe and the cross-over of the thinking) and the token-identity checks of the replays | they need the full requests and the sampled thinking and reply text | E7.11, E7.12, E7.18 | the records "Inkling first-call confirm" and "Inkling thinking probe" |
| The task-cost check of the first-call decision | it needs the full transcripts and the evaluator reports of the AppWorld runs | E7.13 | the record "Inkling first-call confirm" |
| The private set of return turns (the development half, the sealed half and the second sealed part), with the depth test and the seed twins that ran on it | its entries are private, because a published entry cannot be a held-out entry again; only counts leave the lab (`data/scores/v14-recount-lab.txt` has the counts of version 1.4) | E7.15, E7.16, E8.4-E8.8 | the records "private return-turn set" and "fit search" |
| The reply classifier of the family read ("says the tool is absent" against "asks first") and its check by two readers | it reads the reply text of private entries; the readers' labels are in the lab record | E8.7 | the record "fit search" |
| The independent test of the 27B build | it is another lab's run; we did not recount it, and its report is not quoted in this version | E9.4 | the public v1.2.2 release notes of Kintsugi-27B |
| The serving-side check (what the client receives against what the model samples) and the block types of the sampled reply | they need the token ids and the text of the sampled replies | E7.19, E8.2 | the record "Inkling thinking probe" |
| The serving-side test: which blocks were given back, and the reading of the discordant tasks | the per-task outcomes are here (`data/habits/inkling-serving-*.csv`); the proxy's logs and the transcripts of the full runs hold benchmark content | E8.3 | the record "Inkling serving-side test" |
| The coding-agent runs | they are a third party's public board, not our data | E6.16, E6.16b | the board's own repository (the commit is in E6.16b) |

The blind recount (E7.14) read the raw rows; `scripts/v13_habits.py` on `data/habits/` gives the same counts.

### Numbers of version 1.2

The per-task outcomes of the new AppWorld arms are in `data/appworld/` (`w2-pr8-*`, `w2-pc13-*`, `w2-pv5tc-s108`,
`-s109`, `w2-pv5tcT-s106`, `w2-pv5bcT-s106`, `w2-pv5ccT-s106`, `w2-pv5td-*`); `scripts/v12_t0.py` recomputes E6.1 and
E6.2. The failure classes of Section 4.3 (E6.4) are read from the transcripts and the evaluator reports, which hold
task content and are not published; the counts are in the paper and in `evidence/EVIDENCE.md`.

### How to check each new number of version 1.1

| Number in the paper | Where to read it after `reproduce.py` |
|---|---|
| Shipped file above BF16 at temperature 1.0: +32, +24, +35, +26; +117 of 1,668; seed-level p 5.1e-4; [+51, +183]; t-test p 0.0014 | `results/gg-seed.txt`, part (2), row "shipped vs BF16 (W2-A + W2-A2)" |
| Temperature 0: 330 vs 319, discordant 41 / 30, p 0.235, +11 [-5, +28] | `data/appworld/w2-pv3acT-s106.csv`, `w2-pbf16T-s106.csv`; table `data/scores/w2t0-temperature-0.txt` |
| The shipped file in BF16's setup: 670 vs 614; p 0.014; [+11, +101]; vs the 12 GB run 0 [-40, +40] | rows "W2-S vs BF16", "W2-S vs shipped" |
| Map scores of Table 2 (680, 671, 637, 630, 627, 610, 586) with per-seed differences, p and intervals | rows "V5tc / S-fd / H1 / U1 / g3 / V5bc / V5cc vs shipped" (names: Appendix A of the paper) |
| KL-tools above the KL-only winner: +70; p 0.0017; [+26, +114] | row "V5tc vs V5bc" |
| Two-stage head off: 687; head repair: 687 vs 670, p 0.41 | rows "noH2 vs shipped", "noH2 vs BF16", "W2-K: noH2 (exact head) vs W2-K (3-bit head)" |
| Design effects 2.24, 2.75, 1.29; same first 8 words 51.2 / 23.8 / 27.9 %; opening modes by seed | `results/gg-seed.txt`, parts (1a)-(1d) |
| Inkling: M2 598 vs 579 (p 0.019, [+3, +35]) and vs the uniform map; harder split 638 / 649 / 604 | rows "Inkling W2-D ...", "Inkling W2-I ..." |
| Standard-split rows of Table 5 and Section 4.5 at the seed level | `results/gg-seed-tn.txt` |
| Held-out recall loss carried by one group: L -0.019, recovery +1.087 (98 %) | `results/w2c-result.txt` |
| Inkling graded recall: uniform map -0.971 (copies -2.728); Unsloth's file +0.865 (copies +2.341) | `results/w2d-margin-result.txt` |
| Free generation: 199-232 characters (BF16; 221 on vault 9); 197-209 (shipped); one item with 1,184 (KL-tools); 3 items each for the two one-group maps | `results/freegen.txt` |

### Numbers that this repository gives as lab result tables (not recomputed here)

The raw rows behind these are large or belong to third parties, so `data/scores/` holds the tables as the lab
scorers wrote them (machine names and private paths removed). `data/scores/gg-seed-lab.txt` and `gg-seed-tn-lab.txt`
are the lab outputs of the two seed-level scripts, for comparison with your `results/`.

| Number | File in `data/scores/` | Paper |
|---|---|---|
| Sharpness of four maps against BF16 (W3-E) | `w3e-sharpness.txt`, `w3e-sharpness.json` | Section 4.2; E5.8 |
| KL by token class for the band-only map (W3-T) | `w3t-token-classes.txt`, `w3t-class-counts.txt` | Section 4.3; E5.16 |
| Setup-artifact check, transcripts, context length (W2-A CHECK, W2-T, W2-B) | `w2a-check.txt`, `w2t-transcripts.txt`, `w2b-context-length.txt` | Sections 4.2, 4.3; E5.3, E5.9, E5.10 |
| Inkling KL of M2, the uniform map and Unsloth's file (W2-D) | `w2d-inkling-kl.txt` | Section 4.6, Table 7; E5.20 |
| Overlap of the golden set with a third party's calibration text; the old LookAtMyQuant file on the clean set (W4-L) | `w4l-overlap.txt`, `w4l-old-file-clean-set.txt` | Section 4.6; E5.25 |
| The task-level tables of the AppWorld scorers of the second batch (with their task-level bootstrap intervals) | `w2a-*.txt`, `w2a2-*.txt`, `w2s-*.txt`, `w2u-*.txt`, `w2f-*.txt`, `w2h-*.txt`, `w2k-*.txt`, `w2d-inkling-appworld.txt`, `w2i-*.txt` | E5.2-E5.6, E5.12-E5.14, E5.17, E5.22, E5.23 |

## What needs a GPU (not needed to check the paper)

These scripts produced the data in `data/`; they talk to a running llama.cpp-type server (`--base URL`) of the
engines in the model repositories above.

| Script | Produces | Needs |
|---|---|---|
| `scripts/b1/b1_probe.py` | one B1 document's margin records | the Kintsugi-27B engine and a model file (12 GB GPU, 262,144-token window) |
| `scripts/b1/b1_gen.py` | `data/b1/population.jsonl.gz` (CPU only) | the CPython 3.12.10 `Lib` folder and the Qwen3.8 `tokenizer.json`; with them it rebuilds the same file (sha256 bc46d5da...aba337) |
| `scripts/p1.py`, `scripts/margin.py` | the 44-item recall margins (G-B2) | the Kintsugi-27B engine |
| `scripts/ink_margin.py` | the Inkling graded margins (G-C2, W2-D) | the Kintsugi for Inkling 2 Mini engine |
| `scripts/free_needles.py` | the free-generation records of `data/freegen/` | the Kintsugi-27B engine and a model file |
| `scripts/gguf_tensor_diff.py` (with `scripts/ggufio.py`; CPU only) | the list of tensors that differ between two GGUF files | two model files; use it to read a bit map from the files (E5.19) |
| `scripts/bench/` | the recall gate items (needles, code copies) | used by the probes above; the copy corpus is `data/bench/pycode.raw` |
| `scripts/kl/kld_summary.py` | KL from the scorer's row files | the row files and the quant-challenge golden set (`QC_ROOT`); `kl_docs.py` gives the same numbers from `data/kl/` |

AppWorld scores come from the AppWorld harness (not included); `data/appworld/` holds the outcome of every task-run.

## Licences

- Paper text, figures and the evidence files: **CC BY 4.0** (`LICENSES/CC-BY-4.0.md`).
- Code in `scripts/`: **MIT** (`LICENSE`).
- Data: see `LICENSES/DATA.md`. In short: AppWorld results are task ids and pass / fail only (no task content, no test
  assertions), under AppWorld's terms; the openings files hold one word and one hash per task-run; text derived from
  CPython (`data/b1/population.jsonl.gz`, `data/bench/pycode.raw`) is under the PSF License 2.0
  (`LICENSES/PSF-2.0.txt`); KL sums are our measurements on the CC BY 4.0 golden set of the Qwen3.8-27B quantization
  challenge (the golden set is not redistributed here).

## Cite

Palmer, C. (2026). *Kintsugi: Task-Gated Repair Reaches Full-Precision Agent Scores at 2.5 Bits*. Zenodo.
https://doi.org/10.5281/zenodo.24455575 (machine-readable: `CITATION.cff`; Zenodo gives each version its own DOI).
