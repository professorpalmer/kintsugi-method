# The Kintsugi method

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24455575.svg)](https://doi.org/10.5281/zenodo.24455575)

Find where an LLM agent's decisions go wrong (act, ask, give up), and repair each fault at the cheapest layer: the
prompt, the serving stack or the weights. Paper and evidence by Cary Palmer. Current version: 1.5.0 (2026-12-02).

**Status.** This is the long project report and evidence archive of the Kintsugi work. Version 1.5 corrects version
1.4 and adds the results of its reviews (Appendix B lists every change). It is the final version of this report.
Later results go to separate, shorter papers.

## Start here

Average metrics (KL, top-1 agreement, benchmark totals) can show two builds as equal when they make different
decisions at single points of an agent task. The method finds those points, freezes them, replays them and locates
the cause. Then it repairs the fault at the cheapest layer that moves it.

Most of the paper is about 2.5-bit quantized builds. The habits themselves come from the full-precision parent, and
a bit map can move how often they show, so the method works on full-precision models too. Example: patch 0050 for
Inkling 2 Mini (the official weights) gives back the code that the server dropped when the request declared no
tools. Mia's AI Lab shipped it in their TensorFold recipe v3.5
([post](https://x.com/MiaAI_lab/status/2127398503361974383)). The paper gives this case in Section 4.8b.

## Main claims (version 1.5)

- **Task gates, not average KL, choose the bit map.** On Qwen3.8-27B (Kintsugi-27B: 2.47 bits per weight, one 12 GB
  GPU), six bit maps of one size and codec score 586 to 680 of 834 AppWorld task-runs, out of KL order. The task gate
  caught lower-KL maps that lose; a repaired map, found by class-level KL, scores above BF16 on four seeds
  (Sections 4.1-4.6).
- **Decision-point habits.** A procedure to detect a habit that a benchmark total hides, to replay it and to locate
  it by tensor copies, on two model families (Section 4.10).
- **Repair outside the weights is shown, at two layers.** The prompt: a 141-word tool rule, confirmed on the
  held-out half of the telecom tasks of tau3-bench and on a second seed, with its cost on BFCL measured
  (Section 4.10, Table H5). The serving stack: patch 0050 for Inkling 2 Mini changes no token and cuts the first
  replies with no code block from 385 to 18 of 834 on an outside lab's recipe (Section 4.8b). It fixes the output,
  not the habit, and we claim no task gain from it.
- **Repair inside the weights: shown on a sealed block and on the model's own histories, after this report.** Later
  work has a weights edit that is a fix of the give-up habit at the return turn: fewer give-up replies on a sealed
  block and on the file's own histories, no harm found at the turn where the tool is absent, and none found with a
  simulated user. (At the return turn of BFCL miss_func, a tool that was withheld is back in the tool list; a give-up
  reply still says that the tool is absent or that the task cannot be done.) The edit is in a research file, not in
  a release. Its unedited base file is the candidate map of Section 4.10, which misses the returned tool more often
  than the shipped file [E7.1] and gives more give-up replies (231 against 57 on the sealed block below). On a sealed
  block of 1,200 entries, each replayed on two recorded histories, the edit cuts the give-up replies by about half
  against the base file (117 against 231 of 2,400 replies), and it also beats a placebo edit of the same size in the
  same places (117 against 191). In a read of 600 new entries where each file makes its own history (a scripted
  benchmark loop, not people), the counts are 22 against 75 for the base file and 22 against 60 for the placebo. A
  read with a simulated user (tau3-bench telecom, 114 tasks, two seeds, a margin of 8 points, one fit per file) found
  no harm in the tasks passed or in the hand-overs to a human agent. That benchmark has no return turn, so it looks
  only for side effects, and a harm smaller than 8 points can pass. Each of these reads was scored once, with its
  pass lines written before the read. Limits: on the sealed replay the edited file does not reach the shipped file
  (117 against 57 give-up replies); one model family; with the simulated user, one benchmark domain, no placebo arm,
  a test build and not a release build, and a simulator, not a person. The data and the method come with a separate
  paper.

Every number cites a row of [`evidence/EVIDENCE.md`](evidence/EVIDENCE.md) as [E#.#], and every claim is judged by a
line written before its run ([`evidence/LINES.md`](evidence/LINES.md)).

## Read more

| What | Where |
|---|---|
| The paper | [`paper/kintsugi-method.pdf`](paper/kintsugi-method.pdf) (source: [`paper/kintsugi-method.md`](paper/kintsugi-method.md)) |
| Evidence rows and pre-written lines | [`evidence/EVIDENCE.md`](evidence/EVIDENCE.md), [`evidence/LINES.md`](evidence/LINES.md) |
| The method step by step | [`evidence/ALGORITHM.md`](evidence/ALGORITHM.md) |
| Related work, with one-line differences | [`evidence/RELATED.md`](evidence/RELATED.md) |
| A patch proposal for per-call seeds in AppWorld | [`evidence/SEED-FIX.md`](evidence/SEED-FIX.md) |
| Reproduce the statistics and figures (CPU only), and what cannot be recomputed here | [`REPRODUCE.md`](REPRODUCE.md) |
| What each version changed (version 1.5: corrections of version 1.4) | [`CHANGELOG.md`](CHANGELOG.md) and Appendix B of the paper |

## The models

| Model | Code and bundles | Weights |
|---|---|---|
| Kintsugi-27B (Qwen3.8-27B at 2.47 bits per weight, one 12 GB GPU) | [github.com/professorpalmer/Kintsugi-27B](https://github.com/professorpalmer/Kintsugi-27B) | [huggingface.co/CaryPalmer/Kintsugi-27B](https://huggingface.co/CaryPalmer/Kintsugi-27B) |
| Kintsugi for Inkling 2 Mini (looped MoE, 9.07 GB) | [github.com/professorpalmer/Kintsugi-Inkling-2-Mini](https://github.com/professorpalmer/Kintsugi-Inkling-2-Mini) | [huggingface.co/CaryPalmer/Kintsugi-Inkling-2-Mini](https://huggingface.co/CaryPalmer/Kintsugi-Inkling-2-Mini) |

## Licences

- Paper text, figures and the evidence files: **CC BY 4.0** (`LICENSES/CC-BY-4.0.md`).
- Code in `scripts/`: **MIT** (`LICENSE`).
- Data: see `LICENSES/DATA.md`. In short: AppWorld results are task ids and pass / fail only (no task content, no test
  assertions), under AppWorld's terms; the openings files hold one word and one hash per task-run; text derived from
  CPython (`data/b1/population.jsonl.gz`, `data/bench/pycode.raw`) is under the PSF License 2.0
  (`LICENSES/PSF-2.0.txt`); KL sums are our measurements on the CC BY 4.0 golden set of the Qwen3.8-27B quantization
  challenge (the golden set is not redistributed here).

## Cite

Palmer, C. (2026). *Kintsugi: Where Average KL and Agent Totals Mislead at 2.5 Bits, and What Catches It*. Zenodo.
https://doi.org/10.5281/zenodo.24455575 (machine-readable: `CITATION.cff`; Zenodo gives each version its own DOI).
