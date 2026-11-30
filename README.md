# The Kintsugi method

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24455575.svg)](https://doi.org/10.5281/zenodo.24455575)

Find where an LLM agent's decisions go wrong (act, ask, give up), and repair each fault at the cheapest layer: the
prompt, the serving stack or the weights. Paper and evidence by Cary Palmer. Current version: 1.4 (2026-11-28).

## Start here

Average metrics (KL, top-1 agreement, benchmark totals) can show two builds as equal when they make different
decisions at single points of an agent task. The method finds those points, freezes them, replays them and locates
the cause. Then it repairs the fault at the cheapest layer that moves it.

Most of the paper is about 2.5-bit quantized builds, because quantization amplifies these habits. The habits
themselves come from the full-precision parent, so the method works on full-precision models too. Example: patch 0050
for Inkling 2 Mini (the official weights) gives back the code that the server dropped when the request declared no
tools. Mia's AI Lab shipped it in their TensorFold recipe v3.5
([post](https://x.com/MiaAI_lab/status/2127398503361974383)). This case comes in paper version 1.5.

## Main claims (version 1.4)

- **Task gates, not average KL, choose the bit map.** Kintsugi-27B (Qwen3.8-27B at 2.47 bits per weight, one 12 GB
  GPU) reaches the agent scores of the full-precision model on the tasks we gate on (paper title and Sections 4.1-4.6).
- **Decision-point habits.** A procedure to detect a habit that a benchmark total hides, to replay it and to locate
  it by tensor copies, on two model families (Section 4.10).
- **Repair outside the weights is shown:** a 141-word tool rule, confirmed on the held-out half of the telecom tasks
  of tau3-bench and on a second seed, with its cost on BFCL measured (Section 4.10, Table H5).
- **Repair inside the weights is open:** the first designed fits did not move the habit.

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
| What each version changed | [`CHANGELOG.md`](CHANGELOG.md) and Appendix B of the paper |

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

Palmer, C. (2026). *Kintsugi: Task-Gated Repair Reaches Full-Precision Agent Scores at 2.5 Bits*. Zenodo.
https://doi.org/10.5281/zenodo.24455575 (machine-readable: `CITATION.cff`; Zenodo gives each version its own DOI).
