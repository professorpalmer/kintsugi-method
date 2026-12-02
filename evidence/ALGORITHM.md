# The Kintsugi method as an algorithm

Status: draft in the private repo, 2026-11-21 (cleared for a public version). Written so that a reader with a quantizer, an inference engine and a few GPUs can
repeat it. Costs are the measured costs of our two runs (Qwen3.8-27B on one RTX 4070 12 GB; Inkling 2 Mini on rented
boxes), with the source. "Rig" = one RTX 4070 12 GB. Box prices are rented.ai rentals in November 2026.

## Notation

- $W = \{w_1, \dots, w_P\}$: the coded projections (Qwen: $P = 400$; Inkling: 48 expert tensors of 128 experts each).
- $K \in \{2, 3\}$: bits per weight of one projection's trellis code. A **map** $\mathbf{k} = (k_1, \dots, k_P)$.
- $B(\mathbf{k})$: bytes of the coded body; $B^\ast$: the byte budget.
- $\mathcal{R}$: the runtime settings (K/V type per cache class, head precision, drafting).
- Golden set $D$ split into a build set $D_b$ and an untouched set $D_u$.
- $\mathrm{KL}(\mathbf{k}) = \frac{1}{|R|}\sum_{r \in R} \mathrm{KL}\big(p_{\mathrm{ref}}(\cdot \mid r) \,\|\, p_{\mathbf{k}}(\cdot \mid r)\big)$
  over scored rows $R$.
- **Margin** of answer token $t$ with right token $y_t$:
  $m_t = \log p(y_t \mid \text{prefix}) - \max_{y \neq y_t} \log p(y \mid \text{prefix})$, teacher-forced on the gate's
  own prompt. Item margin $m_i = \min_{t \in i} m_t$. $m_i < 0$ means greedy decoding writes a wrong token.
- **Fragile item**: an item whose margin on the reference build is below a threshold fixed before any run
  (we used 1.0 nat).

## Inputs

1. The full-precision (or official) model and a reference forward that you trust.
2. A quantizer that can fit each projection at each width independently (we used exllamav3 `quantize_exl3`, EXL3
   trellis codes, with public Hessians).
3. An inference engine whose output is deterministic for a fixed input (batch-invariant kernels, one slot). Check
   this first (step 0).
4. A golden set for KL with a document split; task probes (below); one agent benchmark with seeds.
5. A starting map $\mathbf{k}^0$ (a published allocation or a uniform rule) and the byte budget $B^\ast$.

## Outputs

1. The shipped map $\mathbf{k}^\ast$ and runtime settings $\mathcal{R}^\ast$, or "no change" (the start stays).
2. A record: every line, written before its run, with its result, including failed lines and later corrections.
3. Confirmed numbers: each public claim re-measured on data not used to choose.

## Step 0. Make the measurement trustworthy (once per engine build)

- 0a. **Reference check.** Our forward vs an independent build on the same weights: Inkling line top-1 >= 99 % and
  KL <= 0.01 (V1). Cost: about 1 h of one A100 box (part of the $11.55 of Inkling stage 1).
  Source: lab record INKLING-MAP-STUDY # Stage 1 (a).
- 0b. **Determinism.** Run one probe twice on one file with separate server starts. Line: per-item margin spread
  < 0.2 nat; if 0, every later row runs once and noise comes from bootstrap over items. Ours: 0.0 (E1.15).
  Cost: two probe runs (about 30 min rig).
- 0c. **Engine = simulation.** The shipped file in the engine vs the same map in the reference forward: mean-KL gap
  within max(2 x the baseline's gap, 0.003); argmax agreement above the engine-to-engine floor (measured: 98.6-98.8 %).
  Cost: one full golden-set pass per arm (about 30-45 min on a rented RTX 4070). Source: lab record INKLING-2B # 2.
- 0d. **Box = rig.** If probes run on rented boxes, the box's reference probe must equal the rig's (we required every
  margin within 0.05 nat; we got 0.0000). Source: lab record TASK-DAMAGE-MAP # 03:56.

## Step 1. Fit a library once

For every projection $w_j$ and every $K \in \{2, 3\}$, fit and store the code. No new fits per map.
- Output: library $L = \{c_{j,K}\}$; a byte-exact writer $\mathrm{write}(\mathbf{k}) \to$ model file.
- Writer check: rebuilding the start map from $L$ equals the start file byte for byte.
- Cost: Qwen3.8-27B, 800 fits, about 2.0 min per layer on the rig (7,169 s of quantizer time), with the public
  Hessians (10.3 M tokens); library 15 GB. Inkling 2 Mini: Hessian capture about 1.4 h of A100 (about $3), 12,288
  expert fits on one 80 GB box; library 15 GB. Writing one map: 20 s to 6 min (disk-bound).
  Sources: lab record RESULTS # 6; lab record INKLING-MAP-STUDY # Stage 1 result; lab record V3-SENSITIVITY # 01:51.

## Step 2. Diagnose: measure KL AND task probes, per file

For each candidate file, record all of:

| Probe | What it sees | Cost (rig unless said) |
|---|---|---|
| KL on a subset of $D_b$ (T, 74 docs) | average next-token error | about 2.5 min + the write |
| KL on all of $D_b$ and on $D_u$ | the same, final | about 19 min each |
| KL by class and by named documents (long reasoning chat, non-English chat) | long-answer quality | about 1 min per document; full $D_u$ 13 min |
| Recall margins on the gate's own prompts (44 items at 117k) | deep recall, continuous | about 15 min |
| Full recall gate (24 needles + 20 code copies, free generation) at the deepest depths | deep recall, pass / fail | 25-30 min per depth |
| Agent benchmark (AppWorld test_normal, 168 tasks, one seed) | agent work | about 3 GPU-h on rented RTX 4070s (about $1-1.5) |
| Code health (HumanEval 164) | catastrophic loss only (saturated) | 73 min for BF16 on one A100 (rig time not logged) |

**Probe validation rule.** A probe may rank groups only if it ranks a known loser below the reference with an
interval that excludes 0. Our teacher-forced agent-trace probe failed this (E1.14) and was dropped as written.
**Hard items rule.** A recall probe must contain items that are hard for the reference (low margin); a probe whose
items all have margins of 2.4-7.2 nats passed a map that lost a needle (E1.7).

## Step 3. Locate: a damage map from one-group flips

- Groups $G_g$ = role x layer band (Qwen: 21 rows; same groups as the KL table so the rankings can be compared).
- Row $g$: flip group $g$ one width step in the start map, write the file, run the step-2 probes.
- Per row, per probe: change $\Delta_g$, change per MiB $\Delta_g / |\Delta B_g|$, and the hit list: items with
  $m_i < 0$ that were above 0 on the start map.
- Cost: Qwen 21 rows on one 8x RTX 4070 box: 4.79 h, about $4.27 (rig estimate: about 15 GPU-h). Inkling probe set:
  about 50 one-minute probes on one 80 GB box. Sources: lab record TASK-DAMAGE-MAP # 03:56; lab record INKLING-MAP-STUDY
  # Stage 1b.
- Report the rank correlation between KL per MiB and task damage per MiB with a bootstrap interval over groups, and
  say whether it is informative (ours: rho 0.007 [-0.558, 0.622], mostly noise; E1.10).

## Step 4. Repair: move bits to the damaged spots under the budget

1. **Hard constraints first.** A group is a source (may lose a bit) only if its row has no hit-list item and no
   named document worse than a fixed line (we used +7 %). A group is a sink only if its row raised the hard items.
2. **Exchange.** Pair the cheapest safe sources with the best sinks at equal bytes ($|B(\mathbf{k}) - B^\ast|$ within
   0.1 %), best expected net first. Plan with a discount for non-additivity (measured: two groups added to 98 %, six
   to 82 %; we planned with 0.8).
3. **Measure, do not predict.** Every candidate map is written and run through step 2. Two to five candidates.
4. **Runtime settings are repairs too.** For each runtime knob (K/V type per cache class, head precision, drafting),
   scan the options against the start on the same KL / top-1 line, and prefer spending precision where it costs
   little memory (Inkling: 40 sliding-window caches at f16 cost 240-320 MiB at any context; 8 global caches grow with
   context, so they take the cheapest type that passes: q8_0 in v1.0; q4_0 for the v1.1 default candidate, which
   passed KL, memory, speed and recall at 117k and 245k, E2.15-E2.18). Cost: one KL pass per option (minutes).

## Step 5. Gate: lines written before each run

Rules:
- **R1.** Every line is written (with a time) before the run that it judges. A wrong line is changed only for later
  runs, and the change is recorded with its reason. A line missed by any margin is a miss (+7.9 % against +8 % is a
  miss; E2.12).
- **R2.** When a line fails for a reason found after the run (e.g. a noise floor below the line), the verdict is
  recorded as "FAIL as written" next to the diagnosis; the decision to proceed is recorded as a decision, not as a pass
  (E2.6 F3, E2.2 top-1).
- **R3.** No best-subset quoting: only the pre-declared pooled number counts (+8.6 % on one pair of runs was not
  quoted; E2.12).
- **R4.** Fragile items (reference margin below the threshold) are defined before the run. They make no "must keep"
  rule, but a release gate still counts them (E1.6).
- **R5 (added 11-22).** A KL or a recall pass does not replace a gate on the shipped task path. The release gates
  include the agent harnesses through the release launcher (G6) and a bad-token check (GATE P); the Inkling engine
  fault of E1.21 passed KL and failed every harness.
- **R6 (added 11-22).** When a task gate fails on behaviour that could come from the model, write a rule that
  separates model from engine before the check: the same task repeated on our build and on a reference build, with a
  count line written first, and the model's own probabilities at the failing step with the grammar on and off. The
  failed gate stays failed in the record whatever the check says (E1.24, E1.25).

Line types we used (all with the values written before the run):
- KL non-inferiority / superiority: relative change $\rho = \mathrm{KL}(\mathbf{k}) / \mathrm{KL}(\mathbf{k}^0) - 1$
  with a paired bootstrap 95 % interval over documents; e.g. "interval below 0" or "at least 10 % lower and interval
  below 0" (10,000 resamples).
- Class lines: no class worse by more than 2 %; named documents within +25 % of the reference.
- Recall: all items right (24/24 + 20/20) at each gate depth; no non-fragile item under 0 in margin form.
- Agent: pooled count over two seeds at least a fixed number AND exact two-sided sign test on discordant pairs not
  significantly worse ($p \geq 0.05$). "Better" only with $p < 0.05$. **Correction (paper v1.1):** the task-runs of
  one seed share one random stream when the client sends one seed on every call, so this task-level test is too
  optimistic. Use the difference on each seed, the design-effect test and the cluster-robust interval (paper Section
  4.1, `scripts/gg_seed.py`), at least three seeds for a claim of a difference, and per-call seeds in the client
  (`SEED-FIX.md`).
- Free generation: for each item of the deep recall gate, the answer, how the reply ended and the thinking length,
  compared with the reference file on the same items. A fixed length limit is not a validated pass line. Do not tune
  a map until one item passes: it can move the event to other items (paper Section 6).
- Health: HumanEval at least a fixed count (saturated; never used to rank).
- Speed (for runtime repairs): at least a fixed gain over off, pooled over all pre-declared runs.

Ship rule: a candidate replaces the start only if every line holds AND it is better on at least one task gate beyond
its noise. Otherwise the start stays and the study is reported as negative or neutral.

## Step 6. Confirm on data not used to choose

- Re-run the winner and at least one never-selected reference arm (BF16 or the start file) on fresh agent seeds and
  held-out documents, with the same harness and settings. Paired test as in step 5.
- A public claim stands only if it holds on the fresh data. Otherwise it is corrected in public with the reason.
- Cost (ours): fresh AppWorld seeds 102 + 103 for the shipped file on one 8x RTX 4070 box: $3.30; for BF16 on two
  A100s: about $14; for the weights-only arm: about $14.6. Total of the fair test: $31.91. Recheck of the Inkling
  head-to-head: about $2-3. Source: lab record LOG-lab # 14:29, # 14:30.
- A result that was never selected can still be re-checked before a public claim, with a keep-or-drop rule written
  first. Inkling M2 vs Unsloth's setup: "better" on 102 + 103 held on 104 + 105 (E3.12, E3.13).

## Step 7. Publish the seams

Keep failed lines, rejected repairs and corrections in the public record (the "gold seams"). Report every candidate
that was measured, not only the winner.

## The habit procedure: one decision at a time (added 2026-11-27, for paper v1.4)

Steps 0 to 7 gate a map on totals. This procedure works on one decision. A *decision-point habit* is a choice that a
model makes at one kind of turn, at a rate that a count over many entries can measure (paper Section 4.10; evidence
rows E7.1-E7.19 and E8.1-E8.13). The steps are H1 to H7. The paper orders them in two parts: the diagnosis (H1, H2) and
the lever (the cheap levers of H4 and H6 first, then H5; the habit card is H7). Rules R7 to R14 came from failures on 2026-11-27 and are part of the
procedure. Costs are the measured costs of our runs.

### H1. Detect: split a benchmark by turn type

- Input: the per-entry transcripts of two files on one benchmark (a candidate and the reference build, or the parent).
- Write the class rule first: one class for each turn, or for each failed run. Then count each class for each file,
  and test each class with the exact sign test on the paired entries.
- A class found this way is found after the fact. Record how many classes you looked at (ours: 1 of about 10). It is
  a lead until H2 repeats it.
- "No class holds the gap" is a result, and it is reported (the Inkling turn split, E7.10).
- Cost: CPU only. Sources: E7.1, E7.10.

### H2. Freeze and replay: one history, one deciding call

- **Unit.** The one model call that decides the turn, on one recorded history. Keep the exact request body of every
  call of the live run. A record that does not hold every token of the history cannot be replayed (ours: the
  benchmark record lost a short text before 63 % of the tool calls, so the histories were made again; E7.2).
- **Replay.** Send that request to each file again: the same seed, the benchmark's temperature, the prompt cache off.
- **Validity checks, before any count is read:**
  - *Token counts.* The prompt token count of every replay equals that of the live call (ours: 200 of 200 and 198 of
    198).
  - *A self-repeat.* Run the reference cell again with the same seeds, and once with other seeds. The replay noise F
    is the larger difference, and at least 2 (ours: 0 of 200 units differ).
  - *Live against replay.* A file on its own history repeats its live call on the outcome that the rule reads
    (call / no call; expected: 90 % or more of the units; ours: 95.0 % and 89.4 %, across machines).
  - *The 2 x 2.* Two files on two histories, with the line "the gap reproduces" written first (a size, a p and
    more than 2 x F). Report whether the gap depends on the history (ours: it does; the reading was "mixed").
- A turn with no model history (the first call of a task) needs no recorded history: the built request is the whole
  state. Check that the built request equals the recorded one (ours: 2,014 of 2,014; E7.11).
- Cost: about 35 minutes for one file on one history on one 12 GB card (about 200 units), against about 9 hours of
  model time for the benchmark run. The first-call replay: 834 calls in about 70 minutes. Sources: E7.2, E7.11.

### H3. Two miss rules

- Rule 1 is the narrow rule that the lines use (ours: the reply has no tool call). Rule 2 is the strict rule (ours:
  no call names the returned function). Fix both before the run. A rule that is added after a result is exploratory,
  and the text says so.
- Give every count under both rules. Say which results hold under both. A result that holds under one rule only is
  "suggestive", not shown (E7.9).

### H4. Controls

- **An instrument control on every set.** On each new set of entries, run one comparison whose gap is known (ours:
  the candidate map against the shipped file), with its own line. If the control fails, no other line of that set is
  read (E7.15: it held; E7.16: it failed, so the lines of the sealed read were not read).
- **Seed twins for the noise floor.** Fit the group under test again with other seeds, with nothing else changed, and
  count each twin on the test set. The *twin range* T is the largest difference in misses between two twins. It is the
  amount that the count moves from the rounding of a fit alone. Ours (paper v1.4, E8.5): three new fits of one group
  of 208 projections; a new seed moves a file's count by up to 8 misses of 230 units under rule 1 and 11 under rule
  2. A twin fit took about 17 GPU minutes, and each twin file one replay cell for each history.
- **A sealed half, with lines before the read.** Generate fresh entries with the structure of the benchmark, check
  that they do not overlap the public entries, and split them into a development half and a sealed half. Commit the
  split seeds before the split. Write the lines for the sealed half after the development result and before the
  read. Read the sealed half once.
- **Levers on the frozen turn.** Other wordings of the last user message, the sampler with three or more seeds, the
  serving options (the thinking of earlier turns, the reasoning effort), and the parent weights in one setup (one
  card, one engine build). Each has a line or is marked as a report (E7.4-E7.7).
- **Does the decision cost the task?** A habit read has two parts: is the decision different, and does it cost the
  task. Test the second part with the task held fixed (runs of one task with and without the event), not with the
  raw split, which mixes in the difficulty of the tasks (E7.13).
- Cost: a wording or sampler cell costs one replay cell. The private set of v1.3: 28 replay cells and 7 guard cells
  on the development half (about 1.7 hours with its live histories), 10 and 3 on the sealed half (about 0.9 hours),
  on one rented box with eight RTX 4070 Ti SUPER cards. Sources: E7.15, E7.16.

### H5. Locate: tensor copies between two files

- **What it needs.** Two files from the same parent weights, with the same bit layout in the copied groups. Then a
  copy is byte-exact. Check every built file by tensor hashes against both parents: every named tensor equals the
  donor's, and every other tensor equals the base's.
- **Arms.** First the complements (the fits against the other tensors; the kind halves; the layer halves). Then the
  splits of the half that carries. Write the "carries" rule before any cell: a share of the gap, a p, and the noise
  rule.
- **The noise rule.** An arm counts only if its difference to its reference is at least twice the twin range T of H4,
  and above the replay noise F. Without twins, a difference between two fits has no noise floor (rule R9).
- **The test of a located group is the reverse copy.** Put the donor's group into the file that has the habit (a
  graft). A graft is read on the sealed half, with its lines written first (rule R7).
- Count the tests and say that no correction was made, or make one. Give both miss rules.
- Our status: on the public entries the fits carry the gap between two same-map files under rule 1, and we report it
  as suggestive only (E7.9). On a private set the answer is mixed, and a graft chosen on the development half was not
  confirmed on the sealed half (E7.15, E7.16).
- Cost: a copy takes under a minute per file (CPU); each arm is one replay cell per history.

### H6. The serving check: what the client receives against what the model samples

- Before you read a habit as a property of the weights, compare the sampled token stream with the fields that the
  server returns. Count: tokens of (request + returned thinking + returned text) against the completion tokens of the
  sampled reply. A difference means that the client does not see all that the model wrote.
- Read the raw continuation of some units with the id of every generated token, and cut it into blocks. Look for a
  block that the chat parser drops.
- Ours: the "one sentence and no code" first reply of Inkling 2 Mini is what the client receives. In most such
  replies the model writes the action in a second block, and the server drops it because the request declares no
  tools. So a part of the habit can sit in the serving stack (E7.19). The same holds for token caps and parsers
  (paper Section 4.8). By token ids the dropped block is shaped like a tool call (E8.2).
- A habit that the serving stack makes is removed in the serving stack, and that is a separate test with its own
  line. Ours (E8.3): a test proxy gives the dropped block back as code. The dead turns of 40 full tasks fall from 72
  to 4 with no weight change. A pass gain is not shown, and the pass part missed its line by one task. A larger test
  with a new return rule (E8.12) cut most dead first replies again, and the return arm passed fewer tasks in both
  files (not significant): the reading is "not shown". A lever that removes a dead turn can still fail to raise passes.
  Check what the client then sees, not only that the returned code runs: a returned bare call prints nothing.
- Cost: CPU for the token count; a few GPU minutes for the block read.

### H7. The habit card: the cheapest lever, what it buys, what it costs

- For each habit write one row: where it shows; the cheapest lever on record; what the lever buys (counts under
  both miss rules); what it costs; the evidence rows.
- Order of the levers by cost: the prompt (a wording, a template option), then the serving stack (a parser, a cap,
  an effort setting), then the weights (a fit or a map, with twins and a sealed read).
- A cost that is not measured is written as "not measured" or "open". No row says that a habit is gone.
- Name the serving stack of every count: a lever outside the weights changes what a comparison of weights measures.
- Ours: paper Table H5 (three habits, two model families).

### Rules added with the habit procedure (2026-11-27)

- **R7. A development lead is a lead, not a result, until the sealed half reads it.** You may choose an arm after a
  look at the development half. Then write new lines, say in the text that the arm was chosen after the look, and
  read the sealed half once. Do not pool the two halves for any number (E7.15, E7.16).
- **R8. Size the set by the effect.** Before the run, write the count difference that you expect on the set and the
  p that it can reach. A set that can show the known effect only at p near 0.05 gives "not shown at this size", not
  "absent" (E7.15: a gap of about 15 misses was expected on 230 units).
- **R9. One fit per file is one draw.** A difference between two files with one bit map can come from the fits or
  from the rounding of one fit. Do not read it as a property of a fit method until seed twins give the noise floor
  (H4), and do not rank two sets of fits by one turn of one benchmark.

- **R10. A control needs the same noise floor as the claim.** A control that compares one fit of one file with one
  fit of another can fail by the rounding of a fit alone. Ours: the control gap was +21, +16 and +2 misses of 230
  units on three parts of the private set, with a twin noise of 8 to 11. Use several fit draws for each file in the
  control, or a larger set (E8.5, E8.6).
- **R11. Read each cue apart.** A graft can lower the misses under one user line and raise them under another. Ours:
  four grafts miss less under the vague lines and more when the user names the function (E8.6).

- **R12. Read a file as a family of fit draws, and write the size clause with care.** A family is the file with
  three or more new fits of the group under study. A gap between two files counts when every member of one family
  is above every member of the other, the gap is large against the range inside a family, and the by-entry test
  holds. Ours (E8.7): the first two size clauses measured the gap against the range of the HIGHER family, which one
  high draw makes large; both failed a gap with no overlap and p 1e-13. One clause was amended after the read (the
  nearest members are apart by the larger range or more). An amended rule is a pass after the fact until a sealed
  set reads it.
- **R13. Check a text classifier with blind readers before its count is a score.** Ours (E8.7): the first classifier
  of "says the tool is absent" had a precision of 0.62 against two readers; the second passed on a fresh sample.
  A rule-1 miss held two kinds of reply (the absence belief, and "noticed, asks first"), and a graft moved only the
  second kind.
- **R14. Measure the cost of a lever on the other turns, with the words of the reading written first.** Ours (E8.8):
  stripped thinking is free on 216 earlier tool turns of short conversations. Say what the test cannot show (agent
  tasks, long sessions, free text, long context).

## Total cost of one pass (measured, rounded)

| Model | Fits | Locate (table) | Candidates + gates | Confirmation | Total |
|---|---|---|---|---|---|
| Qwen3.8-27B (V3s + V5 + task-damage map) | about 2 h rig | about 15 rig-h (KL table) + $4.27 box (task table) | about 25 rig-h + AppWorld arms (estimate $10-15; not summed from the rentals log) | $31.91 | about 3 rig-days + about $50 of boxes (estimate) |
| Inkling 2 Mini (stages 1, 1b, 1c, 2b gate) | $11.55 (incl. Hessians, reference check) | $6.65 | $2.05 + about $1 of 4070 box | not run (gap) | about $21 of boxes + rig hours |

Sources: lab record INKLING-MAP-STUDY # Stage 1c log (track total $20.25); lab record TASK-DAMAGE-MAP # Where it runs;
lab record LOG-lab. Rig hours for the Qwen KL work are from the V3 / V5 logs; they are approximate.
