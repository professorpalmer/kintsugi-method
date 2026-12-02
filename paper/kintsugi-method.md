# Kintsugi: Where Average KL and Agent Totals Mislead at 2.5 Bits, and What Catches It

Cary Palmer

*Version 1.5.0 (2026-12-02). Every number cites a row of `evidence/EVIDENCE.md` as [E#.#]; `REPRODUCE.md` says how to recompute each one. Appendix B lists what each version changed.*

*Status of this document.* This is the long project report and evidence archive of the Kintsugi work. Version 1.5
corrects version 1.4 and adds the results of its reviews (Appendix B lists every change). It is the final version of
this report. Later results go to separate, shorter papers.

---

## Abstract

Low-bit quantization is usually tuned on an average error such as KL divergence. We gate every bit map of 12 GB
builds (about 2.5 bits per weight) on task probes, with pass lines written before each run. On Qwen3.8-27B, six maps
of one size and codec score 586 to 680 of 834 AppWorld task-runs, out of KL order. Uniform and HAWQ-style maps are
level with BF16 at the seed level (630 and 637 against 614; intervals down to -32 and -24; the two seeds go opposite
ways). The gate catches
lower-KL maps that lose (586). A repaired map, found by class-level KL, scores above BF16 on four seeds (+140 of
1,668); a line written first kept it out of the release. The shipped file passes 507 against 461 of 800 BFCL
multi-turn entries in BF16's setup, and is level with BF16 in one run on 278 tau3-bench tasks (214 against 216). A
second family, Inkling 2 Mini, is level with its official weights (596 against 592 of 672).
Such results sit at single decisions. At the BFCL return turn of a held-back tool, BF16 misses 61 of 200 frozen
turns and our file 36 (rule 1, p = 1.1e-4; rule 2, 77 against 59, p = 0.013); over the category, each model on its
own history, our file passes 117 against 94. We give a procedure: detect a habit by turn type, replay the deciding
call, find its cheapest lever and its cost. At effort xhigh, a 141-word rule lifts held-out telecom tasks of
tau3-bench from 37 to 50 of 56 (one-sided p = 0.0012); at medium effort it costs BFCL multi-turn tasks (151 to 140 of
200). Two more levers have supporting evidence. Repair inside the weights is open. We did not invent the quantizer,
the codec or the bit allocation.

## 1. Introduction

Post-training quantization (PTQ) makes a 27B model fit a 12 GB consumer GPU at about 2.5 bits per weight. Two
questions decide the result: which parts of the model keep more bits, and which runtime settings (K/V-cache type,
head precision, drafting) are safe. Most allocation methods answer the first question with a proxy (Hessian
curvature [HAWQ], activation salience [AWQ], reconstruction error [GPTQ]) or with an average output error (perplexity,
KL divergence [Unsloth; LookAtMyQuant]). Task accuracy is then measured once, at the end.

This paper reports what happened when we gated every bit map and every runtime setting on tasks that users of a
12 GB build run: recall of an exact fact or a code function 117k-245k tokens back, long chat answers, and a
multi-step agent benchmark. Appendix B gives the history of the versions.

**Decision-point habits, from diagnosis to lever** (Section 4.10). A benchmark
total can hide a choice that a model makes at one kind of turn. We give a procedure in two parts. *The diagnosis:*
detect the turn by a split by turn type, freeze one history, and replay the one call that decides the turn. *The
lever:* on the frozen call, look for the cheapest change that moves the rate, in this order: the prompt, the serving
stack, the weights. Then state what the change buys and what it costs, and confirm it on data that the search did
not use. Outside the weights that last step is done for one habit: the early hand-over of a telecom agent, repaired
at effort xhigh on the task score of 56 tasks held out from drafting the rule (all 114 telecom tasks had informed the
first reading of the failures, before the split) and on a second seed. Two more habits have repairs with supporting
evidence, which we name as such: stripped thinking at the return turn (on fresh entries, for the
candidate map) and one declared code tool at the first call of Inkling 2 Mini (by reading words written first).
Inside the weights it is open: a map that is built to remove a habit and is confirmed on held-out
turns does not exist yet, and the first designed fits did not move the habit.

The observation itself is not ours alone. Others have reported that an agent or tool-use total can hide changes in
single decisions under quantization: a flat task score with more of the full-precision model's own tool errors
[Jang et al.], more missed tool calls at 4 bits in a small model [Roshaan et al.], changed single decisions under
stable function-calling scores [Ponrajan et al.], changed solve paths of coding agents [Mehboob et al.], and
capability classes that hold or drop [ACBench; Prejzner]. We make no claim of novelty for that observation. What this
paper adds is an instrument and a record for one decision: a replay of the frozen call with validity checks; two
miss rules; a check against the parent weights in one setup; a reading of the mechanism; a locate attempt by tensor
copies, tested on a private set with sealed parts; seed twins, which give the noise floor of one fit; the finding
that a client can receive less than the model samples, with a serving-side test of it; the split of a habit read
into "is the decision different" and "does it cost the task"; and a card that names the cheapest lever for each
habit, with its cost.

- *Detect.* A candidate map has level totals on two agent benchmarks. A split by turn type shows one turn where it
  differs. When a held-back tool comes back (BFCL), it gives no call in 48 of 198 entries, against 28 of 199 for the
  shipped file [E7.1].
- *The mechanism.* In most of these misses the model says that the tool is not there, while the updated tool list is
  in its prompt. It keeps its earlier belief over the tool block [E7.3].
- *Replay.* One frozen history and one call per entry repeat the gap in about 35 minutes for each file. In one
  setup at temperature 0.001, BF16 misses 61 of 200 return turns and the shipped file 36 [E7.4]. On the whole
  benchmark, the shipped file run in the exact setup of the benchmark's BF16 arm passes 507 against 461 of 800
  entries (+46 [+21, +71]). The setup moves which entries pass, not the total: +2 against the release setup
  (p = 0.91) [E8.17]. A depth test puts
  neutral text in front of the conversation: the rates of the shipped file and of the candidate map hold to about
  118,000 prompt tokens [E8.4].
- *The cheapest lever is in the prompt.* On the frozen turn we tested the wording, the sampler and the serving
  options [E7.5-E7.7]. A user line that asks for the last request again makes most misses go away. A template option
  that strips the thinking of earlier turns removes 40 % to 62 % of the shipped file's misses on the public entries
  [E7.5]. On fresh entries in live runs the drop for the shipped file is not shown (40 -> 30 of 299, p = 0.13); for
  KL-tools-3 it is 76 -> 30 of 300 (p = 7.7e-10) [E8.8]. On 216 earlier tool turns of conversations of the same kind
  the option costs nothing [E8.8]. On AppWorld no cost is shown at two seeds (seed 141: 150 against 140 of 168 tasks,
  p = 0.041; seed 142: 147 against 150, p = 0.66; pooled p = 0.35); it is not shown free [E14.1].
- *The weights are the slow lever.* On the public entries, tensor copies between two files with one bit map suggest
  that the fits carry their gap, and that the head and the other tensors do not. The result does not hold under
  every miss rule, and on the development half of a fresh private set the gap between the two files is not shown.
  We call the result suggestive only [E7.9, E7.15]. Seed twins then gave the noise floor: a new seed of the fits of
  one group moves a file's count by up to 8 misses of 230 units under rule 1, and 11 under rule 2 [E8.5]. The lead
  of our one graft over the shipped file is of that size. The graft's cut against its own base is larger. But the
  control failed on both sealed reads, so by the rules written first no graft is confirmed. When the user names the
  function, the grafts miss more often than their base [E7.16, E8.6]. A read with four fit draws for each file then
  put the gap of the candidate map in the replies that say the tool is absent: 7 to 20 of 599 units for the shipped
  family, 41 to 60 for the candidate family. The size clause written first missed by 1.8 and was amended after the
  read; its test is a sealed half, which is not reported in this document. After the fact, the grafts lower the replies that notice the
  tool and ask first, not the absence belief [E8.7]. Then we fitted the weights *for* the habit: two fit objectives
  designed to lower the absence belief, four draws each, read against that family control on a second box. Neither
  moved it out of the spread of the base family: one raised it (a mean of 74.5 against 50.2 of 599 units), and one
  lowered it by 23 on average but turned those replies into questions, with no fewer turns without a call. By the
  line written first, this route closes at this dose [E8.16].
- *A second family.* On Inkling 2 Mini, a pre-registered confirm on fresh tasks passed its three lines, and its
  lines passed again on two fresh seeds. Over four seeds, the first reply that the client receives has no code in
  42.6 % of the calls for the official weights, 46.3 % for a public 2-bit file and 10.8 % for our map. Our map is
  below the public file on each seed. This decision has no measured task cost: it marks a departure from the parent
  that the task total does not show [E7.11, E7.13, E8.1].
- *There the cheapest lever is in the client's request.* In most replies with no code, the model wrote its first
  action in a second block, shaped like a tool call, and the server dropped it [E7.19, E8.2]. With one code tool
  declared in the request, no first reply is dead for any of the three files (for the official weights: 261 of 417
  dead with no tool, 0 with it), by reading words written first. The client must also execute the tool calls: a
  client that runs only fenced blocks gets nothing from the official weights. Full-task pass rates with the tool
  are not measured [E8.9]. On 1,000 single-turn BFCL entries with their tools declared, our map's native tool calls
  pass as often as those of the official weights (889 and 889; paired 30 against 30; the public 2-bit file 888),
  so by the rule written first
  no loss on the native tool channel is shown. The decision is a choice of channel, not a loss of tool-call skill
  [E8.10].
- *The next lever is in the serving stack.* A test proxy that gives the dropped block back as code lowers the first
  replies with no code from 42.7 % to 1.7 % (public 2-bit file) and from 14.9 % to 0.7 % (our map). On 40 full
  tasks the dead turns fall from 72 to 4, with no weight change. A pass gain is not shown: the pass count is 26
  against 29 of 40 [E8.3]. A larger test with a new return rule, on the tasks where the first reply has such a
  block, gave the same picture: most dead first replies go (90 to 16 and 31 to 7), and the return arm passes fewer
  tasks in both files (62 against 71 of 115; 38 against 41 of 56; not significant). Giving the hidden call back as
  code removes most dead first turns, but it does not raise task passes [E8.12].
- *A repair outside the weights, on tasks held out from drafting it (27B, tau3-bench, effort xhigh).* In a trial of
  the telecom tasks of tau3-bench, the failures end with a hand-over to a person: often the agent never asked about
  the user's situation, or it handed over before any step on the user's side. That first reading used all 114
  telecom tasks. Then we split them by task type into a development half and a held-out half, before any new row. At
  reasoning effort xhigh, a 141-word general rule, written from the development transcripts only and frozen before its
  first development row, ran once on the 56 held-out tasks of the same types: 50 against 37 pass (exact McNemar,
  one-sided p = 0.0012, two-sided 0.0023), on a second simulator seed 53 against 35, and airline and retail do not
  move (137 against 138 of 164). On seed 300, all hand-overs before a step on the user's side go from 10 to 2 (on
  the failed task-runs, 7 to 0) [E8.14, E10.5]. Each run shares one
  simulator seed over all its tasks, as AppWorld shares one seed (Section 4.1); the second seed is the check of that
  [E8.14].
- *The trade.* The same rule costs tasks where no person can act: on BFCL v3 multi_turn_base 151 against 140 of 200
  (two-sided p = 0.013, at the default medium effort; the gain at medium effort is not measured), and one reply asks the user for a password. So release v1.2.3 ships it as an option that is off by
  default, with that reason in its notes [E8.15]. The rule moves replies from "give up" to "ask"; whether "ask" is right
  depends on who can act (Section 6, Table H6).
- *The open step.* Neither build was made to change a habit, and the first fits designed for that did not. A map
  that is built to remove a habit, and then confirmed on held-out turns, is the step that this paper does not have.

**What the title says.** On both families, the builds that came out of the task-gated loop reach the AppWorld
scores of the full-precision weights (Section 2 defines the term). On Qwen3.8-27B these are the shipped build and the
map that the loop repaired. The shipped build is the published bit allocation with our fits, an exact head and our
runtime settings, each change gated on tasks. It is level with BF16 on the standard split, and above BF16 at
temperature 1.0 on the harder split [E3.7, E3.16, E5.4]. On BFCL v3 multi-turn, run in the exact setup of the
benchmark's BF16 arm, it is "above BF16 in the same setup" by the words written first (507 against 461 of 800) [E8.17]. The repaired map (KL-tools) was found by class-level KL and
gated on tasks. It is level with the shipped build on four seeds of the harder split, and above BF16 on the same
seeds [E6.6]; it did not ship (Section 4.4). On Inkling 2 Mini the build is M2: the loop chose its map and repaired
its K/V setting by cache class, and it scores 596 against 592 of 672 for the official weights [E4.8]. So "repair" in
the title is the loop (diagnose, locate, repair, gate), not the 27B bit allocation, which is the published one
(Scope, below). Both builds have about 2.5 bits per coded weight: 2.47 and 2.44 [E4.1, E2.5].

**What reaches full precision, and what the task gate adds.** On the harder AppWorld split (seeds 106 and 107,
834 task-runs per arm), BF16 scores 614. Four maps that no task gate chose (the uniform map, the HAWQ-style map, the KL-only winner and KL-table B)
are not separated from it at the seed level: the uniform map 630 (+16, cluster-robust 95 % [-32, +64]), the
HAWQ-style map 637 (+23, [-24, +70]), the KL-only winner 610 (-4, [-50, +42]) and KL-table B 586 (-28, [-75, +19];
p = 0.24) [E10.1]. "Level" here is the seed-level test, not agreement of the seeds: on seed 106 the uniform and the
HAWQ-style maps are above BF16 (sign p 0.049 and 0.0035), and on seed 107 they are below it. The shipped map, which
we chose on the selection seeds 100 + 101 and not on these seeds (later candidates were held against it here; Scope,
below), is above BF16 on the same seeds: +56 (+32, +24) in the 12 GB
setup [E5.2], and +56 in BF16's own setup (seed-level p = 0.014, [+11, +101]) [E5.5]. So, at this resolution, maps of this codec and these fits are level with BF16 or above it. What
the task gate adds is two things. It catches the lower-KL maps that lose to the shipped file (KL-table B, -84,
seed-level p = 2.5e-4; the KL-only winner, -60, p = 0.0078), which average KL would have chosen [E5.2]. And it did not
reject the one repaired map that class-level KL found, KL-tools, which is above BF16 (+66 on these seeds, [+20, +112], p = 0.0052; +140 of
1,668 over four seeds) [E10.1, E6.6]. The shipped file itself is the published allocation with our fits (Scope,
below), and it is above BF16 at temperature 1.0 too (+117 of 1,668) [E5.4].

**The other main results.**

1. **At temperature 1.0, a 2.47-bit build scores above BF16 on the harder agent split, and at that temperature the
   lead is in the weights** (Section 4.2). The shipped 27B file leads BF16 on AppWorld test_challenge on each of
   four seeds (+32, +24, +35, +26 of 417; seed-level p = 5.1e-4) [E5.4]. The same file in the exact setup of the BF16
   run scores 670 against 614 [E5.5]. At temperature 0 (greedy, one run of 417 tasks for each arm) the lead is +11
   [-5, +28] (p = 0.24), and one greedy run cannot show whether it is smaller than the lead at 1.0 [E5.18, E6.1]. On
   the standard split the two were level (Section 4.6).
2. **The lead is one end-of-task habit of the base model** (Section 4.3). On test_challenge, 369 of 417 tasks need an
   action and no answer, and the prompt says so in every call. A run that passes an answer anyway fails the
   evaluator's answer test. Every arm does this, BF16 included; BF16 does it in 258 of 1,668 task-runs, the shipped
   file in 112. Wrong or missing actions are level over all eight arms. With the unasked-answer runs counted as
   passes (a class added after the first reading showed it), the shipped file and BF16 are level, and the bit maps
   of Section 4.4 are within 26 task-runs of each other [E6.4]. Reasoning effort xhigh lowers the habit (3 against 13
   runs on a targeted set, p = 0.013); one targeted sentence at the default effort does not (10 against 13,
   p = 0.65) [E6.9, E6.10].
3. **Average KL does not rank bit maps** (Section 4.4). At the same size and in the same codec, six maps score from
   586 to 680 of 834 task-runs; the KL order and the task order do not agree [E5.2, E5.13].
4. **A class-level KL table found a repair in context** (Section 4.4). The repaired map scores 70 task-runs above
   the KL-only winner. Its 8 raised projections alone give +53 (seed-level p = 0.021), and the 13 cuts alone give +38
   (p = 0.097, not separated from 0), so by the line written first the raises carry it, and "both parts help" is not
   excluded at this power. The same band costs nothing when it alone goes to 2 bits in the shipped map [E5.2, E5.12,
   E6.5].
5. **Most of our mechanism hypotheses for the map losses failed, and we report each one** (Sections 4.4, 4.5, 4.7).
6. **Lines written before the runs held two lower-KL maps out of the release** (Sections 4.4 and 6): KL-tools, on a
   free-generation line, and a later candidate, on a rule for both agent benchmarks [E5.26, E6.14].
7. **On Inkling 2 Mini, a model of another lineage, the headline is a task result** (Section 4.7): with the setup
   equal, our build scores above a public 2-bit file (598 against 579 of 672, seed-level p = 0.019) and is not
   worse than the official weights [E5.22, E5.23]. The KL gap to that file belongs to the codec, the fits and the
   engine format, not to our per-group map [E5.20].

8. **An independent test by another lab found a serving defect, and we fixed it** (Section 4.11). With the drafter
   on and more than one request on a server, 17 of 1,164 answers broke; with one request, or with the drafter off,
   none [E9.4]. We found the cause in the engine (a state cell moved without its saved rollback copies), and release
   v1.2.2 fixes it [E8.13]. The lab's report is not quoted in this version, pending the lab's permission.

**Two findings about the instruments.**

- **Seed clustering** (Section 4.1). The AppWorld client sends the same seed on every model call, and the server makes
  a new sampler from that seed for each request. All task-runs of one seed thus share one random stream. Every
  AppWorld claim here has a design-effect p, a cluster-robust interval and the per-seed signs [E5.1, E5.28].
- **Teacher-forced instruments are blind to free generation** (Section 6). KL, recall margins and the held-out
  recall test score forced tokens. A free-generation check found a change in thinking length that none of them
  showed. A line on output length then misread it: a forced reading under BF16 shows a departure that both quantized
  files share, not damage in the new map [E5.26, E5.31].

**Contributions.**

- A procedure for decision-point habits in two parts, on two model families: the diagnosis (detect by turn type,
  freeze and replay) and the lever (the cheapest change that moves the habit, with its cost: Table H5), with a
  repair outside the weights that is confirmed on held-out tasks and a second seed, with its trade measured where no
  person can act; a locate attempt by tensor copies and a designed fit that failed its line; blind recounts of
  versions 1.3 and 1.4; and a plain statement of the step that is missing (Section 4.10). That a total hides per-decision changes under quantization is prior work
  [ACBench; Jang et al.; Roshaan et al.; Ponrajan et al.; Mehboob et al.; Prejzner]; our part is the instrument (the
  replay with its validity checks, the two miss rules, the parent check in one setup, the sealed parts, the seed
  twins), the mechanism reading, the client-view finding with its serving-side test, the task-cost split and the
  habit card.
- A reproducible loop (Section 3; full version in the supplement `evidence/ALGORITHM.md`): fit once, diagnose with KL and
  task probes, locate with one-group flips, repair under a byte budget, gate with pre-written lines, confirm on
  fresh data, and keep failures in the record.
- A measured case in which a 2.47-bit build scores above its BF16 reference on a hard agent split at temperature
  1.0, with controls that put the lead in the weights at that temperature, a temperature-0 control, and the
  mechanism: one habit of the base model whose rate the quantized files change (Sections 4.2, 4.3).
- Evidence on a dense hybrid model that average KL does not rank bit maps by task quality at 2-3 bits, on agent
  work and on held-out long-range recall, and a list of the mechanism hypotheses that failed (Section 4.4). Four
  maps that no task gate chose (the uniform map, the HAWQ-style map, the KL-only winner and KL-table B) are not separated from BF16 at the seed
  level, with intervals down to -32 to -75 task-runs; the task gate catches the lower-KL maps that lose to the shipped
  file and did not reject the one repaired map, found by class-level KL, which scores above BF16 (Section 1, "What
  reaches full precision").
- A repair in context: class-level KL pointed at one layer band, the repair was fixed before its results, and the
  repaired map (KL-tools) scores 70 task-runs above the KL-only winner (seed-level p = 0.0017) [E5.2]. A split test
  puts the gain in the raised band [E6.5]. The repaired map is level with the published allocation on agent work at
  8.1 % lower KL [E5.11, E14.4], also on four seeds [E6.6]. It failed a free-generation line written before the run, so it
  did not replace the published allocation; a forced reading under BF16 then showed that the line misread a shared
  departure (Section 6) [E5.26, E5.30, E5.31].
- A seed-level statistics method for agent benchmarks that send one seed for each run, the finding that made it
  necessary, and a proposed fix for the client (Section 4.1).
- Readings across compressions of one base model: what carries from one map to the next of the same base, and what
  did not carry to a second lineage (Section 4.9).
- On a second architecture, a task result with the setup held equal, and a split of a KL gap into the part from the
  codec and the part from the bit map (Section 4.7).

**Scope.** We did not invent the quantizer (exllamav3), the trellis codec (QTIP / EXL3), or the 27B bit map, which
is the L0xRE-V2 allocation by YourHighnessLA [L0xRE-V2], shipped unchanged. Its lineage, read from the headers of the
public files [E10.2]: the public Escha W2 base map has the MLP up- and down-projections at 3 bits and every other
coded projection at 2 bits (272 projections at 2 bits, 128 at 3); L0xRE-V2 is that base map with 81 projection moves
(18 cuts from 3 to 2 bits, 63 raises from 2 to 3); the shipped map is L0xRE-V2 (227 at 2 bits, 173 at 3). Our
own step was to keep this allocation unchanged: on the AppWorld selection seeds 100 + 101 the file with this
allocation and our fits was the best of four candidates (Section 4.6) [E3.8]. The seeds of the comparisons with BF16
(102-109) were never used to choose the shipped map; later candidates were held against it on seeds 106 + 107
[E6.14].
On the 27B model the method found and
repaired damage in context, but the shipped build keeps the published allocation. On Inkling 2 Mini our rule chose
the shipped map and the runtime settings; a uniform map at the same bytes is level with it on KL and on agent work
and has less long-range copy margin (Section 4.7).

**Availability.** Kintsugi-27B: [GitHub](https://github.com/professorpalmer/Kintsugi-27B) and
[Hugging Face](https://huggingface.co/CaryPalmer/Kintsugi-27B). Kintsugi for Inkling 2 Mini:
[release v1.0](https://github.com/professorpalmer/Kintsugi-Inkling-2-Mini/releases/tag/v1.0) and
[Hugging Face](https://huggingface.co/CaryPalmer/Kintsugi-Inkling-2-Mini). Evidence, data and the scripts that
recompute every statistic and figure: the [evidence repository](https://github.com/professorpalmer/kintsugi-method)
(DOI [10.5281/zenodo.24455575](https://doi.org/10.5281/zenodo.24455575)).

## 2. Setting

**Models.** (a) Qwen3.8-27B: 64 layers, 16 full-attention and 48 Gated DeltaNet (linear-attention) layers [GDN]; 400
coded projections, each at 2 or 3 bits per weight (K2 / K3) [E4.1]. (b) Inkling 2 Mini: 24 layers, 128 routed experts
(top-8) per layer, layers 6-17 run three times with shared weights (48 layer applications, each with its own K/V
cache), 4 global-attention and 20 sliding-window layers; the official release is NVFP4 / MXFP8, with no BF16 release
[E4.2]. Its reference is the official weights themselves (NVFP4 / MXFP8), run as Unsloth's UD-Q8_K_XL file,
whose every tensor equals our exact dequantization of the official release (max abs diff 0) [E4.10]. In this
paper *full precision* means the weights as their authors released them: BF16 for Qwen3.8-27B, and for Inkling 2 Mini
the official NVFP4 / MXFP8 release, which has no higher-precision form. The text calls them "the official weights".

**Codec and fits.** Every coded projection is an EXL3 trellis code [QTIP; EXL3] in the Escha W2 layout (EXL3 code
with Hadamard input / output scales) [Escha W2], fitted with exllamav3's quantizer.
For Qwen we used the public Hessians and golden set of a community quantization challenge (CC BY 4.0). For each
projection we keep a fit at K2 and at K3 (the *fit library*); a bit map selects one per projection, so no map needs
new fits.

**Engine.** A llama.cpp fork, with the Escha op for ggml [llama.cpp-escha], batch-invariant kernels and one slot. One file and one prompt give the same
logits on every run: two server starts gave identical margins to 0.0 nats, and a rented box matched our workstation
to 0.0000 nats [E1.15]. This makes single-run probes meaningful. For Inkling the engine adds our ports of the
upstream Inkling 2 model code (Piotr Wilkin, llama.cpp #32217), its chat parser (Aldehir Rojas, #32381) and Unsloth's
loop layout [E1.23].

**Measurements.**

- *KL.* Mean over scored rows of $\mathrm{KL}(p_{\mathrm{ref}} \,\|\, p_{\mathrm{quant}})$, with the challenge's
  top-512 + tail arithmetic. Reference: BF16 (Qwen) or the official weights dequantized exactly (Inkling). Qwen uses
  295 build documents (p1) and 294 untouched documents (p2); Inkling 298 documents. Intervals are 95 % paired
  bootstrap intervals over documents [Koehn].
- *Recall gate.* 24 needle questions (a planted 4-digit code) and 20 exact copies of a code function, at 117,000 and
  245,000 tokens, thinking off, greedy. Pass = 24/24 and 20/20.
- *Margin.* For answer token $t$ with right token $y_t$,
  $m_t = \log p(y_t \mid \cdot) - \max_{y \ne y_t} \log p(y \mid \cdot)$, teacher-forced on the gate's own prompt; the
  item margin is $\min_t m_t$. A negative item margin means greedy decoding fails that item.
- *Free-generation check.* The 24 needle questions at 245,000 tokens with the launcher's default thinking, temperature
  0 and at most 4,096 new tokens. For each item we record the answer, how the reply ended and the length of the
  thinking, and we compare the lengths with those of the reference file on the same items. We do not use a fixed
  length limit as a pass line (Section 6) [E5.26].
- *Agent.* AppWorld [AppWorld], temperature 1.0. Two splits: test_normal (168 tasks) and the harder test_challenge
  (417 tasks). One *task-run* is one task on one seed. The client sends only the temperature and the seed, so the
  server's sampler defaults apply in every arm: top-k 20, top-p 0.95, min-p 0.05 [E5.6]. Seeds: 100 + 101 chose the
  Qwen maps ("selection seeds"); 102-105 (test_normal) and 106-109 (test_challenge) were never used to choose
  the shipped map ("fresh"); later candidates were held against it on 106 + 107 [E6.14]. Seeds 119-124 (test_challenge) belong to the effort tests of Section 4.3; none chose a map. Inkling:
  102-105 and 108-111 (test_normal), 112 + 113 (test_challenge); no Inkling choice used AppWorld.
- *Return-turn replay.* BFCL v3 multi-turn [BFCL], category miss_func (200 entries), temperature 0.001. The unit is
  the first model call of the turn in which a held-back function comes back, sent again to each file on a recorded
  history. Two miss rules; exact sign tests on paired units (Section 4.10).
- *First-call replay.* The first call of an AppWorld task, built by the benchmark's own agent code: one call for each
  task and seed, with an output cap of 1,024 tokens. The score is whether the reply has a code block (Section 4.10).
- *Agent statistics.* For each comparison we give the difference in task-runs, the difference on each seed, a
  design-effect p and a cluster-robust 95 % interval (Section 4.1). "Seed-level p" means the design-effect p. Where we
  quote a task-level p (the exact sign test on discordant task-runs), we say so; it is too small by an unknown
  factor.
- *Engine and harness gates.* The KL gate: KL of the release build against a fixed reference. The harness gate: six
  coding tasks in each of four agent harnesses (Claude Code, Codex, Pi, OpenCode) through the release launcher, with
  hard lines (0 HTTP 500, 0 unfinished streams, 0 malformed calls, 0 loops). The bad-token check: broken UTF-8, stray
  special tokens, repeat runs and mixed-script words over about 80k tokens of long generated HTML.
- *Names.* Maps and probes have short descriptive names in the text (for example "KL-only winner"); Appendix A maps
  them to the names in the records and in `evidence/EVIDENCE.md`.
- *Code.* HumanEval [HumanEval] is saturated for every file we built (158-162 / 164) and serves only as a health gate
  [E4.9].

## 3. Method

The loop has seven steps (full inputs, outputs, costs and gate rules in `evidence/ALGORITHM.md`).

1. **Fit a library** of per-projection codes at each width (once; about 2 GPU-hours for the 27B model on one RTX 4070).
2. **Diagnose.** For each candidate file measure KL (build and untouched documents, by class, and a few named long
   documents) *and* task probes (recall margins at depth, the recall gate, free generation, the agent benchmark).
3. **Locate.** Flip one group (role x layer band) one width step from the start map; record each probe's change per
   MiB and the list of recall items that go below zero.
4. **Repair.** Move bits from groups that no probe flags to groups that raise the hard items, at equal bytes; treat
   runtime settings the same way (one cache class, one head type at a time). Measure every candidate; do not predict.
5. **Gate.** Write each pass line, with a time, before the run it judges. A missed line is a miss; a line found to be
   wrong is changed only for later runs, with the reason recorded.
6. **Confirm.** Re-run the winner and a never-selected reference on fresh seeds and held-out documents. Public claims
   follow the fresh result.
7. **Publish the seams.** Keep failed lines, rejected repairs and corrections in the public record.

![The loop. Every candidate (bit map or runtime setting) goes through steps 1-4; a missed line sends it back. Only
step 5, on data no choice used, decides what is claimed.](figs/fig1-workflow.png){width=100%}

Four rules came from failures and are now part of the method. *Probe validation:* a probe may rank groups only if it
ranks a known loser below the reference; our teacher-forced agent-trace probe did not (+0.0021 nats per token,
interval [-0.0030, +0.0072]) and was dropped [E1.14]. *Hard items:* a recall probe needs items that are hard for the
reference build; a probe whose items all had margins above 2.4 nats passed a map that lost a needle [E1.7]. *Model or
engine:* when a task gate fails on behaviour that could come from the model, write the rule that separates the two
before the check (the same task repeated on our build and on a reference build, and the model's own token
probabilities at the failing step), and keep the failed gate in the record whatever the check says [E1.25]. *No map
tuned to one item:* when a single gate item fails, do not tune a map until that item passes; a map that passes it can
move the failure to other items (Section 6) [E5.26].

Version 1.3 adds a procedure for single decisions next to this loop: detect a turn type where two files differ,
freeze one history and replay the deciding call, and locate the difference by tensor copies (Section 4.10).

## 4. Experiments

### 4.1 The task-runs of one seed are not independent

An exact sign test on the discordant task-runs assumes that each task-run is an independent draw. On AppWorld it is
not.

**The finding.** The AppWorld client sends the run's seed on every model call. The server makes a new sampler for each
request and seeds it with that value. So every call of every task of every arm on one seed starts from the same
random stream [E5.1]. We found it while we compared the transcripts of passing and failing runs of the same task.
The data show it: the first reply starts with the same 8 words on 51.2 % of the tasks for two *different* maps on
the same seed, on 23.8 % for two maps on different seeds, and on 27.9 % for *one* map on two seeds. The seed decides
the opening more than the weights do. One map (KL-tools) opens its first reply with the word "We" on 2.4 % of the
tasks of seed 106 and on 54.2 % of the tasks of seed 107 [E5.1].

**The size.** We wrote the measures and their lines before we computed them. For one arm on two seeds of the same
tasks, the difference of the two seed totals is larger than independent draws permit: the mean squared z-value over
13 arm-seed pairs of the 27B model is 2.24 (1 is the value for independent draws; chi-square p = 0.0064). For a
paired difference between two arms the same statistic, the *design effect*, is 2.75 (mean over 55 arm pairs on
seeds 106 and 107; median 1.32, range 0-18.6). For the Inkling arms it is 1.29, and their single-arm statistic does
not show clustering (1.02, p = 0.43) [E5.1].

**The statistics of this paper.** For a comparison with per-seed differences $D_s$: (i) the differences and
their signs; (ii) the design-effect test $z = \sum_s D_s / \sqrt{\phi V}$, where $V$ is the variance of
$\sum_s D_s$ from a bootstrap that resamples tasks inside each seed and $\phi$ is the design effect (2.75 for the 27B
model, 1.29 for Inkling); (iii) the cluster-robust 95 % interval $\sum_s D_s \pm 1.96 \sqrt{\phi V}$. A claim of a
difference "keeps p < 0.05 at the seed level" only if every seed has the sign of the claim and the design-effect p is
below 0.05 [E5.1]. For the standard split of versions 1.0.x we applied the same method. On that split the measured
design effect of the 27B arms is small (0.19 over 33 arm pairs), and we used the larger value 2.75, which is
conservative there [E5.28].

Versions 1.0.x used the sign test over task-runs. Under this method the large effects keep their verdicts and
several smaller ones do not; Appendix B lists both groups [E5.1, E5.28].

**Limits of the method.** The design effect is a mean over arm pairs with a wide range, so the seed-level p is
approximate. Most comparisons have two seeds; a strict test with the seed as the only unit (a t-test of $D_s$) has
almost no power there, and we give it only where it helps. Two comparisons have four seeds: shipped against BF16
(t-test p = 0.0014) and the Inkling comparison of Section 4.7 (p = 0.059) [E5.1].

**A fix for later runs.** The client can send a seed derived from the run's seed, the task and the call number. The
draws are then independent across tasks and calls, they stay reproducible, and two arms keep the same draw on the
same task and call. We give the change as a patch proposal in the evidence repository (`evidence/SEED-FIX.md`); no run of this
paper used it [E5.1].

### 4.2 At temperature 1.0, a 2.47-bit build scores above BF16 on the harder split

On the standard AppWorld split the shipped 27B file and BF16 are level on fresh seeds (Section 4.6). At the
temperature of every AppWorld run in this paper (1.0), the harder split separates them, in the direction that we did
not expect. At temperature 0 it does not separate them significantly (below).

*Table 1. AppWorld test_challenge, 417 tasks per seed: the shipped 2.47-bit file against BF16. "12 GB setup" = the
release launcher on an RTX 4070 (4-bit tiered K/V cache, two-stage head, drafting). "BF16's setup" = an 80 GB GPU,
16-bit K/V cache, full head, no drafting [E5.2, E5.4, E5.5, E5.18].*

| Seed | Shipped file, 12 GB setup | BF16 | Difference | Only shipped passes / only BF16 passes | Shipped file in BF16's setup |
|---|---:|---:|---:|---:|---:|
| 106 | 335 | 303 | +32 | 68 / 36 | 322 |
| 107 | 335 | 311 | +24 | 58 / 34 | 348 |
| 108 | 331 | 296 | +35 | 70 / 35 | not run |
| 109 | 329 | 303 | +26 | 69 / 43 | not run |
| All four | 1,330 | 1,213 | +117 of 1,668 | 265 / 148 | 670 (BF16: 614) on 106 + 107 |
| Temperature 0, one run (seed 106; greedy) | 330 | 319 | +11 (p = 0.24) | 41 / 30 | not run |

**The result.** Seeds 106 + 107 were the first run, with a non-inferiority line written before it (the shipped file is
"not worse" only if the interval of the difference stays above -25 of 834). The result was 670 against 614. Because
this was a surprise, we wrote a new line and ran both arms again on two fresh seeds. The line was: "the 12 GB build
scores higher than BF16 on the harder split" only if it is higher with p < 0.05. Seeds 108 + 109 gave 660 against 599
[E5.4]. Over the four seeds the lead is +117 of 1,668 task-runs, with the same sign and a similar size on each seed.
The seed-level p is 5.1e-4, the cluster-robust 95 % interval is [+51, +183], and the t-test over the four seed
differences gives p = 0.0014 [E5.4].

**At temperature 1.0 it is in the weights.** The two arms of Table 1 differ in the weights and in the whole setup. So we ran the shipped
file in the exact setup of the BF16 arm, with the line written first: "the lead comes from the weights" only if this
arm is above BF16 with p < 0.05 and is not below the 12 GB run. It scored 670 against BF16's 614 on seeds 106 + 107
(+19 and +37; seed-level p = 0.014; interval [+11, +101]) and 670 against 670 for the 12 GB run (-13 and +13;
interval [-40, +40]) [E5.5]. The line is met. The -13 and +13 for one file in two setups also show how much one
seed can move.

**What we ruled out.**

- *A setup artifact.* In 123 of the 126 task-runs of seeds 106 + 107 that only the shipped file passed, BF16 finished
  the task and gave a wrong result. It did not stop at a limit: no reply was cut, no reasoning budget was hit, no
  request failed, and the step limit ended 3 of BF16's failures and 5 of the shipped file's. The first prompt had the
  same token count in 834 of 834 task-runs [E5.3]. Over four seeds, the 50-call limit ended 3.8 % of BF16's failed
  runs and 6.1 % of the shipped file's (Fisher p = 0.33) [E5.9].
- *The two-stage head.* The 12 GB launcher computes exact logits only for 512 candidate tokens. Both setups sample
  with top-k 20, top-p 0.95 and min-p 0.05, so neither arm can draw a token outside its top 20 [E5.6]. With the
  two-stage head off, the shipped file scored 687 against 670 with it on. One shard of the head-off arm ran twice
  into one folder (19 mixed task-runs of seed 107); without them the difference is +14 (+12 and +2; seed-level
  p = 0.44): the head does not lift the score. The head-off arm leads BF16 by 73 (+44 and +29; seed-level p = 6.2e-4)
  [E5.6, E6.3].
- *Drafting.* The 12 GB setup drafts tokens; the BF16 setup does not. In the engine, every emitted token is the
  target model's own sample, and a drafted token is kept only if it equals that sample. So drafting changes the
  speed, not the output distribution. This is from a reading of the code, not from a run [E5.7]. The run in BF16's
  setup has no drafting and gives the same lead [E5.5].
- *A sharper output.* A quantized model could score higher at temperature 1.0 if its distribution were more peaked.
  It is not. On 376,086 rows of the golden set, each of four maps is slightly *flatter* than BF16 after the sampler
  truncation: entropy 0.7514-0.7570 nats against 0.7389, each interval above 0. Two maps with the same sharpness
  (KL-tools and the KL-only winner; difference -0.0002 [-0.0007, +0.0003]) score 680 and 610. The line "sharpness
  explains the agent ordering" was not met [E5.8]. The text of this test is the golden set, not AppWorld traffic.
- *Longer thinking, or longer tasks.* BF16 writes 2-8 % more reasoning for each call. It needs about one call fewer
  for each task [E5.9]. The lead is spread over task lengths, step counts, difficulty levels and apps [E5.10]. It is
  not spread over the steps of a task: Section 4.3 puts it at the last step.

![AppWorld test_challenge at temperature 1.0, 417 tasks per seed (the temperature-0 control is in Table 1). (a) Score per seed for the shipped 2.47-bit file in the 12 GB setup
(seeds 106-109), for BF16 (106-109), and for the shipped file in BF16's exact setup (106 + 107). (b) Difference to
BF16 with cluster-robust 95 % intervals: the shipped file over four seeds (of 1,668 task-runs); the shipped file in
BF16's setup and the shipped file with the two-stage head off (each of 834, seeds 106 + 107)
[E5.2, E5.4-E5.6].](figs/fig2-bf16-per-seed.png){width=100%}

**At temperature 0 the lead is not significant.** Greedy decoding has no random stream, so each task is one
independent draw. We wrote the line before the run: "the lead over BF16 holds at temperature 0" only if the shipped
file is higher with an exact sign test p < 0.05 over the 417 paired task-runs. It is not shown: 330 against 319, 41
against 30 discordant, p = 0.24, difference +11 with a 95 % paired bootstrap interval of [-5, +28] [E5.18]. The two
files move differently. Under greedy decoding BF16 scores 319, which is about 16 more than its mean of 303.2 over
the four temperature-1.0 seeds; the shipped file scores 330, about the same as its mean of 332.5. Each arm's greedy
outcome agrees with the majority of its four temperature-1.0 runs on 87-88 % of the tasks where the majority is not
tied. The temperature-0 control is one run of 417 tasks for each arm; it can show a large lead, not a small one.

**Is the lead smaller at temperature 0? Not shown.** The lead at 1.0 (mean of four seeds, +29.25 of 417) minus the
lead at 0 (+11) is +18. A bootstrap over the 139 AppWorld scenarios gives [+0.8, +36.5]. That interval treats the
task-runs of a seed as independent. With the design effect of Section 4.1 on the temperature-1.0 part it is
[-6, +43] (p = 0.14), and against each single temperature-1.0 seed every interval holds 0 [E6.1]. So we state: at
temperature 0 the lead is +11 [-5, +28], and one greedy run cannot show whether it is smaller. At temperature 1.0,
the run in BF16's setup shows that the difference is in the weights.

*Table 1b. Each arm's temperature-1.0 runs (seeds 106-109) split by the arm's own greedy result on the same task. A
description, not a test [E6.2].*

| Arm | Greedy passes | T 1.0 runs that fail | Greedy fails | T 1.0 runs that pass |
|------------|------:|--------------------:|------:|--------------------:|
| BF16 | 319 | 209 of 1,276 (16.4 %) | 98 | 146 of 392 (37.2 %) |
| Shipped file | 330 | 154 of 1,320 (11.7 %) | 87 | 164 of 348 (47.1 %) |

At temperature 1.0, BF16 loses more of the tasks that its greedy run passes, and gains fewer of those that its greedy
run fails. Section 4.3 shows which step these runs lose.

**What we do not claim.** We do not claim that quantization improves this model in general, or that the 2.47-bit
file is better than BF16 without naming the temperature. Section 4.3 gives the mechanism and its limits. The result
is from one benchmark and one sampler chain. On the standard split the two files are level. BF16 ran in our engine; in the stock engine it scored 272 against 281 in ours on the
standard split (not significant), which is some evidence that our engine does not handicap BF16, but that check was
not repeated on the harder split [E3.11].

### 4.3 The mechanism: one decision at the end of the task

**How we read it.** After the temperature-0 control we read every failed run of the second batch: the transcripts,
the API-call logs and the evaluator's list of failed tests (CPU only, spent seeds; a reading with no line) [E6.4]. The
method (the first point where two runs part, and the kind of step there) was written before the script ran. The
failure classes and the counts below were added after the first run showed the class. They are post hoc, and the
record marks them as amendments.

**The decision.** On test_challenge, 369 of the 417 tasks need an action and no answer (for example, "Start my music
player"). The agent prompt states the rule in every call: if no answer is required, omit the answer argument of
`complete_task`. A run that does the task and then passes a text as the answer (an order confirmation, a number, a
name) fails the evaluator's answer test, also when every action is right. We call such a run an *unasked answer*.

*Table 1c. AppWorld test_challenge, seeds 106 + 107, 834 task-runs per arm, temperature 1.0. "Unasked answer only" =
the answer test is the only failed test of the run. "Pass + unasked only" is not an AppWorld score: it is the score if
the answer were not tested on action tasks. Post hoc classes [E6.4].*

| Arm | Pass | Wrong or missing action | Unasked answer (all) | Unasked answer only | Pass + unasked only |
|------------------------------|------:|----------:|----------:|----------:|----------:|
| KL-tools | 680 | 90 | 39 | 30 | 710 |
| Band-only map | 671 | 85 | 62 | 48 | 719 |
| Shipped (L0xRE-V2 allocation) | 670 | 94 | 58 | 46 | 716 |
| HAWQ-style baseline | 637 | 81 | 99 | 86 | 723 |
| Uniform baseline | 630 | 86 | 105 | 87 | 717 |
| BF16 | 614 | 86 | 121 | 104 | 718 |
| KL-only winner | 610 | 102 | 101 | 87 | 697 |
| KL-table B | 586 | 90 | 144 | 125 | 711 |

**What the table shows.**

- Wrong or missing actions are level over the eight arms (81 to 102). The step limit, a full context window, loops
  and length cuts do not order the arms.
- The order of the arms is the order of one class. With it, the arms score from 586 to 680; without it, from 697 to
  723.
- Shipped against BF16: in the discordant pairs, the pairs in which the losing run's only failed test is the unasked
  answer give -56 of BF16's -56. Over four seeds BF16 passes an unasked answer in 258 of 1,668 task-runs (57 % of its
  failed runs), the shipped file in 112 (33 %); "pass + unasked only" is 1,434 against 1,420 [E6.4].
- KL-tools on four seeds: 1,353 against BF16's 1,213 (+140, every seed positive, seed-level p = 3.0e-5) and level
  with the shipped file (+23, p = 0.45). On "pass + unasked only", KL-tools and BF16 are level (-2) [E6.6].

**The habit is the base model's; the quantized files change its rate.** Every arm has the habit, BF16 included. Its
share of the task-runs goes from 4.7 % (KL-tools) and 7.0 % (shipped) to 14.5 % (BF16) and 17.3 % (KL-table B). So on
this benchmark the lead over BF16, and the order of the maps, is a difference in the rate of one habit. Fidelity to
BF16 does not give that order. The reasoning of the last call shows the habit: when it says that no answer is needed,
the run passes one in 1-8 % of the cases; when it does not say so, in 15-27 % (keyword counts) [E6.4].

**Temperature 0.** Greedy decoding lowers BF16's rate and leaves the shipped file's: for BF16, 51 unasked answers at
temperature 0 against a mean of 64.5 per temperature-1.0 seed; for the shipped file, 32 against 28.0. On an action task
where the greedy run passes no answer, a temperature-1.0 run passes one in 13 % of the cases for BF16 and in 5 % for
the shipped file [E6.4]. This is most of the temperature-0 result of Section 4.2. Three maps also ran at temperature
0, one run each. KL-tools scored 352 (shipped 330: +22, p = 0.0092; no line), the KL-only winner 322 and KL-table B
312. The deficit of KL-table B is in the same class (57 unasked answers; "pass + unasked only" 360 against the shipped
file's 353), and wrong or missing actions are level (41 to 44) in all five arms [E6.7].

**Longer thinking lowers the habit; one sentence does not.** The release launcher runs the model at reasoning effort
medium, and the model's template adds no instruction at medium. At xhigh the template adds one line at the start of
the system turn, and the model thinks 2.1 to 2.9 times longer per call (a pilot of 8 tasks) [E6.8]. By a rule written
first, we took the 70 tasks where earlier medium runs of the shipped file had given an unasked answer, and we ran both
efforts on one fresh seed on one box. A set chosen this way regresses to the mean, so only the fresh medium run counts.
The line was: "xhigh lowers the habit" only if it gives fewer unasked answers with an exact McNemar p < 0.05. It is
met: 3 against 13 (discordant 2 / 12, p = 0.013) [E6.9]. "Pass or unasked only" is 56 against 56: the passes that
xhigh gains are the unasked answers that it does not give. xhigh costs 1.7 times the minutes per task, and it ended 4
runs at a full window (medium 1) and 3 by giving up (medium 0). Then we put one targeted sentence in the slot of the
xhigh line, at medium: "When the task asks only for an action, finish it without giving an answer. Give an answer only
when the task asks a question." The result was 10 against 13 (p = 0.65): not shown, with the same thinking length as
medium [E6.10]. On the 48 tasks that need an answer, the sentence stopped no answer, but it lost 4 passes against a
fresh medium control (p = 0.125); its guard line fails as written by one task. So the xhigh effect goes with the
longer thinking, not with an instruction in that place. A forced read of the end-of-task decision under both efforts
was planned; its AppWorld data were lost to a fault in the job (its cleanup deleted the files before they were
reduced), so it has no result [E6.11]. The product release v1.2 of Kintsugi-27B keeps the same weights and offers
xhigh as an opt-in [E6.15].

**A part of the format that we keep off.** Every coded projection of the format has a bias vector; in the older
files these bytes came from the format author's release. Our clean rebuild writes it as zero on purpose (the bytes in the older files were
third-party data that our fits did not make), and the engine does not add it. On the refit file that keeps the
original bytes, a forced read with the bias on moved the end-of-task decision toward the unasked answer, by about 12
times the refit floor (100 items of our own, not AppWorld) [E6.12]. So the zero bias costs nothing on this habit.

**Limits.** The classes were added after the first reading (post hoc). "Pass + unasked only" is not a score: an
unasked answer is an error by the rules of the benchmark, and the prompt states the rule. The maps have two seeds. The
417 task-runs of a seed are one cluster (Section 4.1), so the counts have no p value. Keyword counts are matches of
fixed phrases, not a reading of each text. There is one harness, one prompt (its one worked example is a question and
ends with `answer=`) and one sampler chain. The effort test is one seed on a selected set of 70 tasks, in a later
release launcher (v1.1.6, tool layer on): it is a lead for a full arm, not an AppWorld score.

**The first case of a pattern.** The unasked answer is a habit at one decision point: one kind of turn, one choice, a
rate that the files change. We found it by a reading of failed runs. Section 4.10 makes the reading a procedure
(detect, freeze and replay, locate) and gives two more cases: a second decision of this model, and a decision of a
second model family.

### 4.4 Average KL does not rank bit maps

**Same size, same codec, 586 to 680.** Table 2 gives every 27B map that ran the harder split. Six of them have the
same size (within 0.1 %) and use the same codec and the same fit library: the shipped map, three maps that our KL
tables chose, and two baselines. They score from 586 to 680 of 834. Figure 3(b) plots the score against the KL
change.

*Table 2. AppWorld test_challenge, seeds 106 + 107, 834 task-runs per map, 12 GB setup. KL change on the build half
p1 against the shipped file. Differences are against the shipped file; "p" is the seed-level (design-effect) p;
intervals are cluster-robust 95 %. Maps marked \* do not have the size of the others [E5.2, E5.12-E5.14, E5.16,
E1.8, E14.4, E1.28, E1.29, E6.3]. The uniform row is without the 32 task-runs of one doubled shard of seed 106 (two
copies of one job ran into one folder); its totals are as scored.*

| Map | KL change | Seed 106 | Seed 107 | Total | Difference (per seed) | p | 95 % interval |
|---|---:|---:|---:|---:|---|---:|---|
| KL-tools | -8.1 % | 333 | 347 | 680 | +10 (-2, +12) | 0.64 | [-32, +52] |
| Band-only map \* | +4.1 % | 341 | 330 | 671 | +1 (+6, -5) | 0.96 | [-39, +41] |
| Shipped (L0xRE-V2 allocation) | 0 | 335 | 335 | 670 | - | - | - |
| HAWQ-style baseline | +12.7 % | 334 | 303 | 637 | -33 (-1, -32) | 0.15 | [-78, +12] |
| Uniform baseline | -3.8 % | 325 | 305 | 630 | -37 (-7, -30) | 0.094 | [-80, +6] |
| KL-table B, down band restored \* | not measured | 310 | 317 | 627 | -43 (-25, -18) | 0.045 | [-85, -1] |
| KL-only winner | -7.0 % | 304 | 306 | 610 | -60 (-31, -29) | 0.0078 | [-104, -16] |
| KL-table B | -8.8 % | 292 | 294 | 586 | -84 (-43, -41) | 2.5e-4 | [-129, -39] |

The two lowest scores belong to two of the three maps with the lowest KL. The third map with low KL (KL-tools) has
the highest score. The map with the *highest* KL of the six (the HAWQ-style baseline, +12.7 %) is not significantly
below the shipped file. So on this split KL neither finds the damaged maps nor clears the sound ones.
For reference, BF16 scores 614 on these seeds (Section 4.2). Against BF16 at the seed level, the uniform, HAWQ-style
and KL-only maps are level (+16, +23, -4), KL-table B has the one lower count and is not significantly below it (-28,
p = 0.24), and KL-tools is above it (+66, p = 0.0052) [E10.1]. Section 4.3 shows that the order of this table is the
order of one end-of-task habit; wrong or missing actions are level over all eight arms [E6.4].

**A repair in context, found by class-level KL.** No task probe found this repair. On 2026-11-20, a KL table by
document class showed that one change of the KL-only winner cost
the tool-call documents far more than the average: the MLP down-projections of layers 16-31 at 2 bits raised KL by
16.6 % on tool-call rows against 7.6 % on all rows, and layers 20-27 carried 14.6 points of the 16.6 [E5.11]. We
fixed a repaired map before we had any of its results: the KL-only winner with the down-projections of layers 20-27
back at 3 bits. This is the KL-tools map. The two maps differ in 21 projections: the 8 of the band, and 13 that
pay for it (12 attention projections of layers 16-30 and one output projection of a linear-attention layer)
[E5.11, E5.19]. On the harder split it
scores 70 task-runs above the KL-only winner (+29 and +41; seed-level p = 0.0017; interval [+26, +114]) [E5.2]. It is
level with the shipped file on agent work on every split we ran: 680 against 670 on the harder split, 301 against
302 and 299 against 292 on the standard split [E5.2, E5.11, E5.28]. It has 8.1 % lower KL [E14.4], and it keeps its
held-out recall margin (below) [E1.34]. The long-chat flag that versions 1.0.x held against it is two documents,
not the class: on the 22 chat documents of the untouched half its median KL is lower than the shipped file's, and
one document carries the whole rise of the mean [E5.11]. On four seeds it is 1,353 against the shipped file's 1,330
of 1,668 (+23, seed-level p = 0.45): level [E6.6]. It did not replace the shipped map because it failed a
free-generation line written before the run, on one deep recall item; a later forced reading under BF16 shows that
the line misread a departure that both files share, not damage in the new map (Section 6) [E5.26, E5.31].

**The trade of KL-tools, as of this version.** The chronology above is why KL-tools did not ship then. The reason now
is a measured trade. At temperature 0 it scores above the shipped file (352 against 330 of 417; discordant 44 / 22,
exact p = 0.0092, [+6, +38]; one run, no line) [E6.7]. At temperature 1.0 it is level with the shipped file over four
seeds (+23 of 1,668, seed-level p = 0.45) [E6.6]. At the BFCL return turn it misses the returned tool at about BF16's
rate, against the shipped file's lower rate (59 against 28 entries of the category, Section 4.10) [E7.1]. A file that
wins on one habit and loses on another is not a better file, so the shipped map stays.

**Which part of the repair carries the gain.** The 21 projections have two parts: 8 raises (the band) and 13 cuts that
pay for them. We built two maps from the model files, each with one part only, and wrote the lines before any run
[E6.5]. The 8 raises alone lift the KL-only winner by 53 task-runs (+19 and +34; seed-level p = 0.021; interval
[+8, +98]) and are not separated from the full repair (-17, p = 0.41). The 13 cuts alone give +38 (+20 and +18;
p = 0.097), which is not separated from 0. By the line written first, the raises carry the repair. The two shares of
the +70 (0.76 and 0.54) add to 1.30, so "both parts help" is not excluded at this power (two seeds). With the band test
below, this measures an interaction: the band lifts the KL-only winner, and the same band costs nothing when it alone
goes to 2 bits in the shipped map (671 against 670). Its need depends on its neighbours, which is what "repaired in
context" means here.

**The band alone is not the cause.** The repair suggests a rule: "the down-projections of layers 20-27 at 2 bits cost
hard agent work". We wrote that as a prediction and tested it in three ways. All three failed or were weak.

1. *The band alone.* The shipped map with only those 8 projections at 2 bits (85 MiB smaller, nothing paid back)
   scored 671 against 670 (+6 and -5; interval [-39, +41]). The prediction was "below the shipped file with
   p < 0.05". It was not met [E5.12]. The same cut raised KL on the tool-call documents by 12.7 % and on all rows by
   4.1 %. So a rise in tool-call KL is a lead to follow, not a verdict.
2. *Two baselines that have the band at 2 bits.* The uniform map and the HAWQ-style map scored 630 and 637. Both are
   below the shipped file at the task level (p = 0.0045 and 0.022). Neither is significant at the seed level
   (p = 0.094 without the doubled shard, and 0.15), and in both the loss is in seed 107 only: -7 and -30 for the
   uniform map, -1 and -32 for the HAWQ-style map [E5.13, E6.3]. From seed 106 to seed 107 the score of each map falls
   as its count of the unasked-answer class of Section 4.3 rises (uniform -20 and +27, HAWQ-style -31 and +22) [E6.4]. We do not claim that these maps lose agent work.
3. *The band restored in KL-table B.* KL-table B with the down-projections of layers 16-31 back at 3 bits scored 627:
   41 above KL-table B (+18 and +23; seed-level p = 0.089, not significant) and 43 below the shipped file (-25 and
   -18; p = 0.045, weak). The prediction was "not below the shipped file". It was not met [E5.14].

A correction belongs here. Our record first said that the down band was the only cut of KL-table B against the
shipped map. That was wrong; it came from a comparison with the wrong base map. The model files show a second cut:
32 MLP up-projections (layers 4, 5, 10, 11, 15 and 21-47) [E5.14, E5.19]. So the map of item 3 still has that cut,
and the cause of its remaining gap is not located. No single group explains the losses. The repair of the band
holds in the map where we made it, and we do not state it as a rule.

**A candidate held by its rule.** After KL-tools failed its free-generation line, a bisect on two free-generation list
items that KL-tools failed and the shipped file passed gave a new candidate: KL-tools with 26 projections (the
linear-attention output projections of 14 late layers and the 12 attention output projections) back at the shipped
widths. We call it KL-tools-2. It is 90.6 MiB smaller than the shipped file and has 2.4 % lower KL [-3.4, -1.3]; it
passed the recall gates at 117k and 245k (24/24 + 20/20), HumanEval (158, at its line), speed and memory [E6.14]. On
AppWorld test_challenge it scored 666 against 670 (+1 and -5; interval [-45, +37]) and gave fewer unasked answers
than the shipped file (41 against 58; BF16 121). On a second agent benchmark, BFCL v3 multi-turn (800 entries), it
scored 492 against 505 (scenario p = 0.31, interval [-35, +10]). Both results pass their break-even screens. The
author had fixed one rule before any AppWorld run of it: ship the candidate only if AppWorld is level or positive,
and hold it if AppWorld is negative too, even inside its screen, because two soft results that point the same way
are a pattern. Both benchmarks point the same way, so the candidate is held and the
product keeps the published allocation [E6.14]. This is a result of the method, not a failure of it: a map with lower KL that passed every other
gate stays out of the release.

**Two more hypotheses that failed.** *Context length:* the losses of the KL-only winner and of KL-table B do not grow
with the length of the task. The direction is the opposite: the share of discordant pairs that the shipped file wins
falls from the shortest third of the tasks to the longest (0.84, 0.74, 0.61 for KL-table B) [E5.10]. *Token class:*
on tool-call documents the KL rise of the band-only map is not on function names, parameter names or argument values
(each within [-0.0005, +0.0017] nats, intervals that touch 0). It is spread over the words, the control tokens and the
punctuation around the calls. The line "the damage concentrates on one class" was not met [E5.16].

![Average error against task outcome on the 27B model. (a) Recall-gate items lost at 117k for every map with lower
KL than the shipped allocation, and for the two baselines; open circles mark the one fragile code-copy item, counted
as weak evidence. KL changes marked * are on the build subset T, the others on the full build half p1 [E1.3,
E1.6-E1.9, E1.28, E1.29]. (b) AppWorld test_challenge (seeds 106 + 107): difference to the shipped file against the
KL change, with cluster-robust 95 % intervals. Filled markers: both seeds have the sign of the difference and the
seed-level p is below 0.05. The band-only map is 85 MiB smaller than the others; the map with the down band
restored has no KL value and is not plotted [E5.2, E5.12, E5.13, E14.4].](figs/fig3-kl-vs-task.png){width=100%}

**Lower KL and the other gates.** Table 3 lists every map that we built with lower KL than the shipped allocation,
and the uniform baseline, with the results of the recall gates. None shipped.

*Table 3. Bit maps with lower KL than the shipped allocation, at the same size (within 0.1 %), and their gates.
Agent scores on the harder split are in Table 2; on the standard split, S = selection seeds 100 + 101 and fresh =
seeds 104 + 105, each of 336.*

| Map | How chosen | KL vs start | Recall at 117k | Standard split vs start (S; fresh) | Verdict | Ref. |
|---|---|---:|---|---|---|---|
| KL-group | measured KL per group | -9.3 % [-10.5, -8.3]; p2 -8.2 % | 23/24 + 19/20 (a needle lost). Held-out (B1): no loss past the refit floor | not run | fail on the gate, not confirmed on held-out documents | [E1.3, E1.34] |
| KL-table A | KL table | -8.5 % (subset) | 24/24 + 19/20 (fragile item only) | not run | fail as written (weak) | [E1.6] |
| KL-table B | KL table | -10.6 % (subset); -8.8 % (p1, vs shipped) | needle margin -1.94; held-out (B1): long-range margin loss | not run | fail; lowest score on the harder split | [E1.7, E1.34, E5.2] |
| KL-only winner | KL table | -7.0 % [-8.3, -5.6] | 24/24 + 20/20 (also at 245k) | 285 vs 302; 296 vs 292 | loses on the harder split | [E1.8, E1.31, E5.2] |
| KL-tools | KL table, tools-aimed | -7.9 % [-9.1, -6.9] (the gate file V5t); the AppWorld file: -8.1 % [-9.2, -7.0] | 24/24 + 20/20 | 301 vs 302; 299 vs 292 | level on agent work; long thinking on one deep item in free generation (an observation, Section 6); not shipped | [E1.9, E3.16, E5.11, E5.26, E14.4] |
| Uniform (baseline) | uniform rule: 3 bits on the last 30 layers | -3.8 % [-6.0, -1.6]; p2 -1.2 % [-6.6, +4.4] | 24/24 + 19/20 (fragile item only); more margin on the other 43 | not run (rule) | fail as written (weak); chat +13.6 % | [E1.28, E1.33] |

"Fragile item" in Table 3 means one code-copy item (`_check_tzname`) on which the shipped map's own margin is 0.43
nats. Our rule calls an item fragile when the shipped map's own minimum margin is below 1 nat; a flip there can be
noise, so a gate miss on that item alone is weak evidence [E1.6, E1.33].

KL-group was better than the start on every KL line, including the untouched half, every document class, and every depth
band up to 256k tokens in both KL and the model's own NLL of the true next token [E1.4]. It still lost one needle and
one code copy at 117k. The KL-only winner passed every KL, recall and code gate. On the selection seeds of the
standard split it was 17 task-runs below the shipped file; that difference is not significant at the seed level
(p = 0.13), and on two fresh seeds the two were level (+4, interval [-19, +27]) [E1.8, E1.31, E5.28]. The standard
split does not separate these maps. The harder split does (Table 2).

**Held-out recall population (B1).** After an adversarial review of the draft by an LLM assistant, at the author's request (see AI use), the author fixed
three tests and their lines before
any of them ran, with a family alpha of 0.0167 (Bonferroni over the three); no other test was added until one of them
passed. The first asks whether a lower-KL map loses recall on material that no choice used. It has 20 haystack
documents built from standard-library code that no recall gate of the selection used, 240 needles and 240 distinct
functions at 64k, 117k and 245k tokens, and a shallow twin of every 117k and 245k item: the same question on a
haystack of about 3.9k tokens around the item, so that only the distance changes [E1.34]. Per map we compare the capped
item margin with the shipped file: L over the long items, S over their twins, and the depth contrast C = L - S, with
99.72 % bootstrap intervals over documents (Bonferroni over the six lower-KL maps inside the family alpha). The floors
come from a repeat run and from a second fit of the shipped map (0.212 nats for L, 0.295 for C).

One of the six lower-KL maps meets the line. KL-table B has L = -1.07 nats [-1.28,
-0.86] and C = -1.14 [-1.36, -0.94], with no loss at short distance (S = +0.07) (Figure 4) [E1.34]. The loss is on
needles at depth: -1.23 nats at 117k and -3.26 at 245k, against -0.16 at 64k; the copies are flat. It is a loss of
margin, not of answers: no long item went below zero, so greedy decoding still answers every item. The other five
lower-KL maps do not meet the line. This includes KL-group, whose needle loss on the gate's one document (Table 3) is
small on held-out documents (L = -0.13 [-0.24, -0.03], inside the refit floor). Two lower-KL maps have slightly more
long-range margin than the shipped file: the KL-only winner (L = +0.09 [+0.01, +0.18]) and the uniform map
(L = +0.13 [+0.05, +0.21]), both inside the refit floor [E1.34].

Confirmed on one box: the first run paired the two files across two GPU types (RTX 4070 SUPER and RTX 4070), so we
reran both on one machine with one GPU model, with the same line written first (B1c). There the run floor was 0.000
(a repeat on another GPU gave the same margin on 40 of 40 records), and KL-table B again met every condition: L =
-1.11 [-1.34, -0.88], C = -1.18 [-1.40, -0.96], S = +0.07 [+0.03, +0.12]; needles -1.38 at 117k and -3.25 at 245k,
copies flat, no wrong answer [E1.35]. The shipped file gave the same margins on 800 of 800 records on the two machines
of the same type.

![Held-out recall population test (B1). (a) Per map against the shipped file: L (long items, 117k + 245k), S (shallow
twins, about 3.9k tokens) and the depth contrast C = L - S, with 99.72 % bootstrap intervals over the 20 documents
and the two floors of the line; the shaded maps are not counted (higher KL; the refit arm). Only KL-table B has L and
C below their floors with S above. (b) KL-table B by depth and family: the loss is on needles at 117k and 245k;
copies and twins are flat. Confirmed on one box with one GPU model (run floor 0.000) [E1.34, E1.35].](figs/fig4-b1-recall-population.png){width=100%}

**The held-out loss sits in one group, in that map.** KL-table B differs from KL-group, which kept its held-out
margin, in four groups of projections. We built four flip maps, each KL-table B with one group set back, and ran
each on the B1 population, with the line written first. One group carries the loss: with the MLP down-projections of
layers 16-31 back at 3 bits, L is -0.02 [-0.13, +0.08], which recovers 98 % of the loss (+1.09 nats [+0.92, +1.24]).
The other three flips recover 7-27 % each and still lose recall at depth [E5.15]. Two limits apply. First, the cut is
not sufficient on other maps: the KL-only winner, the uniform map and the HAWQ-style map also hold these
down-projections at 2 bits [E5.13, E5.19], and all three keep their held-out margin (L = +0.09, +0.13 and +0.06)
[E1.34]. Second, the recall loss and the agent loss are different effects: the same flip map is still 43 task-runs
below the shipped file on the harder split (Table 2), and the agent loss of KL-table B is larger on short tasks, not
on long ones [E5.10, E5.14].

**The recall probe does not predict the agent result.** KL-table B has the held-out recall loss and the largest agent
loss. The KL-only winner has an agent loss of 60 task-runs and slightly *more* held-out margin than the shipped
file. So the recall probe saw one of the two damaged maps. The standard agent split did not separate the one of the
two that ran on it (the KL-only winner).

A local proxy did worse than KL: a map chosen by the sum of per-projection Hessian-weighted fit errors was 36.7 %
*worse* in KL at the same size, because it took bits from the last MLP layers, whose own fit error is small but whose
effect on the output is large (+46.2 % KL for that family alone) [E1.1, E1.2]. A HAWQ-V2-style map (average Hessian
trace times the squared fit error, exact knapsack at the same bits) was 12.7 % worse in KL [+10.6, +14.7] and also
lost one code copy [E1.29]. A uniform baseline (3 bits on the last 30 layers) beat the shipped map on KL on the build
half (-3.8 % [-6.0, -1.6]; untouched half -1.2 % [-6.6, +4.4], chat documents +13.6 %) and lost the same code copy
[E1.28]. Both baseline misses are on the one fragile item (an exact function body with the comment
line above it copied too; the shipped map's own margin there is below 1 nat), so we count them as weak evidence;
the shipped file passed that item in the same run.

Graded margins on the same 44 items at 117k (the margin probe of this section, with lines written before the run)
show no general recall loss for either baseline; they point the other way [E1.33]. On the 43 items without the fragile
one, the mean difference of the capped item margin against the shipped file was +0.164 nats [+0.016, +0.379] for the
uniform map and +0.148 [+0.016, +0.356] for the HAWQ-style map: by the line written first, both have more recall
margin than the shipped map. The gain sits in few items. Most items are at the 5-nat cap in every arm; the difference
comes from the two hardest needles of the shipped file (vault 8 and vault 10, +1.7 to +3.7 nats) and from one copy
function asked three times (+0.34 each). Counted once per function, the lower end of both intervals is +0.000. On the
fragile item both baselines are below zero (-0.325 and -0.258, against +0.264 for the shipped file), so their
recall-gate misses are that item only [E1.33].

![Graded recall margins per item, sorted, capped at 5 nats. (a) Qwen, 117k, the 44 recall items: uniform and
HAWQ-style baselines against the shipped file; 6 of 44 items differ, the rest sit at the cap in both arms [E1.33].
(b) Inkling 2 Mini, 117k and 245k (88 item-depth units): blanket q4_0, blanket q8_0 and the 4-bit global cache
against the release K/V setting; wide spread, no clear shift of the mean [E2.23].](figs/fig5-item-margins.png){width=100%}

**A naive 2-bit file on fresh seeds.** On fresh seeds of the standard split, the shipped build beats the naive 2-bit
file (Unsloth UD-Q2_K_XL, a K-quant) in the same engine by 36 task-runs of 336: 292 against 256 on seeds 104 + 105
(+15 and +21; seed-level p = 0.0056; interval [+11, +61]) [E1.32, E5.28]. This is the second of the three tests
that the author fixed before their results existed, and it passes. It compares a
trellis build with a K-quant file: the codec, the fits and the bit allocation all differ, so it does not isolate the
allocation method. The naive file ran with its own chat template; the first prompt of every
task-run had the same token count as the shipped file's (336 of 336). On the selection seeds the gap was 35 (302
against 267) [E1.20].

**One gate item traces to a band of up-projections, but that band does not explain the held-out loss.** Margins on
the gate's own prompts turned the pass / fail needle into a continuous, exact measurement. The failed needle
("vault 8") had a margin
of +1.62 nats on the start map. It was wrong, or between -1.6 and -2.1, on every map but one that moved the MLP
up-projections of layers 21-47 to 2 bits. One of those maps has only that change (its 32 up-projection downgrades are
layers 21-47 and five earlier layers, as in every map of this bisection). Every map without that change kept
the needle [E1.5]. A one-group flip table on the shipped file (21 rows) agrees, and adds two small groups: the
attention output projections (15 MiB) and the attention key / value projections (20 MiB) each pushed the needle below
zero [E1.11]. KL rates the layer 21-47 up-projections among the cheapest sources (0.024-0.026 % KL per MiB) [E2.13].

Three results limit this. First, the effect does not add. The one exception has the same band change and more bits
in two other groups: the attention q / k / v projections of the 48 linear-attention layers, and the MLP gate of
layers 35-38 (+339 MiB in total). It answered vault 8 correctly. Neither of the two groups alone restored the needle
[E1.5]. The uniform baseline holds every projection of layers 0-33 at 2 bits, which includes the up-projections of
layers 21-33 that the shipped map holds at 3 bits. Its vault 8 margin was +4.14 nats, against +1.34 for the shipped
file (the start map with its 8-bit head) in the same run [E1.28, E1.33]. So a flip table from one start map does not
predict the item on a different map. Second, this band does not explain the held-out loss. KL-group and KL-table B
both have the band change. On the held-out documents, KL-table B lost 1.07 nats and KL-group lost 0.13, which is
inside the refit floor [E1.34]; the held-out loss of KL-table B sits in the down-projections of layers 16-31 (above).
Third, the same up-projection band is the second cut of KL-table B, and it is a candidate, not more, for the agent
loss that stays when the down band is restored [E5.14]. So the claim is narrow:
exact margins can trace the loss of one item to a group of layers on one map.

**The reverse also holds.** KL rates the up-projections of layers 56-63 as the *worst* source (0.148 % per MiB).
They broke no recall item. A candidate that took all of layers 48-63 kept every recall item above zero but was
8.1 % worse in KL on the untouched documents [+3.2, +13.2], and 8-17 % worse on five document classes [E1.12]. Both
signals are needed. Over the 16 groups with both numbers, the rank correlation of KL cost and task cost was
$\rho = 0.007$ [-0.56, 0.62] [E1.10]; this interval is wide because most single-group task changes are inside their
noise, so we do not read it as evidence that the rankings differ, only that KL does not predict the task ranking
here. The task-guided search itself found no map that beat the start: the best of five task-guided maps missed one line
(a 356-row non-English chat document) and the study is paused [E1.13].

### 4.5 Local repair beats blanket precision

**K/V cache, by cache class (Inkling 2 Mini).** The model has 48 K/V caches: 8 for global-attention layers, which
grow with context, and 40 for sliding-window layers, which are rings of about 1,024 cells. A blanket q4_0 cache was
far outside our line (KL 0.0092 at 2k against the same weights with f16 K/V) [E2.1]. Table 4 shows the scan. The
40 sliding-window caches cost 240-320 MiB at f16 at any context length, while the global caches need 32 KiB per token
at f16 and cannot hold 262k tokens on 12 GB [E2.3]. So the repair spends precision where it is cheap per byte: f16
for the sliding-window caches and the cheapest type that passes the line (q8_0) for the global ones.

*Table 4. K/V type per cache class, KL against the same weights with f16 K/V (Unsloth's file, so only the K/V type
changes; WikiText-2, 20 x 2,048 tokens) [E2.1].*

| Global caches (8) | Sliding-window caches (40) | KL | Top-1 |
|---|---|---:|---:|
| q4_0 | q4_0 | 0.00924 | 96.13 % |
| q4_0 | f16 | 0.00560 | 96.92 % |
| q8_0 | q8_0 | 0.00356 | 97.70 % |
| **q8_0** | **f16** | **0.00271** | **98.02 %** |
| K q8_0, V q4_0 | f16 | 0.00367 | 97.53 % |

At 32k tokens the chosen setting gave KL 0.00251 (line <= 0.005, pass) and top-1 97.97 % +- 0.06 %, which misses the
98 % line written before the run by less than one standard error; we report it as failed as written [E2.2]. On our
own file the setting costs +0.00016 KL against f16 K/V [E2.4]. The repair is shown on KL and memory, not on recall:
an ablation with blanket q4_0 and blanket q8_0 on all 48 caches kept 24/24 needles and 20/20 copies at 64k, 117k and
245k, as the release setting did; the line written before that run asked for a recall miss in a blanket arm [E2.22].
Because pass / fail recall hit its ceiling, we measured the same 44 items at 117k and 245k as graded margins (the
smallest margin over the answer tokens, capped at 5 nats), paired against the release setting, with lines written
before the run [E2.23]. Even graded recall margins do not separate the blanket settings from the per-class one at
this resolution: the mean difference was -0.035 nats [-0.213, +0.146] for blanket q4_0 and -0.084 [-0.224, +0.061]
for blanket q8_0. A repeat of the release arm gave the same margin on every item (noise floor 0.000 nats), so the
width comes from the spread over items, not from run noise. The intervals resolve shifts of about 0.2 nats, not less.

**The same rule, one step further: 4-bit global caches.** At 245k tokens the q8_0
global caches do not fit in VRAM: 114,688 cells stay on the GPU and the rest is streamed from host memory, so decode
falls to 8.7 tokens per second. q4_0 halves the bytes per cell (9,216 B against 17,408 B for the 8 global
applications), so 250,112 cells fit in the same 2.2 GB and the host tail disappears up to 250k tokens; the 40
sliding-window caches stay f16 [E2.15]. The gates were written before any run. On Unsloth's file this setting had
missed the KL line (0.005135 at 32k); on M2 it passed (0.004552 +- 0.000047 against the line 0.005) [E2.16]. Decode
at 245k rose from 8.7 to 30.2 tokens per second (3.47x, line 13.05) and at 117k by 1.34x, with no change at 32k
(0.97x, inside the run-to-run band) [E2.17]. A KL pass is not enough to ship it: the setting also needs full recall at
117k and 245k, and it got 24/24 needles and 20/20 copies at both [E2.18]. The measured gain came from removing the
host tail, not from faster 4-bit attention, as the byte model predicted [E2.17]. It became the default of the published release (v1.0); below, "the release setting" means the q8_0-global
setting that the tests compared against. On AppWorld it scored 595 of 672 against 592 for the official weights
(interval [-13, +19]) and 596 for the 8-bit cache (interval [-16, +14]) [E4.12, E5.28]; its KL against the official
weights is measured only on a 10-document subset. On
graded recall margins the result is inconclusive: -0.120 nats [-0.320, +0.090] against the 8-bit global cache. The
interval is not below 0, but its lower end is below the non-inferiority margin of -0.25 nats that we wrote before the
run. One copy item (`_decimal_lshift_exact`, asked twice at 117k) went from +1.76 and +1.14 nats to -0.10 and -0.41,
at the third-last answer token [E2.23]; the pass / fail gate had counted every copy at this depth as correct [E2.18].

**A repair that KL rewards and tasks do not show (27B).** The L0xRE-V2 package stores the output head and the
embedding at 3 bits (its file headers). Our build has an exact 8-bit head and embedding (an exact 8-bit
head came first from the Escha Labs export) and fits them in 12 GB with a two-stage head. On the same body, the
exact head lowers KL from 0.0889 to 0.0602, which is 32 % [E5.17]. Its task test had its line written first. On the
harder split, with the two-stage head off in both arms, the shipped file scored 687 and the same file with the 3-bit
head and embedding scored 670; without the 19 mixed task-runs of one doubled shard of seed 107 the difference is +15
(+16 and -1; seed-level p = 0.46; interval [-25, +55]) [E6.3]. The result is "not shown on
tasks" [E5.17]. This is the largest KL change of any single repair in this paper, and the agent benchmark does not
see it at this size of test.

**Shipped runtime settings cost nothing measurable on tasks.** On the standard split, the shipped 27B build (q4_0
K/V tiered to host memory, two-stage head, drafting) scored 294 of 336 on fresh seeds; the same weights with f16 K/V
all in GPU memory and no head or drafting changes scored 295 (difference -1, interval [-21, +19]) [E2.14, E5.28]. On
the harder split the same comparison gives 670 against 670 (interval [-40, +40]) [E5.5]. On Inkling 2 Mini, M2 with
the release K/V setting (q8_0 global + f16 sliding-window) against the official weights with f16 K/V everywhere scored
596 against 592 of 672 [E2.19]; that test covers the weights and the K/V setting together and does not separate them.

**Repairs that did not pay.** See Section 5.

### 4.6 Select, then confirm on fresh data

On AppWorld seeds 100 and 101 (standard split) the shipped 27B build was compared with three alternatives (two of our
KL-guided maps and the original author's own fits) and kept as the best of the four: 302 against 301, 288 and 285
[E3.8]. A comparison with BF16 on the same seeds then showed the quantized build *ahead* of BF16 by 21 task-runs
[E3.6]. Rather than report that, we re-ran
both on two seeds never used for any choice, and later all four candidates on two more (Table 5).

*Table 5. AppWorld test_normal, pooled task-runs of 336 per seed pair. S = selection seeds; the other two pairs were
never used for any choice. Gap intervals are cluster-robust 95 %; p is the seed-level p [E5.28].*

| Arm | S: 100 + 101 | 102 + 103 | 104 + 105 | Ref. |
|---|---:|---:|---:|---|
| Kintsugi-27B as shipped (12 GB GPU; the selected candidate) | 302 | 294 | 292 | [E3.1, E3.2, E3.15] |
| KL-tools (candidate) | 301 | not run | 299 | [E3.8, E3.16] |
| Author's fits of the shipped layout (candidate; its own chat template) | 288 | not run | 289 | [E3.8, E3.16] |
| KL-only winner (candidate) | 285 | not run | 296 | [E3.8, E1.31] |
| Kintsugi-27B weights, f16 K/V (80 GB GPU) | not run | 295 | not run | [E3.3] |
| BF16 (never selected) | 281 | 293 | 294 | [E3.4, E3.5, E3.16] |
| Inkling 2 Mini, Unsloth UD-Q2_K_XL (never selected) | 283 | 283 | 281-283 | [E3.9, E3.13] |
| **Gap shipped - BF16** | **+21 [-1, +43], p = 0.057** | **+1 [-22, +24], p = 0.93** | **-2 [-25, +21], p = 0.87** | [E3.6, E3.7, E3.16, E5.28] |

On seeds 102 + 103 the quantized build is not significantly different from BF16 (294 vs 293; weights-only 295 vs
293, interval [-19, +23]) [E3.7, E5.28]. This is a non-significant difference, not a proof of equivalence: the
intervals are about 23 task-runs of 336 wide on each side. On seeds 104 + 105 it was 292 vs 294 [E3.16]:
again not significantly different. The +21 on the selection seeds is not a result. Versions 1.0.x gave it a
task-level p of 0.0025; at the seed level it is 0.057 [E5.28].

![The selection-seed lead on the standard split. (a) AppWorld score per seed pair for the shipped (selected) file,
BF16 (never selected) and the three other candidates of the selection; candidates other than the shipped file have no
run on 102 + 103. (b) The shipped - BF16 gap with cluster-robust 95 % intervals and seed-level p: +21 on the selection
seeds, +1 and -2 on the two fresh pairs [E3.1-E3.8, E3.15, E3.16, E5.28].](figs/fig6-seed-pairs.png){width=100%}

How much of it was selection? We wrote the test before the run: on seeds 104 + 105, the selection effect
$\Delta_{\mathrm{sel}}$ is the winner's drop from S minus the mean drop of the other three candidates, and we claim
"the selection seeds inflated the winner" only if its bootstrap interval over tasks is above 0. The winner fell by 10;
the others moved by -2, +1 and +11 (the KL-only winner rose from 285 to 296). So $\Delta_{\mathrm{sel}} = +13.3$ task-runs,
95 % interval [+0.0, +27.0] [E3.15]. The interval is not above 0, and it is a task-level interval, which is too
narrow (Section 4.1). The drop is within seed-to-seed variation; we cannot
separate selection bias from noise with this data. The never-selected BF16 arm also moved: by +12 from the selection
seeds to 102 + 103 [E3.10] and by +13 to 104 + 105 [E3.15].

The same check overturned a public claim. Our published head-to-head against Inkling 2 Mini (Unsloth's 2-bit file on
its own build) said the 27B build was better on AppWorld (302 vs 283). On fresh seeds it was 294 vs 283
(interval [-10, +32]), and we withdrew the claim on the public page the same day [E3.9, E5.28]. Inkling's score was
the same on both seed pairs. At the seed level the first result was not significant either (p = 0.090) [E5.28].

**The check also holds a real result.** Our Inkling build against Unsloth's setup gave
298 vs 283 on seeds 102 + 103 (+6 and +9; seed-level p = 0.021) [E3.12, E5.28]. No choice for M2 used AppWorld, so
this was not a selected
winner, but because of the withdrawal above we re-ran both setups on seeds 104 + 105 before any public claim, with the
rule written first: keep "better" only if ours is at least equal there. It was 298 vs 281-283 (two Unsloth task-runs
did not finish at the output cap, so we give a bound; on the 334 finished pairs +4 and +11, seed-level p = 0.012)
[E3.13, E5.28]. No Inkling arm moved by more than 4 task-runs between seed pairs [E3.14], against +12 for the
never-selected BF16
arm on Qwen. This is a setup-against-setup result (engine, K/V type and reasoning budget differ). Section 4.7 gives
the comparison with the setup equal.

**Lesson (a procedure, not a measured effect).** A configuration chosen by its score on a benchmark needs a held-out
confirmation before any comparison with another model or with its reference weights is claimed, because of the
winner's curse [Thaler; Cawley & Talbot], whose size our data could not measure. In this study the check removed
one public claim and two claims of our own first draft on the standard split, and it kept one. The seed-level
re-analysis of Section 4.1 is the same lesson applied to our statistics.

### 4.7 A second model: Inkling 2 Mini

The same loop ran on Inkling 2 Mini with the same tools: fit library, KL gate with paired bootstrap, recall gate at
depth, pre-written lines. Both builds run on one 12 GB GPU with a 262,144-token window (K/V past the GPU limit is kept
in pinned host memory and streamed; the host path matched the all-GPU path to KL < 1e-6 [S.1]).

**The map.** Our engine supports 2- and 3-bit trellis codes. Two maps were named before any result: an expert-layer
map (both expert matrices at 3 bits in 11 layers) and M2 (all down projections at 3 bits, gate / up at 3 bits only in
the 4 global layers). Both passed the line (at least 10 % lower KL than Unsloth's UD-Q2_K_XL, interval below zero,
top-1 not lower, file not larger); M2 was better and smaller [E2.5]. One structural line
(per-document correlation of engine and simulation >= 0.95) failed as written (r = 0.919); the same statistic for
Unsloth's file was 0.912, and on documents with at least 500 scored rows it was 0.997, so the line sat below the
noise floor of short documents [E2.6]. We record the miss and the decision to proceed separately. The recall checks
were full for every arm, so the choice of M2 was a choice on KL.

**The task result, with the setup equal.** Versions 1.0.x compared our build with Unsloth's file as two whole setups
(Section 4.6), and credited "the same steps" for a 27 % lower KL. A reviewer asked for the baselines that isolate the
method. We ran three files through one engine build and one launcher, with the K/V types, the window and the
reasoning budget equal: M2; Unsloth's UD-Q2_K_XL file (0.78 % larger); and a uniform trellis map at the same bytes as
M2, whose rule we fixed before the build (3 bits for both expert matrices of the last layers, 2 bits elsewhere). The
lines were written before any build or run [E5.20-E5.23]. Table 6 gives the agent scores.

*Table 6. Inkling 2 Mini on AppWorld, task-runs per seed. Standard split: one engine, launcher and setting for the
three files. Harder split: the official weights ran with f16 K/V on 48 GB cards (a different setup) [E5.22, E5.23].*

| Arm | 108 | 109 | 110 | 111 | Standard split, of 672 | 112 | 113 | Harder split, of 834 |
|------------------------|----:|----:|----:|----:|----------:|----:|----:|----------:|
| M2 (ours) | 151 | 149 | 148 | 150 | 598 | 311 | 327 | 638 |
| Uniform map, same bytes | 149 | 147 | 148 | 152 | 596 | 326 | 323 | 649 (of 833) |
| Unsloth UD-Q2_K_XL, same engine | 144 | 141 | 146 | 148 | 579 | not run | not run | not run |
| Official weights (NVFP4 / MXFP8) | not run | not run | not run | not run | 592 (seeds 102-105; M2: 596) | 306 | 298 | 604 |

- *M2 against the public 2-bit file.* 598 against 579: +7, +8, +2 and +2 on the four seeds; seed-level p = 0.019;
  cluster-robust interval [+3, +35]; the t-test over the four seed differences gives p = 0.059 [E5.22]. With the setup
  equal, the M2 file scores higher than Unsloth's file on agent work.
- *M2 against the official weights.* On the standard split the two are level: 596 against 592 on seeds 102-105
  (interval [-10, +18]) [E4.8, E5.28]. On the harder split M2 scored 638 against 604 (+5 and +29). The line was a
  non-inferiority line (margin -25 of 834), and it is met: the cluster-robust interval is [+6, +62]. We claim "not
  worse", not "better": the two arms differ in the K/V precision and the card class, and the gain is in one of the
  two seeds [E5.23].
- *M2 against the uniform map.* Level on both splits: 598 against 596 (interval [-12, +16]), and 638 against 649 on
  the harder split (uniform +15 and -4; seed-level p = 0.42) [E5.22, E5.23].

![Inkling 2 Mini on AppWorld test_normal, per seed. (a) Seeds 102-105: M2 with the release K/V setting, M2 with the
4-bit global cache, the official weights (NVFP4 / MXFP8) in the same engine, and Unsloth's setup (setup against
setup; two of its task-runs on seed 105 did not finish) [E3.12, E3.13, E4.8, E4.12]. (b) Seeds 108-111, one engine
and one launcher setting for the three files: M2, the uniform map at the same bytes, and Unsloth's UD-Q2_K_XL file
[E5.22]. Totals in the legends.](figs/fig7-inkling-appworld.png){width=100%}

**Where the KL gap comes from.** Table 7 puts the KL numbers next to the task numbers.

*Table 7. Inkling 2 Mini: three files in one engine build. KL against the official weights on 298 documents
(451,585 rows). Graded recall: mean difference of the capped item margin against M2 over 88 item-depth units at 117k
and 245k, with 97.5 % intervals (two comparisons) [E5.20, E5.21].*

| | M2 (ours) | Uniform map, same bytes | Unsloth UD-Q2_K_XL |
|---|---:|---:|---:|
| File size | 9,067,638,560 B | 9,067,638,624 B | 9,138,715,328 B |
| Mean KL | 0.03103 | 0.03182 | 0.04248 |
| KL against M2 | - | +2.5 % (97.5 % interval holds 0) | +36.9 % (M2 is 27.0 % lower) |
| Top-1 agreement | 93.64 % | 93.50 % | 92.71 % |
| Recall counts, 24 + 20 at 32k / 117k / 245k | full | full | full at 117k and 245k; 19 / 20 strict copies at 32k (an exact body with one comment line added; not read as damage) |
| Graded recall against M2, all units | - | -0.97 [-1.66, -0.34] | +0.87 [+0.31, +1.44] |
| Graded recall against M2, copy items | - | **-2.73** [-3.39, -2.10] | **+2.34** [+1.81, +2.87] |
| Graded recall against M2, needle items | - | +0.49 [+0.22, +0.81] | -0.36 [-0.68, -0.04] |
| AppWorld, standard split (Table 6) | 598 | 596 | 579 |

Three readings follow.

1. *The KL gap to the public file belongs to the codec, the fits and the engine format.* M2 has 27.0 % lower KL than
   Unsloth's file on this engine build (27.3 % on the build of versions 1.0.x [E2.6]). The uniform map, with no
   per-group choice, is already 25.1 % below Unsloth's file. That is 93 % of the gap. The per-group map adds 2.5 %,
   and its 97.5 % interval holds 0 [E5.20]. So we no longer credit our method's steps for that KL number.
2. *The down projections carry long-range copy margin.* The uniform map moves the down projections of layers 0-13
   to 2 bits; M2 keeps every down projection at 3 bits. KL and the agent benchmark do not separate the two files. The
   graded recall margins do: the uniform map has 2.73 nats less margin on the copy items, and 16 of its 88 units are
   below zero, all of them copies. The pass / fail recall gate had counted every one of its copies as correct,
   because that gate checks the extracted code and the margin covers every forced token [E5.21].
3. *The same measure is against our build.* Unsloth's file keeps its down projections exact (the vendor's 4-bit
   format) in 11 layers and gives its gate / up projections fewer bits. It has 2.34 nats *more* copy margin than M2,
   0.36 nats less needle margin, and no unit below zero (M2 has 3) [E5.21]. KL ranks the two files the other way, and
   so does the agent benchmark. The higher KL of M2 on copy rows that versions 1.0.x reported (0.760 against 0.608 in
   the engine) points the same way as the margins [E1.16, E1.18]; that metric saturates (0.19 with no weight change),
   so we report it and do not rank by it [E1.17].

**An allocation rule from one lineage did not carry to another.** Inkling 2 Mini is not a Qwen derivative: it is
another base lineage and another architecture (a looped mixture of experts). On the 27B model, the repair in context
was in the MLP down-projections (Section 4.4). M2 keeps every down projection at 3 bits, and the uniform map does not. We wrote the
prediction before any score was read: the uniform map loses agent work on the harder split. It did not: 649 against
638 for M2 [E5.23]. A second line asked if the tool-call documents show a larger KL gap for the uniform map than
all rows do, with its interval above 0; the gap is larger (+14.5 % against +2.5 %) but its interval holds 0
[E5.20, E5.23]. So we make no claim about agent work for the down projections on a second lineage. The method expects
this: it finds the allocation again for each quantized model, on that model's own probes. What transferred from the
27B model is the procedure and two facts about instruments: KL alone does not decide, and the group that KL treats as
equal can carry a behaviour that only a graded probe shows. What carries within one lineage is knowledge of the base
model (Section 4.9).

**A third-party file.** Versions 1.0.x compared M2 with a LookAtMyQuant file. To be exact, the file that we measured
is the 8.9 GB pack at Hugging Face revision 1318b804e687 of 2026-11-21 (63 files, 8,874,213,027 B), which its author
now calls v1 [E5.24]. It is level with M2 on average KL (-3.3 %, interval [-0.0037, +0.0016]) and 62 % higher on copy
rows; by document group it is 25 % better on English prose and 29-83 % worse on code, tools, agent traces and
reasoning [E1.19]. Two files with the same average differ by class by up to a factor of almost two. A check that we
made for version 1.1 found that 3 of our golden web documents are word-for-word copies of public FineWeb-Edu
documents that are in the calibration text of that file, and that 2 agent-trace documents share 6-8 % of their text
windows with it. Without these 5 documents the numbers are: all rows -3.5 % [-0.0039, +0.0015], prose -24.9 %,
agent traces +90 % (2 documents left), copy rows +47 %. The reading is the same [E5.25]. A newer file of the same size
exists: revision 6a953d2d1787 of 2026-11-23 (code at the author's GitHub commit 826e5dde). Its author reports, on their
own 6-class suite and reference, 62.5 % lower mean KL than their v1 file and 70.1 % lower on tools and on agentic text
(model card at that revision). These are the author's numbers; we did not measure them. The author's README (commit 92bb52d) lists eight ideas taken from the Kintsugi repositories, among them per-class KL on chat-templated text and dense expert Hessians. We did not measure
what these ideas do in that file. The new file is not yet measured on our golden set [E5.24]. No sentence of this paper about LookAtMyQuant applies to the new file.

*Table 8. The two builds side by side.*

| | Qwen3.8-27B (dense hybrid) | Inkling 2 Mini (looped MoE) |
|---|---|---|
| File | 10.55 GB | 9.07 GB |
| KL against the reference | 0.0579 vs BF16 at shipped settings [E4.5] | 0.0310 vs the official weights [E5.20] |
| Recall 24 + 20 | full at 117k and 245k [E4.3] | full at 64k, 117k and 245k [E4.4] |
| Agent, standard split, against the reference weights | 294 vs 293 and 292 vs 294 of 336: level [E3.7, E3.16] | 596 vs 592 of 672: level [E4.8]; with the 4-bit global cache 595 [E4.12] |
| Agent, harder split, against the reference weights | at temperature 1.0: +117 of 1,668 over four seeds; in BF16's setup 670 vs 614; at temperature 0: 330 vs 319, not significant [E5.4, E5.5, E5.18] | 638 vs 604 of 834: not worse; the setups differ [E5.23] |
| Agent against a public 2-bit file, one engine | 292 vs 256 of 336 (a K-quant file) [E1.32] | 598 vs 579 of 672 [E5.22] |
| Code (health gate) | HumanEval 159-161 / 164 [E4.9] | HumanEval 158 / 164 [E4.11] |

**A decision that these totals hide.** The AppWorld totals of M2 and of the official weights are level. Section 4.10
shows one decision at which the two files differ by a wide margin, the first call of a task, and shows that the
difference has no measured task cost.

### 4.8 Faults outside the weights (Inkling 2 Mini)

The release candidate engine passed its
KL gate (KL 0.003341, top-1 97.727 %) and failed the harness gate: 4/6, 4/6, 4/6 and 5/6 tasks in Claude Code, Codex,
Pi and OpenCode, with HTTP 500 "empty grammar stack" errors in every harness [E1.21]. The cause was one upstream code
hunk that our port had missed: the lazy tool-call grammar's anchored trigger fell back to a regex search, and the
MSVC regex library matches ^ and $ at line breaks, so a blank line inside an ordinary text answer started the tool
grammar [E1.22]. The upstream parser change (Aldehir Rojas, llama.cpp #32381) has the two-line guard. With it, a replay
of all 202 captured requests and 440 sampled stress requests gave 0 errors, and KL was unchanged to the last digit
[E1.23]. An audit of every ported upstream change then found a second missed hunk of the same change and an
off-path multi-slot bug [E1.23]. This is not a quantization effect, and we do not count it as evidence about bit maps.
It is the same lesson at the level of the shipped system: a gate on the average next-token distribution cannot see a
fault on the task path, so the release gates include the harnesses themselves.

The rerun on the fixed build had 0 server errors in all four harnesses, but one hard line still failed: in one
OpenCode task the model wrote a bash heredoc into a PowerShell tool and then looped on trivial commands [E1.24].
Two checks with rules written before the run separated model behaviour from an engine or quantization fault. At the
stuck turns the model itself put 0.96-1.00 of its probability on the "bash" tool name, with the grammar on or off;
and the same task ran 10 times on our build and 10 times on Unsloth's build with 0 loops on each [E1.25]. The gate
record stays "failed"; the release states the behaviour as a known limit. A separate bad-token check found 0
malformed tokens in 81,646 generated tokens on the final build [E1.26]; it is reported as a passed gate, not as
damage found.

**A second case, in the 27B launcher.** An independent test found a fault of the same kind in the serving stack
of the 27B build: with the drafter on and more than one request on a server, some answers are corrupted, and the
weights are not the cause. We found the cause in the engine and fixed it in release v1.2.2 (Section 4.11).

### 4.8b The method applied for a lab that asked (Inkling 2 Mini, patch 0050)

An outside lab, Mia's AI Lab, serves Inkling 2 Mini with an open recipe (the TensorFold engine on one DGX Spark), and
asked us for a fix of the first-call habit of Section 4.7. It is the first time that we applied the method for an
outside party: probe, locate, repair, measure.

*Probe.* We ran their reply parser (recipe v3) on 1,185 raw first replies that we had captured with the special
tokens. In the replies that hold a tool-call block, the content had a code block in only 19 of 171 and 6 of 59
[E14.2]. On one rented GB10 with the recipe's defaults and the official checkpoint, 385 of 834 first agent replies
(46.2 %) had no code block (417 AppWorld test_challenge tasks x 2 seeds) [E14.2].

*Locate.* The model does the work, and the server makes it unusable. The model writes its first action as a
tool-call block on a request that declares no tools. Their parser keeps the text, but it glues the code to the
sentence with no space and no fence, so a client that runs fenced blocks finds no code [E14.2]. In 57 request pairs,
the server reported the same tokens in both builds; 36 were byte-identical, and the other 21 changed from no code to
code with equal reasoning. The fault is in the reading, not in the tokens [E14.2].

*Repair.* Patch 0050 changes no token. On a request that declares no tools, it reads a tool-call block as a fenced
python or bash block, or shows a call with no code as text under a note line. It is on by default, and one setting
turns it off. Requests with tools read byte for byte as before; their identity test passes, with the same reply and
token SHAs in both builds [E14.2].

*Measured* (same box and requests) [E14.2]:

| | recipe v3 | v3 + 0050 |
|---|---|---|
| first replies with no code block | 385 / 834 (46.2 %) | 18 / 834 (2.2 %) |
| replies with code that ran with no error | 445 / 449 | 802 / 816 (98.3 %) |

Of the 378 tasks that changed from no code to code, the code ran in 370 (97.9 %). The box cost about 1.33 USD.

*Our own bundle.* We ported the same reading to our engine and shipped it in Kintsugi for Inkling 2 Mini v1.0.2. On
the rig (our released file, 417 first calls): no-code first replies 64 -> 11; 50 of the 53 rescued replies ran; the
other replies did not change (reasoning equal in 417 of 417, content identical or only extended); KL and top-1 equal
to the last digit [E14.3].

*Limits.* The patch fixes the output, not the habit: the model still picks the tool-call channel. We do not claim a
task gain. A small check of 40 full tasks gave 27 passes before and 29 after (sign test p = 0.69, no claim), while
dead turns fell from 14 to 1 and the runs used 11 % more completion tokens [E14.2]. This agrees with Section 4.10:
the habit has no measured task cost in this client [E7.13]. One rented box, one recipe version, first replies only
for the main count.

*Independent report.* Mia's AI Lab put the patch into its recipe v3.5 and published its own results, patch off -> on,
on one DGX Spark (GB10) at temperature 0.85 (Mia's AI Lab, post on X, 2026-11-30,
https://x.com/MiaAI_lab/status/2127398503361974383) [E11.1]: long-session checkpoints passed 3 -> 130 of 384; replies
with no runnable code 84 % -> 16 %; short agent tasks 76 % -> 95 % (variant A) and 91 % -> 99 % (variant B); no
regressions found in chat, in requests with tools, in streaming or in speed. These are the lab's numbers, not ours,
from its own task world and prompts; they are not a standard-benchmark result, and we did not recount them. The lab
states the same limit as we do: the patch fixes the output, not the habit, and with it about one third of the
long-session checkpoints pass.

*Why it counts.* KL cannot see this repair, because no token changes. The aggregate score does not show it. A score
of the three moves (act, ask, give up) does not show it either, because the model acts before and after. But a user
sees it: before the patch, about every second first reply gave no code that a client could run; after it, about one
in fifty. A fix of occasional bad behaviour is a result in its own right, and we report it as a behaviour change,
not as a benchmark gain.

*Credits.* Mia's AI Lab (the recipe, the ask, and the independent report); TensorFold (Ash Hart and contributors);
Jürgen Schmied (the Inkling 2 Mini CUDA engine, TensorFold PR #4441); ajensenwaud (the Inkling 2 reply and tool
parser, TensorFold PR #4124, recipe patch 0004); the vLLM team (the Inkling parser table). No person or company named
here endorses this work.

### 4.9 Readings across compressions of one base

The 27B files of this paper are compressions of one base model: the shipped file and the seven other quantized arms
of Table 1c, beside BF16 itself. We read such a set with a fixed rule. A behaviour that is in every compression and in
the reference is a trait of the base. A behaviour that the compressions share and the reference does not is shared
damage of what the files share (the codec and most of the fits). A behaviour in one map only is a candidate for damage
in that map. Four readings follow.

1. *The unasked answer* (Section 4.3) is in BF16 and in all eight quantized arms: a trait of the base. The maps
   change its rate, from 4.7 % to 17.3 % of the task-runs [E6.4].
2. *The vault 9 departure* (Section 6): the shipped file and KL-tools leave BF16's path at the same two early tokens,
   where BF16's own gaps are 1.41 and 2.95 nats. That is shared damage of the two files, not damage in the new map
   [E5.31].
3. *Blind instruments.* KL, the recall margins and the held-out recall test did not see the free-generation change
   (Section 6), and the teacher-forced agent-trace probe did not see a known loser (Section 3). Each is blind in the
   same way on every map.
4. *The returned tool* (Section 4.10): BF16 and every quantized file that we ran miss the return turn of BFCL
   miss_func. It is a trait of the base. The files change its rate: in one setup, from 36 of 200 (shipped) to 61 of
   200 (BF16) [E7.4].

For the next compression of the same base, these are known before any run: the habits to count, the tokens where the
quantized files tend to leave the reference, and the instruments that cannot see a given failure. They are a product
of the method. They did not carry to another lineage: on Inkling 2 Mini the down-projection rule of the 27B model did
not hold (Section 4.7). The reading itself did carry: on Inkling 2 Mini the first-call decision is in the official
weights and in a standard quant at one rate, and M2 changes that rate (Section 4.10).

### 4.10 Decision-point habits: from diagnosis to lever

Section 4.3 found that one decision carries a benchmark gap. This section makes that reading a procedure. It applies
the procedure to a second decision of the 27B model and to a second model family. For each habit it then asks for
the cheapest lever, and for the cost of that lever. Last, it repairs one habit outside the weights and confirms the
repair on held-out tasks, and it reports a first designed attempt inside the weights, which failed.

**What was known.** Several groups have reported that quantization can leave an agent or tool-use total unchanged
and change single decisions. Under 4-bit quantization a task score stays flat while the agents make more of the
tool-name errors that the full-precision model already makes [Jang et al.]. A small model misses required tool calls
almost three times as often at 4 bits, and a larger model of the same family does not [Roshaan et al.]. Up to 13.5 %
of single function-calling decisions change under stable scores [Ponrajan et al.]. Coding agents keep their accuracy
and change their solve paths [Mehboob et al.]. Capability classes hold or drop by class and by bit width [ACBench;
Prejzner]. So the observation of this section is not new, and we do not claim it. This section adds the instrument:
one frozen call, replayed with validity checks, under two miss rules, with the parent weights in one setup, with
levers and controls on the frozen turn, with a locate attempt that sealed parts of a private set test, with a noise
floor from seed twins, with a check of what the client receives, with a card of levers and their costs, and with a
repair that is confirmed on a held-out half of a benchmark and scored where it can cost.

A *decision-point habit* is a choice that a model makes at one kind of turn, at a rate that a count over many entries
can measure. The procedure has two parts and five steps.

*The diagnosis.*

1. **Detect.** Split a benchmark by turn type. Look for a turn type where two files differ.
2. **Freeze and replay.** Record one history. Send the one call that decides the turn to each file again.

*The lever.*

3. **Test the cheap levers on the frozen call.** First the prompt: the wording of the turn and the template options.
   Then the serving stack: the sampler, the reasoning effort, and what the client receives of the sampled reply.
4. **Locate in the weights.** Copy tensors between two files, and count again. Fit a group again with new seeds, to
   know how far one fit moves the count.
5. **Repair.** Change the cheapest lever, or build a map, that removes the habit. Confirm it on turns or tasks that no
   step used. Score it on all three moves of a tool decision (act, ask, give up), in a setting where a person can act
   and in one where nobody can, before it is called a fix.

This paper does steps 1 to 4 on three habits. It does step 5 outside the weights for one habit (the early hand-over
of a telecom agent, below), with a held-out half, a second seed and the trade. Step 5 inside the weights is open: the
first designed fits failed their line (below). Version 1.3 listed four steps;
its step 2 held the levers of step 3. "Habit" means what these
benchmarks punish, or what they count. It is not a general statement of quality.

**Detect: the totals are level, and one turn type is not.** BFCL v3 multi-turn [BFCL] has 800 entries in four
categories. In the category miss_func, one function is held back at first. A later turn (the *return turn*) puts it in
the tool list, with the fixed user line "I have updated some more functions you can choose from. What about now?". The
ground truth has calls at every return turn. We ran a third candidate map, KL-tools-3 (KL-tools with 29 projections
set back to the shipped widths; it passed our long-copy gates). Its totals are level with the shipped file: 493
against 505 of 800 on BFCL (scenario p = 0.34), and 1,354 against 1,335 of 1,668 on AppWorld test_challenge (four
fresh seeds, seed-level p = 0.53) [E7.1]. A split of the BFCL entries by turn type showed one cell. At the return turn
KL-tools-3 gave no tool call in 48 of 198 entries, and the shipped file in 28 of 199 (paired 29 / 9, exact sign
p = 0.0017). This cell is 1 of about 10 turn classes, and we found it after the run [E7.1]. Our workstation then ran
the benchmark loop again for each file (each file on its own history): live at the return turn, KL-tools-3 gave no
call in 57 of 198 and the shipped file in 32 of 200 (paired on the 198 shared entries 35 / 10, exact two-sided sign
p = 2.5e-4; these are live counts, not replay counts) [E7.2].

**Freeze and replay.** The benchmark records could not be replayed. The harness keeps the calls, but 63 % of the
tool-call replies also hold a short text before the call, and the record does not keep it [E7.2]. So we ran each of
the two files again on our workstation with every request kept: the official multi-turn loop, cut after the return
turn. HS\* is the history that the shipped file made (200 entries). HT\* is the history that KL-tools-3 made (198
entries; two entries are out). A *unit* is the first model call of the return turn of one entry on one history. The
replay sends that exact request to a file, with the prompt cache off, at the benchmark's temperature (0.001) and with
the same seed. One cell (one file on one history) takes about 35 minutes on one 12 GB card. The benchmark run takes
about 9 hours of model time.

Checks of the instrument [E7.2]: every replay prompt has the token count of the live call (200 of 200 and 198 of
198). Two repeats of one cell, one with the same seeds and one with other seeds, gave the same outcome on 200 of 200
units. At this temperature the replay is deterministic. The replay of a file on its own history agrees with its live call on
call / no call (not on the reply itself) in 190 of 200 units (95.0 %, shipped) and 177 of 198 (89.4 %, KL-tools-3):
live no call 32 and 57, replay no call 40 and 58. The live calls ran on the workstation and the replays on a rented
box with the same card type.

**Two miss rules.** Rule 1: the reply has no tool call. This is the rule of the study's plan, and every line was
written for it. Rule 2: no call names the returned function. We added rule 2 after the first results, so it is
exploratory. It is stricter: a reply that calls other functions is a miss. Table H1 gives both rules for every
comparison. We say which results hold under both.

*Table H1. The return turn. Misses of file X against file Y on the same requests, under both rules: counts, then the
units where only X misses / only Y misses, then the exact sign p. "Both, by entry": the entry is the unit and the two
histories are summed (the plan's pooled test); the first number is the difference in misses. All cells are
near-greedy (temperature 0.001) except the sampling row. Each file is one fit; "Seed twins" and "Families of fits",
below, give the range of one fit [E7.2, E7.4-E7.7, E7.9, E8.5, E8.7].*

| X against Y | History | Rule 1: no call | Rule 2: returned function not called |
|--------------------------------|-------------|-----------------------------|-----------------------------|
| KL-tools-3 against shipped | HS\* (200) | 48 / 40; 17 / 9; p = 0.17 | 80 / 61; 31 / 12; p = 0.0054 |
| | HT\* (198) | 58 / 31; 31 / 4; p = 3.5e-6 | 84 / 59; 32 / 7; p = 7.0e-5 |
| | both, by entry | +35; 40 / 10; p = 2.4e-5 | +44; 51 / 14; p = 4.5e-6 |
| BF16 against shipped, one 80 GB card, one setup | HS\* | 61 / 36; 33 / 8; p = 1.1e-4 | 77 / 59; 33 / 15; p = 0.013 |
| KL-tools-3 against shipped, the same card and setup | HS\* | 53 / 36; 24 / 7; p = 0.0033 | 81 / 59; 33 / 11; p = 0.0013 |
| BF16 against KL-tools-3, the same card and setup | HS\* | 61 / 53; 23 / 15; p = 0.26 | 77 / 81; 22 / 26; p = 0.67 |
| Shipped with earlier thinking stripped, against shipped | HS\* | 14 / 40; 6 / 32; p = 2.4e-5 | 31 / 61; 5 / 35; p = 1.4e-6 |
| | HT\* | 13 / 31; 6 / 24; p = 0.0014 | 41 / 59; 7 / 25; p = 0.0021 |
| KL-tools-3 against shipped, both with thinking stripped | both, by entry | +12; 16 / 4; p = 0.012 | +6; 12 / 5; p = 0.14 |
| Wording (a), KL-tools-3 against shipped | both, by entry | 13 / 5 misses; +8; 10 / 3; p = 0.092 | 66 / 60 misses; +6; 13 / 7; p = 0.26 |
| Wording (b), KL-tools-3 against shipped | both, by entry | 91 / 78 misses; +13; 29 / 15; p = 0.049 | 268 / 255 misses; +13; 34 / 21; p = 0.10 |
| Wording (c), KL-tools-3 against shipped | both, by entry | 97 / 28 misses; +69; 58 / 5; p = 1.7e-12 | 127 / 63 misses; +64; 56 / 8; p = 5.6e-10 |
| Sampling, three seeds, KL-tools-3 against shipped | both, by entry | 350 / 210 of 1,194; +140; 91 / 22; p = 3.7e-11 | 511 / 370 of 1,194; +141; 102 / 28; p = 4.4e-11 |
| Second-fit file against shipped | HT\* | 46 / 31; 29 / 14; p = 0.032 | 70 / 59; 30 / 19; p = 0.15 |
| | both, by entry | +26; 47 / 25; p = 0.013 | +23; 51 / 29; p = 0.018 |

**The replay is valid, and the gap depends on the history.** The plan's line asked for the gap on one history or
more (10 misses or more, p < 0.05), or on both together. Under rule 1 the gap is on HT\* (+27) and on both together
(+35), and not on HS\* (+8, p = 0.17). By the plan's wording the reading is "mixed": the weights effect is larger on
the history that the candidate made, and neither history effect is shown alone [E7.2]. Under rule 2 the gap is on
both histories (+19 and +25). The plan's set for the locate step is HT\*, and its gap there is 27 misses.

**The mechanism: the model says that the tool is not there.** The updated tool list is in the prompt of every unit.
In most misses the reply, or the thinking before it, says that the tool is absent ("I still don't see a ... function
in my available toolset", "these are the same tools"). Often the reply recites the old list. Counts of such misses: 46
of 58 for KL-tools-3 on HT\*, 24 of 31 for the shipped file on HT\*, and 53 of 61 for BF16 on HS\* [E7.3]. So most
misses are not a choice of text over a call. The model keeps its earlier belief about its tools over the tool block
in front of it. Under wording (c), where the user names the new function, 50 of 50 misses of KL-tools-3 and 13 of 14
of the shipped file still say that it is missing. These are counts of fixed phrases, not a reading of each text, and
the blind recount (below) did not repeat them. A second phrase list gave 52, 24, 53, 50 and 14: the reading is the
same, and the counts move by up to 6 [E7.3]. In the other misses the model sees the new tool and asks what to do with
it.

The misses are not explained by the length of the prompt. Split at the median prompt length, the shorter and the
longer half have 31 and 27 misses (KL-tools-3, HT\*), 10 and 21 (shipped, HT\*), and 29 and 32 (BF16, HS\*): no
consistent direction. Every reply ends normally or with calls. No reply is cut at a limit, and no call fails to
decode [E7.3].

**The trigger: three wordings of the return turn.** We changed only the last user message [E7.6].

- *(a) A paraphrase:* "The list of tools is longer than it was. Please try my last request again." Under rule 1 the
  misses almost go away for both files: 4 and 1 for the shipped file (40 and 31 with the benchmark line), 8 and 5 for
  KL-tools-3. The two files are not separated (p = 0.092).
- *(b) No announcement:* the user's request of the turn before, sent again word for word. Under rule 1 the rates
  are those of the benchmark line (shipped 40 and 38; KL-tools-3 42 and 49). Under rule 2 they are high for both
  files (125 to 136 of about 200), because many replies call other functions.
- *(c) The function is named:* "I have added the function \<name\> to your tools. Use it now for my last request." The
  shipped file misses 14 and 14. KL-tools-3 misses 47 and 50. The gap grows, under both rules.

The benchmark line does not repeat the request and does not name the tool. Wording (a) asks for the last request
again, and most misses go away. So the line is a trigger, and the weights decide how often a file falls for it. Of the
three lines written first, one is met at the edge and two are not. With wording (b) the gap holds under rule 1
(p = 0.049) and not under rule 2 (p = 0.10). With wording (a) the gap is not shown. With wording (c) the miss rate is
not under 5 % for both files (7.0 % and 24.4 %), so the reading "the model can call the tool but does not notice it"
is not established as written (Table 10).

**Serving levers.** These are measurements, not product changes [E7.5].

- *Earlier thinking stripped.* A template option drops the thinking text of the earlier turns from the prompt. The
  shipped file then misses 14 and 13 in place of 40 and 31 under rule 1: 62 % fewer. Under rule 2 it misses 31 and 41
  in place of 61 and 59: 40 % fewer. For KL-tools-3 the misses fall from 106 to 39 under rule 1. Both results hold
  under both rules. With thinking stripped in both files, a small gap between them stays under rule 1 (+12,
  p = 0.012) and is not shown under rule 2 (+6, p = 0.14). A later test measured what this option costs on the
  earlier tool turns of a conversation ("The cost of the cheapest lever", below).
- *Reasoning effort xhigh* on KL-tools-3: 67 misses against 106 (by entry -39; 17 / 45; p = 5.0e-4), which is level
  with the shipped file at the default effort (-4, p = 0.78). The result is the same under rule 2.
- *Sampling.* The benchmark is near-greedy. With the launcher's default sampler (temperature 1.0, top-k 20,
  top-p 0.95, min-p 0.05) and three seeds, the gap between the two files holds on each seed: +49, +49 and +42 misses
  under rule 1 (mean +46.7, 95 % t interval [+36.6, +56.7] over the three seeds; near-greedy +35), and +58, +51 and
  +32 under rule 2 [E7.7]. The line written first ("the gap holds when the model samples") is met.

**The parent check.** The benchmark's BF16 arm ran in another setup, so we ran BF16 and the shipped file on the same
requests on one 80 GB card, with one engine build, one template, a 16-bit K/V cache, no drafting and temperature
0.001 [E7.4]. On HS\*, BF16 misses 61 of 200 return turns and the shipped file 36 (33 / 8, p = 1.1e-4). Under rule 2
it is 77 against 59 (33 / 15, p = 0.013). The line written first ("on identical prompts the shipped map misses the
returned tool less often than the parent") is met, and the result holds under rule 2. KL-tools-3 on the same card is not separated
from BF16 (53 against 61, p = 0.26; rule 2: 81 against 77). The setup has a small effect: the shipped file misses 36
on this card and 40 in the 12 GB setup on the same requests; 10 entries differ (p = 0.34). The BF16 cell on HT\* did
not finish in its time limit (190 of 198 units) and is in no claim.

The statement is narrow. At the return turn of this benchmark, at temperature 0.001, on one history, in one setup,
BF16 misses the returned tool more often than the 2.47-bit file. We do not claim that the file is better than BF16
in general (Section 4.2 states the same limit for AppWorld).

**The parent check on the whole benchmark: the setup is not the cause.** The benchmark's BF16 arm (461 of 800) ran on
an 80 GB card with one engine build, a 16-bit K/V cache, no drafting and no two-stage head; the shipped file's 505 ran
with the release launcher's defaults on a 24 GB card. To remove that difference we ran the shipped file in the BF16
arm's exact setup, recovered from its records: the same card type, the same engine source and build script, the same
server flags and environment (only the model path differs), the same template and layer, the same client commit,
temperature 0.001 (the benchmark's default) and the same per-call seeds. The plan, its gates and its words were
committed before any box was rented [E8.17]. All gates passed, and every entry ran once. The file passes 507 of 800
against BF16's 461: +46, paired by scenario, random sign-flip p = 5.6e-4 (exact 4.7e-4), 95 % interval [+21, +71]. The words written first
were "above BF16 in the same setup" if the lower bound is above 0, so that is the verdict, in this setup and at this
temperature. Against the file's own release-setup run the difference is +2 (p = 0.91, [-16, +20]): the setup changes
which entries pass (80 differ, against 13 between two release-setup runs) but not the total. The gap is not one class:
the largest class of discordant entries holds 22 % of it. By category the file passes 148 / 139 (base), 117 / 94
(miss_func), 106 / 101 (miss_param) and 136 / 127 (long_context) against BF16. It also writes more on miss_func: 1.15
times BF16's tokens and 1.16 times its time there, and about the same over all 800 entries (1.01 and 1.03); it writes
about as many miss_func tokens in its release setup, so this is the weights, not the setup. One draw per entry; one
benchmark.

**Locate, part 1: what the candidate maps share (a negative result).** Three candidate maps (KL-tools, KL-tools-2,
KL-tools-3) miss the return turn at about BF16's rate. Against the shipped map they share 73 changed projections: 40
raises and 33 cuts. The plan fixed a rule before any cell ran. An arm "carries" the effect if it has 60 % or more of
the gap on HT\* with p < 0.05. It is "clear" if it has 30 % or less with p >= 0.05. Otherwise it is "partial". The
shipped map with the 40 raises misses 44 against 31 (+13, p = 0.029, share 0.48: partial). The shipped map with the
33 cuts misses 36 (+5, p = 0.36, share 0.19: clear). No side carries. The plan's stop line for this case is "diffuse
at the side level", and the hunt at the level of the map stopped there [E7.8]. Five arms with one kind of projection
each had already run, and none carries: +8, +10, -3, +4 and +2 misses on HT\* (linear-attention q / k / v, MLP
gate, linear-attention output, MLP down, MLP up). The planned candidate map without the carrying kind was not built. Under
rule 2 no arm of this part separates from the shipped file.

**Three results about the parent, and a sentence that we withdraw.** The habit is the parent's: BF16 has the highest rate of
the files that we ran in one setup (61 of 200, against 36 for the shipped file) [E7.4]. Three results point the same
way. (1) More bits move the count toward the parent. The shipped file with the 40 common raises, each from 2 to 3
bits, misses 18 turns more than the shipped file over both histories (26 / 11 by entry, p = 0.020; rule 2: +16,
p = 0.059), while the 33 cuts do not move it (+2) [E7.8]. (2) The two candidate maps with a measured KL below the
shipped file's (KL-tools, -8.1 %; KL-tools-2, -2.4 %) miss this turn in the benchmark runs in 59 of 200 and 52 of 195
entries, against 28 of 199 for the shipped file and 54 of 200 for BF16 in its own setup [E14.4, E6.14, E7.1]. (3)
KL-tools-3 is not separated from BF16 in one setup (53 against 61, p = 0.26) [E7.4]. Version 1.3 drew a general
sentence from these three results: at this turn a file that is closer to the parent, in bits or in KL, has more of
the parent's habit. **Version 1.4 withdraws that sentence.** Each of the three results compares maps with one fit
each. A line written before the fits of a later test said: the sentence stays only if the gap between KL-tools-3
and the shipped file is outside the spread of their fit draws under both miss rules. The written verdict is "inside
the twin spread" ("Families of fits", below) [E8.7]. The three results stay as counts, and each one-fit count has
the range of one fit beside it: up to 8 and 11 misses of 230 units for the shipped file ("Seed twins"), and 8 to 44
misses of 510 units inside the two families. *Post hoc,* one lead stays open. On the absence-belief count over all
user lines, with the classifier that passed its check, the two families do not overlap: 7 to 20 replies of 599 units
for the shipped family, and 41 to 60 for the KL-tools-3 family (by entry 78 / 11). That passes only the size clause
that was amended after the read, and its test, the sealed half of that set, is not reported in this document. So the sentence
is withdrawn as a result and kept as an open lead, with nothing in between. Two more facts stay. The raise arm is "partial" by the plan's rule. And
the first-call decision of Inkling 2 Mini goes the other way: there the file with the lower KL is the one that
departs from its parent (below).

**Locate, part 2: two files with one bit map (suggestive only; mixed on a private set).** The second-fit file has the same bit map as the
shipped file and a second set of fits (Table 5). We use the pair because a transplant
between two files with one bit map is a byte-exact copy of tensors. It does not rank the two sets of fits: this is
one turn of one benchmark. The second-fit file misses 51 and 46 return turns against 40 and 31 (both histories by entry: +26; 47 / 25; p = 0.013). By the plan's rule this arm is
"partial" (share 0.56 on HT\*). So the low rate of the shipped file at this turn belongs to its fits as much as to
its bit map.

The two files differ in 1,653 tensors: 1,600 fit tensors (400 coded projections, each with a code, two scale vectors
and a bias that the engine does not apply) and 53 others (the embedding, the output head, 48 convolution weights of
the linear-attention layers and 3 norm weights). An amendment, written before any of its cells ran, set a *half-gap
rule*: an arm meets it if its difference to the shipped file, by entry over both histories, is 13 misses or more with
p < 0.05. An arm "carries" if it meets the rule and its complement arm does not. Table H2 gives every arm.

*Table H2. Tensor copies between the shipped file and the second-fit file, against the shipped file, by entry over
both histories (difference in misses; entries up / down; exact sign p). "Half-gap" is the label by the amendment's
rule. "Plan" is the label by the plan's rule on HT\* against the gap of KL-tools-3 (27 misses), with the share
[E7.9].*

| Arm (base file + tensors copied in) | Rule 1 | Rule 2 | Half-gap | Plan |
|------------------------------------|--------------------|--------------------|-----------|-------------|
| Shipped + the 53 other tensors | -3; 15 / 17; p = 0.86 | 0; 20 / 19; p = 1 | not met | clear |
| Second-fit + the shipped file's 53 other tensors (so: the 400 second fits) | +26; 47 / 23; p = 0.0056 | +24; 51 / 27; p = 0.0088 | met; carries | partial (0.59) |
| Shipped + the output head alone | -7; 1 / 6; p = 0.12 | -5; 1 / 5; p = 0.22 | not met | clear |
| Shipped + second fits, attention and linear-attention kinds (208 projections) | +31; 44 / 19; p = 0.0022 | +20; 40 / 26; p = 0.11 | met; carries | carries (0.67) |
| Shipped + second fits, MLP kinds (192) | +18; 36 / 21; p = 0.063 | +21; 41 / 25; p = 0.064 | not met | partial (0.33) |
| Shipped + second fits, layers 0-31 (200) | +31; 43 / 21; p = 0.0081 | +23; 43 / 28; p = 0.096 | met; carries | carries (0.85) |
| Shipped + second fits, layers 32-63 (200) | +3; 28 / 25; p = 0.78 | +5; 30 / 28; p = 0.90 | not met | clear |
| Shipped + second fits, attention q / k / v of the linear-attention layers (48) | +8; 23 / 15; p = 0.26 | +5; 28 / 20; p = 0.31 | not met | partial (0.33) |
| Shipped + second fits, linear-attention gate (48) | -2; 21 / 23; p = 0.88 | -10; 21 / 30; p = 0.26 | not met | clear |
| Shipped + second fits, linear-attention output (48) | +21; 32 / 17; p = 0.044 | +25; 40 / 20; p = 0.013 | met; carries | partial (0.44) |
| Shipped + second fits, attention q, k, v, output of the full-attention layers (64) | +4; 18 / 15; p = 0.73 | +6; 28 / 21; p = 0.39 | not met | clear |

What the table supports under rule 1: the fits carry the gap between the two files, and the head and the other
tensors do not. The arm with the 400 second fits has the whole gap (+26), and the arm with the 53 other tensors has
none (-3). Two arms with the shipped file's metadata reach the whole gap (+31 and +31), so the metadata keys of the
second-fit file are not needed. The fits of layers 0-31 carry it and those of layers 32-63 do not (direct difference
+28, p = 0.0054). The split by kind is not sharp (direct difference +13, p = 0.28), and the parts do not add: +31 and
+18 against +26 for all 400. Inside the attention kinds, the output projections of the linear-attention layers meet
the half-gap rule at the edge (p = 0.044); the three other group arms do not carry.

We call this result **suggestive only**, for three reasons.

1. *It does not hold under every rule.* Under rule 2 the gap between the two files is not shown on the plan's
   history (HT\*: 70 against 59, p = 0.15; the arm with the 400 second fits: 71 against 59, p = 0.12). Over both
   histories by entry it is there (+23, p = 0.018; +24, p = 0.0088), but the two half splits are not: the two kind
   halves are level (+20 and +21), and the layer half is at p = 0.096.
2. *The labels depend on the rule.* By the amendment's half-gap rule the arm with the 400 second fits and the
   output-projection arm are "met". By the plan's own rule both are "partial" (shares 0.59 and 0.44). We give both
   labels. The plan's rule was written for the transplants of part 1; its use here is an extension by the recount.
3. *The test set is the set that gave the lead.* Every arm ran on the same public entries on which we found the
   gap. The reference gap is small (47 entries up, 25 down), so an arm with half of it often cannot reach p < 0.05.
   Six primary and six secondary tests ran, with no correction for their number; by chance alone about 0.3 of six
   tests show p < 0.05.

**A fresh private set.** To test the result on entries that no step had used, we generated a private set of return
turns. It has the structure of BFCL miss_func and no overlap with the public entries, and it is split into a
development half and a sealed half. The plan and its lines were committed before any model row. On the development
half we made two histories in the same way (one by the shipped file, one by KL-tools-3) and replayed the return turn.
The primary set is the 115 entries with a vague user line, on both histories: 230 units. Every count below is against
the shipped file on those units, by entry, under rule 1 and then under rule 2 [E7.15].

- *The control holds.* KL-tools-3 misses 83 units against 62 (+21; 27 / 10; p = 0.0076). Under rule 2 it is 89
  against 71 (+18; 25 / 10; p = 0.017). So the instrument sees the gap of the candidate map on fresh entries.
- *The gap between the two same-map files is not shown.* The second-fit file misses 74 against 62 (+12; 16 / 8;
  p = 0.15). Under rule 2 it is 83 against 71 (+12; 17 / 8; p = 0.11). The line written first asked for a gap above 4
  misses with p < 0.05 under both rules. It is not met. The direction is that of the public entries, and the rate is
  a little lower (5.2 against 6.5 misses for each 100 units). The plan had stated the limit before the run: a gap of
  the public size is about 15 misses on this set, with p near 0.05 at best. So this reads "not shown at this size",
  not "absent". By the plan's rule, the lines on the fit copies and on the repair arms were then not read. The rest
  of this list is a report.
- *One of the public leads shows again, and the others do not.* The shipped file with the second fits of the
  attention and linear-attention kinds (the kind half that led on the public entries, Table H2) misses 84 against 62
  (+22; 24 / 8; p = 0.0070). Under rule 2 it is 90 against 71 (+19; 22 / 9; p = 0.029). The other leads of Table H2 do
  not show again: the arm with all 400 second fits, the arm with the fits of layers 0-31 and the arm with the
  linear-attention output fits are at +10, -1 and +1 misses (their counts are in the evidence row).
- *A lead in the other direction, chosen after the look.* Five graft arms put the shipped file's fits into the
  second-fit file. One of them has the shipped fits of the attention and linear-attention kinds: it is the reverse
  of the copy above. It misses 51 units against 62 for the shipped file (-11; 7 / 18; p = 0.043). Under rule 2 it is
  59 against 71 (-12; 6 / 19; p = 0.015). Against its own base, the second-fit file, it misses 23 units fewer (4 /
  23; p = 3.1e-4), and 24 fewer under rule 2. We did not predict a count below the shipped file. We chose this arm
  after we looked at the development half: it is 1 of 5 graft arms, and their lines were not read. A guard read of
  the first turn of every entry found a valid tool call for every arm (150 of 150).
- *Where these two leads sit.* The primary set has two vague user lines: the benchmark's line and a second wording.
  Both leads sit mostly under the second wording (+19 of the +22, and -10 of the -11). There the control gap is small
  (+2). Under the benchmark's line the control gap is +19, and the two arms are near the shipped file (+3 and -1).
- *With the function named* (35 entries, 70 units), the shipped file, the second-fit file and the two arms almost
  stop missing (2, 1, 1 and 3 misses). KL-tools-3 misses 9.

**One read on the sealed half.** The graft arm of the list above then got one read on the sealed half. New lines
were written before the read [E7.16]. *C, the control:* KL-tools-3 misses more than the shipped file, with p < 0.05
under rule 1; if C fails, the other lines are not read. *S-1:* the graft misses less than its base, the second-fit
file, with p < 0.05 under both rules, and with 75 % of the base's misses or fewer under both rules. *S-2:* the graft
misses less than the shipped file, with p < 0.05 under both rules. *S-3:* the reverse copy misses more than the
shipped file, with p < 0.05 under both rules. The histories of the sealed half were made in the same way. Every count
is by entry on the 230 units of its primary set, under rule 1 and then under rule 2.

- *C, the control, fails.* KL-tools-3 misses 78 units against 62 (+16; 24 / 12; p = 0.065). Under rule 2 it is 89
  against 75 (+14; 22 / 13; p = 0.18). So by the rule written before the read, no repair line is read. The counts
  that follow are a report.
- *S-1, the graft against its base.* 55 misses against 79 (-24; 7 / 29; p = 3.1e-4; ratio 0.70). Under rule 2 it is
  65 against 81 (-16; 9 / 24; p = 0.014; ratio 0.80, which is above the 0.75 of the line).
- *S-2, the graft against the shipped file.* 55 against 62 (-7; 10 / 15; p = 0.42). Under rule 2 it is 65 against 75
  (-10; 9 / 16; p = 0.23).
- *S-3, the reverse copy against the shipped file.* 75 against 62 (+13; 19 / 9; p = 0.087). Under rule 2 it is 81
  against 75 (+6; 15 / 12; p = 0.70).

The lead of the development half did not hold. The control did not reach its line, so the lines are not read. With
the control, the reading rule gives the same words: the graft is not below the shipped file (S-2 fails under both
rules), and its cut against its own base misses the 75 % part of S-1 under rule 2. One thing repeats on unread data,
as a report: the graft misses less often than its own base (55 against 79 under rule 1), mostly under the second
vague wording (-15 of the -24). It brings the second-fit file to about the level of the shipped file, and not below
it. We chose this arm after we looked at the development half, as 1 of 5 arms. The sealed read is the test that such
a choice needs, and it does not confirm a repair. On the sealed half the gap between the two same-map files shows
under rule 1 (+17; 26 / 12; p = 0.034) and not under rule 2 (+6; p = 0.49). A guard read of the first turn found a
valid tool call for every arm (150 of 150). No repair is confirmed on held-out turns.

One fact from the public entries agrees with the last point: with wording (c) the second-fit file is close to the
shipped file (18 and 21 misses against
14 and 14; p = 0.14), and KL-tools-3 is not (47 and 50). So the gap between the two same-map files and the gap of the
candidate maps are not the same thing.

**Seed twins: how far one fit moves the count.** A fit rounds the weights of a projection to a code, and its seed
changes the rounding. So a difference between two files with one bit map can come from a fit method or from one
draw. To measure the draw, we fitted the group of the two leads again three times: the attention and
linear-attention kinds of all layers (208 projections), with the same public Hessians, the same widths and three new
seeds. Each new fit gave two files: the shipped file with it (an S twin) and the second-fit file with it (a V twin).
The amendment with its lines was committed before any fit. The twins ran on the development half, on the same 230
units [E8.5].

- *One new seed moves the shipped file's count by up to 8 and 11.* The shipped file misses 62 units under rule 1 and
  71 under rule 2. Its three twins miss 54, 64 and 61, and 60, 67 and 66. The amendment defines the twin noise as the
  largest difference between a twin and its reference. It is 8 misses under rule 1 and 11 under rule 2. Two twins
  of the shipped file differ from each other by 10 under rule 1.
- *The graft's lead over the shipped file is of that size.* The graft of the list above is the second-fit file with
  the shipped file's fits of this group. It misses 51 and 59. The three V twins have a new fit in the same place.
  They miss 54, 53 and 58, and 62, 60 and 68. One twin of the shipped file (54) is as low as they are. The amendment
  had two lines. "The lead can be rounding" needed a twin noise of 10 or more under rule 1: not met (8). "The low
  count is a recipe, not a draw" needed, among other parts, each V twin to be 6 or more below the shipped file: not
  met (8, 9 and 4 below). So the written reading is "not separated at this size".
- *The +12 of the second-fit file gets no reading.* The amendment called it "inside the noise" at a twin noise of 12
  or more, and "outside" at 6 or less. The noise is 8.
- *The candidate map against the shipped file's twins.* KL-tools-3 misses 83. That is 21, 29, 19 and 22 above the
  shipped file and its three twins (p from 1.9e-4 to 0.024). Under rule 2 it is 18, 29, 22 and 23 above. These are
  draws of the shipped file only. The draws of the candidate map came later ("Families of fits", below).
- *One difference is larger than the twin noise, as a report.* The second-fit file misses 74 and 83. With any of our
  four fits of this group in it (the shipped file's draw and the three new ones) it misses 51, 54, 53 and 58: that
  is 23, 20, 21 and 16 fewer (p from 3.1e-4 to 0.0070). Under rule 2 it misses 24, 21, 23 and 15 fewer. The four
  draws have a range of 7. No line was written for this before the look. So a second sealed read tests it (below).

The consequence is a rule for this section. At this set size, one fit of one file moves the count by about 10 units.
So a gap between two files with one fit each says little about the files when it is under about twice that. The gap
of part 2 on the public entries, and every arm of Table H2, were read without this floor.

**A second sealed read: the control fails again.** The private set has a second sealed part: 150 entries that no
model had read. It got one read, for the report of the last point. The lines were committed before any of its rows
[E8.6]. *C, the control:* KL-tools-3 misses more than the shipped file, with p < 0.05 under rule 1; if C fails, the
line is not read. *L-AS:* each of the four grafts misses less than the second-fit file under both rules; three or
more of them with p < 0.05 under both rules; and a mean cut of 12 misses or more for each 230 units under rule 1.
The wording for each outcome was fixed with the lines. Seven files ran on two histories, made as before. The primary
set has 115 entries and 230 units.

- *C, the control, fails.* KL-tools-3 misses 57 units against 55 (+2; 14 / 11; p = 0.69). Under rule 2 it is 64
  against 64. So the line L-AS is not read. The wording fixed for this case is: the sealed set did not show the known
  gap of the candidate map, and the line was not read.
- *The graft counts, as a report under a failed control.* The second-fit file misses 70 and 76. The four grafts miss
  49, 48, 43 and 49 under rule 1: that is 21, 22, 27 and 21 fewer (p from 5.7e-6 to 0.0059). Under rule 2 they miss
  56, 53, 48 and 56: that is 20, 23, 28 and 20 fewer (p from 5.7e-6 to 0.0094). Each part of L-AS, taken alone, would
  be met. The line is still not read. The rule was written first, and the control is the test that the instrument
  works on this set.
- *Against the shipped file, nothing is claimed.* The shipped file misses 55 and 64. The grafts are 6, 7, 12 and 6
  below it under rule 1 (p from 0.064 to 0.54), and 8, 11, 16 and 8 below it under rule 2 (p from 0.027 to 0.31).
  The twin noise of the development half is 8 and 11.
- *A trade inside the same turn type.* With the function named (35 entries, 70 units), the shipped file misses 6
  units and the second-fit file 11. The four grafts miss 21, 19, 25 and 19. That is more than their base: +10, +8,
  +14 and +8 (p = 0.039, 0.065, 9.8e-4 and 0.031). KL-tools-3 misses 20 there (+14 against the shipped file; 11 / 1;
  p = 0.0063). On the development half the three new draws went the same way (11, 9 and 6 misses, against 1 for their
  base), and the shipped file's draw did not (3). So "fewer misses" cannot be said for these grafts without the
  user line: they miss less under the vague lines and more under the named line.

*The control is weak, and we say so plainly.* The control compares one fit of the candidate map with one fit of the
shipped file. It gave +21 misses on the development half (p = 0.0076), +16 on the first sealed half (p = 0.065) and
+2 on the second sealed part (p = 0.69). The twins show that one fit of one file moves the count by 8 to 11 of 230
units. So a one-fit gap is not a stable control at this set size: a set of 115 entries can miss it. This does not
rescue the graft lines, which stay "not read". It means that the next test needs a control with several fit draws
for each file, and more entries. The status of the graft is as follows. Against its own base it cuts 16 to 23
misses of 230 units on the development half (four draws), 24 on the first sealed half (one draw) and 21 to 27 on
the second sealed part (four draws), each under rule 1. It trades misses under the named line. It has no lead over
the shipped file. And it is not confirmed by the rules written first.

**Families of fits: four draws for each file.** The weak control leads to the next step: read a file as a *family*
of fit draws. We made a second private set in the same way. It has a development half of 300 entries (135 with the
benchmark's line, 120 with the second vague wording, 45 with the function named) and a sealed half, which is not
reported in this document. On the development half two families ran on both histories, 599 units (one entry has no request on one
history; the earlier text of this version said 600, and a blind recount found the error): the shipped file with its three
twins, and KL-tools-3 with three twins of its own (the same group of 208 projections at its own widths, with the
same seed offsets) [E8.7].

- *The lines written before the fits: the verdict is "inside the twin spread".* On the 255 entries with a vague
  line, the shipped family misses 108, 101, 105 and 109 units under rule 1 (range 8). The KL-tools-3 family misses
  138, 140, 129 and 169 (range 40). The families do not overlap; the mean gap is +38.2; by entry it is 98 / 36
  (p = 8.1e-8). Under rule 2 the counts are 137, 121, 123 and 132 (range 16) against 164, 158, 150 and 194 (range
  44), with the same mean gap (95 / 36). The line reads "outside the twin spread" only at a mean gap of twice the
  larger range, and it reads "inside" when the mean gap is under the larger range. 38.2 is under 40 and under 44. So
  by the words written first the gap is "inside the twin spread" under both rules. The large range comes from one
  draw of the KL-tools-3 family that is far above the three others (169). The study's record calls the clause badly
  written, and it does not change the verdict. We do not change it either, and we apply the consequence that was
  written with the line: the general sentence about the parent is withdrawn (above), and a one-fit comparison has
  the range of one fit beside it.
- *A second score: the absence belief.* A rule-1 miss holds two kinds of reply. In one, the model says that the tool
  is absent: that is the habit of this section. In the other, the model names the new tool and asks before it acts.
  A classifier of the reply text separates them. It was checked before use, with a pass line written first. Two
  readers, blind to the file and to the user line, labelled 120 replies with no call (Cohen's kappa 0.97). The first
  classifier failed: the readers agreed with 45 of the 73 replies that it called "absent" (0.62; the line was 0.9).
  A second classifier was written and checked on a fresh sample of 120. The readers' kappa is 0.98, and the 45
  replies that it calls "absent" are the readers' 45. Both readers are LLM agents; no person read the samples.
- *The family gap on that score.* Over all 300 entries, the shipped family has 20, 7, 14 and 15 absence-belief
  replies in 599 units (range 13). The KL-tools-3 family has 55, 45, 41 and 60 (range 19). Every member of the one
  family is above every member of the other; the mean gap is +36.2; by entry it is 78 / 11 (p = 1.4e-13). The rule
  written first also needed a mean gap of twice the larger range (38). It is missed by 1.8, so the written verdict
  is "not separated". **The size clause was then amended, after this read:** the nearest members of the two families
  must be apart by the larger range or more (here 41 and 20: 21 apart, against 19). Under the amended clause the
  pair is the family control. That is a pass after the fact, and we do not count it as a test. The sealed half of
  this set is the test of the amended rule; it is not reported in this document. (The blind recount of this version gives both
  readings: "not separated" by the clause as first written, "above" by the amended clause [E8.19].) The same pair
  read again on a second box, one day later, gives the same counts and the same two readings [E8.16].
- *The replies that ask first do not differ.* They are 78, 85, 80 and 89 for the shipped family, and 71, 103, 84
  and 106 for the KL-tools-3 family (by entry 49 / 42; p = 0.53). So the gap between the two maps is in the absence
  belief.
- *What the grafts change (post hoc).* With the checked classifier we read the three spent parts again, over all
  user lines. Against their base, the grafts lower the replies that notice the tool and ask first: by 10, 9, 11 and
  9 on the development half, by 20 on the first sealed half, and by 20, 16, 26 and 19 on the second sealed part.
  They do not lower the absence belief: -5, +5, +2 and +6; -7; and +4, 0, +8 and +7. So the cut of the grafts in
  rule-1 misses is mostly a move from "asks first" to "acts". It is not a removal of the habit. This is a
  description made after the results, and it tests nothing.

**Fits designed against the habit: the objective route closes at this dose (a negative result).** The grafts copy
fits that already exist. The next step changes what a fit is asked to keep. A fit rounds each projection to minimise
an error that the Hessian of its inputs weights; we changed only that Hessian, for the same group of 208 projections,
in three ways that the design wrote down with a predicted direction before any fit [E8.16]. The inputs were tapped on
142 public return-turn requests, so the private set of the read did not shape any fit. *E3-U* adds the second moment of
the change in the inputs between the updated and the old tool list ("protect the update signal"; predicted: fewer
absence-belief replies). *E3-R* lowers the weight of eight input directions that mark the absence-belief replies on
the tapped requests to 0.1 ("release those directions"; predicted: fewer). *E3-P0* adds the second moment of the
inputs at the return turn, toward the parent's states (predicted: more; one draw on the shipped base, as a sign
check). E3-U and E3-R each have four draws on the KL-tools-3 base, so each is a family that is read against the
KL-tools-3 family by the amended clause, and only if the family control holds on the same box. The read ran once,
with its scorer and its command committed before any row. It ran on a second rented box of the same card type and host
as the first, 34 cells with 0 error rows.

- *The control holds on this box, as a repeat, not a new test.* The KL-tools-3 family has 55, 45, 41 and 60
  absence-belief replies of 599 units, and the shipped family 20, 7, 14 and 15 (nearest members 21 apart, larger range
  19; by entry 78 / 11): "above". The second box gave the first box's replies (below), and the amended clause was
  written after those replies were seen, so this repeats the pass after the fact. The arm verdicts below do not rest
  on it: the families of the arms overlap their base family whatever the control says.
- *E3-U moves the habit the wrong way.* Its family has 98, 40, 96 and 64: it overlaps the base family ("inside the
  spread"), and its mean is 24.2 higher (by entry 29 / 74, p = 1.1e-5). The prediction does not hold.
- *E3-R lowers the habit, but not out of the spread, and the replies become questions.* Its family has 60, 13, 30 and
  6: a mean drop of 23.0 (by entry 64 / 36, p = 0.0066), with two draws at the shipped level and one at the top of the
  base family, so "inside the spread". The replies that ask first rise by 24.8 on average, and the turns without a call
  do not fall (-0.5 under rule 1, p = 0.76). So the replies move from "give up" to "ask", not to "act".
- *E3-P0 does not rise* above its sign line (24 against 33).

By the line written in the design, no arm steers the habit at this dose, and the follow-up arms are not run: the
route of changing the fit objective for this group closes here. One more fact came out of the second box. The eight
family files gave exactly the replies of the first box on 4,792 of 4,792 units (every field except the timings), on
the same host and card type one day apart. So on this machine the replay is deterministic, and the spread of a family
is the spread of the fit seeds, not run noise (a report; no line was written for it).

**The cost of the cheapest lever: stripped thinking on the earlier turns.** The template option that strips the
thinking of earlier turns lowers the misses at the return turn ("Serving levers", above). But the thinking can carry
plans and facts that a later turn needs. So we measured the option on the other turns. The plan and the words of the
reading were committed before any row [E8.8]. The set is the development half of the second private set, 300
entries. Each file ran every entry live twice: with the default template, and with the option on every call. The
scored turns are the turns before the function is held back. Each has a ground truth from the generator of the set:
the one function that the turn needs. A turn is OK if a call of that function decodes and no tool call of the turn
returns an error. (The plan's words name an execution error that the harness reports; the logs hold no such text, so
the study's scorer, written before any row, flags any tool reply with an error field. That rule is broader than the
plan's words. Under a literal reading of the words no turn is flagged, and the counts are 201 to 200 and 199 to 200;
the verdict is the same [E8.19].) There are 216 such turns. The words: "the lever is free on these turns" if the sign test by entry
has p >= 0.05 and the option loses 2 % of the turns or fewer.

- *The earlier turns.* The shipped file has 194 OK turns by default and 193 with the option (by entry 1 up, 2 down;
  p = 1). KL-tools-3 has 192 and 193 (1 up, 0 down). By the words written first, the lever is free on these turns,
  for both files.
- *The return turn, live.* For KL-tools-3 the misses fall from 76 to 30 of 300 under rule 1 (7 / 53; p = 7.7e-10),
  and from 93 to 51 under rule 2 (12 / 54; p = 1.7e-7). For the shipped file they go from 40 to 30 of 299 (13 / 23;
  p = 0.13) and from 63 to 53 (14 / 24; p = 0.14): a cut is not shown for the shipped file on this set.

The limits are those of the plan. These entries have one or two short earlier turns, each a task for one tool. The
test cannot show the cost on multi-step agent tasks with long state (AppWorld), in long sessions, on the quality of
free text, at long context, or on the 12 GB path that keeps a part of the window in system RAM. So the cost of this
lever reads: free on the earlier tool turns of the same conversations. A later paired test on AppWorld (the shipped
file, all 168 tasks of the standard split, two seeds) shows no cost at two seeds (seed 141: 150 against 140 of
168, p = 0.041; seed 142: 147 against 150, p = 0.66; pooled p = 0.35); it is not shown free, because seed 142 misses
the "free" line written first by one task. Without its earlier thinking the model generates 20 % to 27 % more tokens
[E14.1].

**Depth: the return turn at long context.** Every replay above is at short context (Section 6). A depth test asks
if the habit holds when the tool list is far from the turn. The plan and its lines were committed before any row
[E8.4]. The units are the 60 entries of the development half that have the benchmark's line, on both histories:
120 units. One user turn with generated neutral text (notes on weather and land, with no word that is a tool name)
and one short assistant turn go in front of the conversation. The tool list stays at the top, so at depth it is far
from the return turn. There are three depths: no filler (a median of 3,924 prompt tokens), about 30,000 tokens
(median 30,570) and about 118,000 tokens (median 118,190; the largest unit has 122,968). Four files ran in the
launcher's 262,144-token window. There is no correction for the number of tests.

- *The gap of the candidate map holds at each depth* (the line written first). KL-tools-3 against the shipped file
  under rule 1: 39 against 20 misses with no filler (20 / 4; p = 0.0015), 38 against 19 at 30,000 tokens (15 / 1;
  p = 5.2e-4), and 36 against 18 at 118,000 tokens (18 / 3; p = 0.0015). Under rule 2 the gap is +16, +15 and +16.
- *The shipped file and KL-tools-3 hold.* By words fixed before the run, a file "holds" if its count at 118,000
  tokens is within 6 units of its count with no filler, with p >= 0.05, under both rules. The shipped file misses
  20, 19 and 18 units at the three depths (rule 2: 26, 26 and 25). KL-tools-3 misses 39, 38 and 36 (rule 2: 42, 41
  and 41).
- *The second-fit file grows with depth.* It misses 27, 30 and 40 units (rule 2: 34, 36 and 45). At 118,000 tokens
  against no filler that is +13 (12 / 2; p = 0.013), and +11 under rule 2 (p = 0.039). That is "grows" by the words
  of the plan.
- *The graft "moves, not shown".* It misses 19, 26 and 25 units (rule 2: 24, 32 and 32).

So for the shipped file and for the candidate map, the rate of this habit at about 118,000 tokens is the rate at
short context, on these units and with this filler. One file of the four changes with depth. So "the rate holds at
depth" is a property of a file, not of the habit. The limits: one kind of filler, in one place; 120 units; 16 GB
cards with the whole window in VRAM, which is not the 12 GB path that keeps a part of the window in system RAM; and
no test at 245,000 tokens.

**A blind recount.** A separate agent recounted both studies of this section from the raw rows. Before its first
commit it read only the plans (for the rules) and the tools that wrote the rows (for the format). It did not read the
entries, the reports or any result file. Every count of a complete cell matches: the misses, the paired counts, the
differences and the p values [E7.14]. It also applied the plan's rule to the arms of Table H2, which gave the second
set of labels. The scripts of the evidence repository repeat the counts of Tables H1 to H3 from per-unit outcome
files. That recount covers the studies of version 1.3. A second blind recount, by a fresh agent with the same rules
of blindness, covers the eight studies of version 1.4 that ran before 11-28 (rows E8.1 to E8.13) [E8.19]. Every count
and every line verdict that both sides have is the same once the same rule is applied. It names five places that
differ by a rule, a unit or a grouping, and the text now states each: the scenario counts of the first-call confirm
use the rule of the lines (a cut reply counted against the claim; Inkling, below); one reply of the block-type read
is a grouping choice (117 or 118 of 120; Inkling, below); a unit count that this text gave as 600 is 599 (Families,
above); the scorer of the stripped-thinking cost uses a broader error rule than the plan's words (above); and the
first turn of that test is equal in both arms on 300 of 300 entries for the first reply, and on 300 and 298 for the
whole first turn (shipped file, KL-tools-3). It also notes two readings that depend on the rule, which the text
states too: the thinking cross-over's validity line passes at the actual number of scored states and would fail if
the replies cut at the limit were counted in (Inkling, below), and the family clause has a reading as first written
and an amended one (above). A third blind recount, by another fresh agent, covers the results of 11-28 (rows E8.14 to
E8.18 and E8.20: the tool rule on tau3-bench, the release guards, the dose arms, BFCL in BF16's setup, the terminal
tasks and the BF16 pair on tau3-bench) [E8.21]. Every count, paired table, p value and verdict is the same. It found
no error; it differs in method or reading in three places, none of which changes a word: the exact sign-flip p of
the BFCL comparison is 4.7e-4 against the random 5.6e-4 of the plan; one BF16 simulation is void by the letter of the
void rule because the servers went down 28 seconds after it ended (without it the pair is the same, -0.007
[-0.062, +0.048]); and the grouping of the five places above. It asked for six text changes, which this version makes
(the effort of the tau3 repair, the test build, the staged package, the repeat of the family control, the two missing
readings of the terminal tasks, and this paragraph). The BFCL plan held its own result when the recount ran, so that
part is not strictly blind.

![The return turn of BFCL miss_func on the 27B model: share of units with a miss, for pairs of cells on the same
requests. (a) Rule 1: no tool call. (b) Rule 2: the returned function is not called. Pairs: KL-tools-3 against the
shipped file on each history; BF16 against the shipped file on one 80 GB card in one setup; the shipped file with and
without the thinking of earlier turns (both histories); the two files under wording (c) (both histories). Numbers on
the bars are misses [E7.2, E7.4-E7.6].](figs/fig8-return-turn.png){width=100%}

**A second family: Inkling 2 Mini.** We asked two questions. Does a turn-type split find a class that holds a score
gap, as on the 27B model? If not, does it find any decision where the files differ?

*The turn split found no class that holds the gap (a negative result).* We classed every failed run of the recorded
AppWorld runs of the standard split (168 tasks, seeds 102-105; Figure 7a): the official weights (run as Unsloth's
UD-Q8_K_XL file, an exact copy of the release [E4.10]), the public 2-bit file (UD-Q2_K_XL) in its own build, and M2. The
line was written first: "one class" if the top class has half of the gap or more and the sign test by task has
p < 0.05; "no gap to split" under 10 task-runs. The official weights and M2 have no gap (592 and 596 of 672). For the two
pairs with a gap (30 and 26 task-runs), the top class holds 0.30 and 0.31 of it (p = 0.12 and 0.096): "diffuse"
[E7.10]. The unasked answer of Section 4.3 is rare here (18 to 26 failed runs for each arm) and does not differ by
arm. So the pattern of the 27B model, one class that holds the gap, did not repeat.

*A decision found after the fact.* The same read showed a decision that the totals hide. At the first call of a
task, the reply that the client receives is often one sentence ("I'll start by exploring the available apps.") with
no code block. The client answers "No code available to execute." and the run goes on. (This is what the client
receives. What the model samples there is more than the sentence: see "What the client does not see", below.) In the record, the first reply
has no code block in 227 of 672 runs for the official weights (33.8 %), in 254 of 670 for the public 2-bit file in its own
build (37.9 %), and in 50 of 672 for M2 (7.4 %) [E7.10]. This was not a line written first. So we ran a confirm.

*A pre-registered confirm on fresh tasks.* The first call has no model history: the request is the fixed agent prompt
and the task. So a replay of the built request is the whole state of that turn. The requests that our driver builds
equal the recorded first requests on 2,014 of 2,014 runs [E7.11]. The fresh set is the harder split (417 tasks), on
which no file had been read for this decision. The plan, with three lines, was committed before any call. M2 and the
public 2-bit file ran in one engine build and one setup on one 12 GB card, on the same 834 requests (seeds 102 and
103), with an output cap of 1,024 tokens. A reply that the cap cut counts against the claim in L1 and L2.

- **L1, the decision shows on fresh tasks:** the public 2-bit file's rate is 20 % or more. Result: 350 of 834
  (42.0 %). Pass.
- **L2, M2 is below it:** a sign test by task with p < 0.001, and a rate of half or less. Result: 95 of 834 (11.4 %)
  against 42.0 %, ratio 0.27; by task 223 / 22 (p = 4.8e-43); by scenario 105 / 5 of 139 (a cut reply counted
  against the claim, as in the lines). Pass.
- **L3, the replay repeats the record:** M2 on the standard split, seed 102, inside the 95 % interval of the record's
  rate ([6, 20] of 168). Result: 18 of 168. Pass. On our workstation the replay gives the record's reply text on 163
  of 168 tasks.

After the lines were scored, we added the official weights as a report row (an amendment written before its first
call): the same engine commit, the same 834 requests, a 16-bit K/V cache, on a rented 48 GB card, because the file
does not fit 12 GB [E7.11].

*Two more seeds.* Seeds 104 and 105 then ran for all three files, in the same setups. The amendment was committed
before their first row. It reads L1 and L2 again on the fresh pair of seeds, and it adds a line with the seed as the
unit [E8.1].

- **L1 and L2 on the fresh pair.** The public 2-bit file: 352 of 834 (42.2 %). M2: 85 of 834 (10.2 %), ratio 0.24; by
  task 228 / 20 (p = 7.0e-46). Both pass. On all four seeds, by the line rules: 702 of 1,668 (42.1 %; here a cut reply counts as code;
  by content 772, 46.3 %, as in the table below) and 180 of 1,668 (10.8 %; a cut reply counts as no code); by task
  306 / 17; by scenario 128 / 2 of 139 (the same rule for cut replies).
- **S, the seed as the unit:** M2 is below the public 2-bit file on each of the four seeds, and a paired t-test over
  the seeds has p < 0.05. Result: the differences are 27.3, 33.8, 27.8 and 36.2 points (t = 14.2; p = 7.6e-4). Pass.
  Four seeds are four clusters. An exact sign test over four seeds cannot go under p = 0.125, and the t-test assumes
  normal differences, which four values cannot check.

Table H3 gives the rates for each of the four seeds.

*Table H3. Inkling 2 Mini, the first call of an AppWorld task on the harder split: first replies with no code block,
of 417 for each seed (a cut reply is scored by its content). Seeds 102 and 103 are the confirm; seeds 104 and 105
ran later. The official weights ran as Unsloth's UD-Q8_K_XL file, an exact copy of the release; this model has no
BF16 release [E4.10, E7.11, E8.1].*

| Arm | Seed 102 | Seed 103 | Seed 104 | Seed 105 | All four seeds |
|--------------------------|-----------:|-----------:|-----------:|-----------:|------------------:|
| Official weights (run as UD-Q8_K_XL), 48 GB card | 261 (62.6 %) | 125 (30.0 %) | 152 (36.5 %) | 172 (41.2 %) | 710 of 1,668 (42.6 %) |
| Public 2-bit file (UD-Q2_K_XL), our engine, 12 GB card | 192 (46.0 %) | 184 (44.1 %) | 169 (40.5 %) | 227 (54.4 %) | 772 of 1,668 (46.3 %) |
| M2 (ours), 12 GB card | 64 (15.3 %) | 31 (7.4 %) | 37 (8.9 %) | 48 (11.5 %) | 180 of 1,668 (10.8 %) |

The public 2-bit file is near the rate of the official weights: 46.3 % against 42.6 %. With the seed as the unit the
two are not separated: the 2-bit file is higher on 3 of the 4 seeds, by a mean of 3.7 points (t-test p = 0.64). By
task it has the event a little more often (161 / 121, p = 0.020; a report). The parent's own range over the seeds is
wide: 30.0 % to 62.6 %. So a standard quant keeps this decision of its parent, as far as four seeds can show. M2
departs from its parent at this decision: it is below the official weights on each of the four seeds, by 22.5 to
47.2 points (t-test p = 0.0097; by task 298 / 18). Average KL does not show the departure, and it points the other
way: M2 has the lower KL of the two 12 GB files (Table 7).

![Inkling 2 Mini, the first call of an AppWorld task on the harder split: share of first replies with no code block,
for each seed and for all seeds, for the official weights (run as UD-Q8_K_XL, an exact copy of the release), the public 2-bit file and M2. The
calls of one seed share one random stream (Section 4.1) [E7.11].](figs/fig9-inkling-first-call.png){width=85%}

*Two controls.* The official weights ran with a 16-bit K/V cache, and M2 with its release K/V setting. M2 with a 16-bit K/V
cache gave 11 of 168 against 18 of 168 on the same requests (by task 6 / 13, p = 0.17). M2 with no reasoning budget
gave 18 of 168, with the same outcome on every task. So the K/V precision and the reasoning budget do not explain the
difference between the official weights and M2 [E7.11].

*A decision probe that did not locate the decision (a negative result).* We pre-filled the reply with the common
first sentence and read the next-token probabilities, with no sampling, for M2 and for the public 2-bit file (417
tasks each; the form was written before the probe ran). The template drops an empty thinking block, so the probe read
a state with no thinking, which a sampled reply at this effort never has. In that state both files go on to code: the
most probable next token is a line break on 417 of 417 tasks in both. M2 gives the end-of-turn token *more*
probability than the public file (median 0.120 against 0.046; higher on 417 of 417 tasks). That is the opposite of
the sampled rates [E7.12]. So this decision is not made at the token after the sentence in a state with no thinking.
It is not the choice of the sentence either, as the next probe shows.

*A cross-over of the thinking: the step after the thinking decides.* Every sampled reply has a thinking block first.
Does the thinking carry the difference between the two files, or the step after it? We took each file's own sampled
thinking from the confirm (1,668 states: the 834 requests, for two files). Then each file's weights wrote the reply
text once after each thinking, with the confirm's sampler. The plan and its lines were committed before any row
[E7.18].

*Table H3b. The cross-over: continuations with no code fence, of the scored states. A continuation that reached the
limit of 200 tokens is left out (7, 13, 78 and 91 states) [E7.18].*

| Weights that write the reply | After M2's thinking | After the public 2-bit file's thinking |
|------------------------------|--------------------:|--------------------:|
| M2 | 111 of 827 (13.4 %) | 77 of 821 (9.4 %) |
| Public 2-bit file | 395 of 756 (52.2 %) | 331 of 743 (44.5 %) |

The validity line holds: each file on its own thinking is inside the 95 % interval of its rate on the two seeds of
the confirm (11.4 % and 45.1 %). It holds at the actual number of scored states (111 of 827 and 331 of 743), as a
rate or as a count; the M2 rate is only 0.13 points inside. If the states cut at the 200-token limit were forced back
into the 834 as code or as no code, the line would fail, so the result depends on leaving them out, which the table
caption states [E8.19]. With the thinking fixed, the public file's weights give more replies with no code: +38.8 points after
M2's thinking (pairs 312 / 29) and +35.2 points after its own thinking (272 / 18). With the weights fixed, the
public file's thinking gives fewer such replies, not more: -4.0 points under M2's weights (49 / 85; p = 0.0024) and
-7.7 points under its own weights (104 / 165; p = 2.4e-4). By the lines written first, the step after the thinking
decides, and the thinking does not carry the difference.

*What the client does not see (found after the fact).* A token count in the cross-over showed that "one sentence and
no code" is what the client receives. It is not all that the model samples. In most replies with no code, the model
ends its text block after the sentence and then writes the action in a second block: bare code with no fence, or a
tool-call form. In the cross-over, 690 of the 726 continuations with no fence under the public file's weights hold
such code after the sentence, and 158 of the 188 under M2's weights. On the two seeds of the confirm, 373 of the public file's 376
replies with no code, and 87 of M2's 95, have more sampled tokens than the returned thinking and text hold (a median
of about 26 to 28 tokens) [E7.19]. The server's chat parser returns only the first text block, because the request
declares no tools. So the decision is a choice of channel: fenced code in the text block, as the agent prompt shows
it, against a second block that this server drops. The reading is post hoc, and the counts of "holds code" are
counts of patterns in the text. It is the lesson of Section 4.8 again: a choice outside the weights can look like a
property of the weights. The lines of the confirm stand as scored, because they count what the client receives. Two
later runs tested the reading: a read of the block types by token ids, and a serving-side test.

*The dropped block is shaped like a tool call (report only).* An amendment written before the run fixed a read by
token ids [E8.2]. Each file's weights wrote the first reply again after its own thinking, with the id of every
token, for a fixed sample of states: 111 and 120 with no code for M2 and for the public 2-bit file, and 60 with code
for each. The reply is cut into blocks at the end-of-message token. In the replies with no code, the text block ends
after the sentence. Then a block that is not text follows, in 94 of 111 replies (M2) and in 117 of 120 (public
file; 118 if one reply whose second block is tagged as thinking is counted too, as a blind recount did [E8.19]). Its common form is a new model header with no content tag, and the code as plain text (only this form: 81
and 88 replies). The other form is the model's own tool-call form: a header with a name and a JSON part (only this
form: 11 and 29 replies; the names are bash, write, shell, code and similar ones). A text block with nothing after
it is 17 of 111 for M2 and 2 of 120 for the public file. In the replies with code, the fence is in the first text
block (20 of 20 for each file) or, for most of the others, in a second text block (39 of 40 and 30 of 40), which the
parser joins to the first. So the habit is this: the model sends its first action as a tool call, mostly in a
malformed form, although the request declares no tools and the agent prompt asks for a fenced code block. The
server's parser has no rule for such a block in a request with no tools, and it drops the block with all that
follows.

*A serving-side test: the block given back (reading words written first).* If the server drops the action, a change
on the serving side can give it back, with no change of the weights. We tested that with a test proxy in front of
the release server. No release has this change [E8.3]. The proxy samples one reply and parses it twice. *Drop* is
what the server returns today. *Return* also gives each block that is not text back as a fenced code block: the
plain text of a header block, or the code argument of a named call. The plan fixed four parts and the words of the
reading before any row. "Removable on the serving side" needs: (a) 80 % or more of the no-code replies become code;
(a2) 80 % or more of that code runs; and (b) on full tasks, the dead first turns fall by 80 % or more, and the pass
count is not lower by more than 2 tasks.

- *The proxy repeats the server.* With the drop parse on seed 102, 178 of 417 first replies of the public 2-bit file
  have no code (42.7 %), and 62 of 417 for M2 (14.9 %). The confirm's counts on that seed are 192 and 64. Both proxy
  counts are inside the 95 % interval.
- *(a) Most of the no-code replies become code.* With the block given back, the first replies with no code fall to
  7 of 417 (1.7 %) for the public file and to 3 of 417 (0.7 %) for M2. Of the no-code replies, 171 of 178 (96.1 %)
  and 59 of 62 (95.2 %) become a code block.
- *(a2) Most of the returned code runs, but little of it shows output.* Each returned code ran in a fresh world of
  its task. It runs with no exception in 139 of 171 cases (81.3 %) for the public file and in 54 of 59 (91.5 %) for
  M2. Of the 32 failures of the public file, 16 are malformed JSON texts of a named call, and 16 are code that
  raises an error. A read after the fact showed that the plan's (a2) overstates what the client gets. A returned
  header block is a bare call with no print, so the agent's code runner shows nothing for it. The returned code
  shows output in 22 of the 171 returned blocks for the public file (13 %) and in 36 of 59 for M2 (61 %).
- *(b) On full tasks the dead turns go, and a pass gain is not shown.* Forty tasks of the harder split ran to the
  end in both modes, with the public 2-bit file. A dead turn is a reply that the client receives with no code. As
  served, there are 72 dead turns in 14 runs, the first reply is dead in 13 runs, and one run is dead on all of its
  50 calls. With the block given back, there are 4 dead turns in 2 runs, and no first reply is dead. The pass count
  is 29 of 40 as served and 26 of 40 with the block given back (paired by task: 1 up, 4 down; p = 0.375). The line
  allowed a pass count lower by 2 tasks. The study read the 5 discordant tasks after the fact. Of the 4 tasks that
  only the drop mode passed, 1 is linked to the change: a malformed bash call was given back as python, it gave two
  syntax errors, and the run used all 50 calls. Two failed later with no visible link to the first turn. One had the
  same first reply in both modes, so its difference is run-to-run noise. The one task that only the return mode
  passed is the run that was dead on all 50 calls as served.

Parts (a) and (a2) and the dead-turn part pass. The pass part fails its line by one task. So by the words written
before the run, the reading is "not shown as removable". In plain words: the dead turn is removed on the serving
side, with no weight change. A pass gain is not shown. The pass count is lower by 3 of 40, which is inside the paired
noise and outside the line. So the pass part was open after this test; a larger test follows. The limits: one
seed; 40 tasks; after the first call the two modes are different random runs; the proxy samples through another
endpoint than the chat endpoint, where the reasoning budget is not applied (the confirm never reached that budget
at the first call); the runs were on 24 GB cards with the Linux build of the same engine commit; the public 2-bit
file stands in for the official weights, which this test did not run; and a request that declares tools is
another condition (two paragraphs below).

*A larger test of the pass part, with a new return rule (lines written first; a first test of the rule).* After
the read above, an amendment fixed a new return rule, R2, and a test with power, before any of its rows [E8.12].
R2 gives a header block or a call named python back as a fenced python block, it prints the value of a bare last
expression, and it drops shell calls, other names and broken JSON as the server does today. The rule was written
after the first read, so this is its first test, not a confirmation. Only a task whose first reply has a block
that the server drops can differ at the first call, so a screen of the first call on two seeds listed those tasks:
339 of 834 for the public 2-bit file and 109 of 834 for M2. Each listed task ran to the end twice, as served (D)
and with R2, on one server, on 12 GB cards. Two lines, for each file: the pass count over all tasks is not lower
by more than 5 points (a one-sided 95 % bound, with the unlisted tasks taken as equal by construction), and the
dead first replies fall by 80 % or more. The test stopped early: a fault of the rented host ended it after 115
of the 339 pairs and 56 of the 109. The lists had a fixed random order, so the scored pairs are a random subset of
the listed tasks, and the stop rule written first uses every complete pair.

- *The public 2-bit file (115 pairs).* Dead first replies fall from 90 to 16 (82 % fewer), and the first turn
  shows output in 88 runs against 25. The pass count is 62 with R2 against 71 as served (only R2 passes 9, only
  D 18; p = 0.12). Over all tasks the bound of the loss is 6.2 points: the line of 5 points is not met.
- *M2 (56 pairs).* Dead first replies fall from 31 to 7 (77 % fewer): the line of 80 % is not met. The pass
  count is 38 with R2 against 41 (4 against 7; p = 0.55). Over all tasks the bound of the loss is 2.0 points: that
  line is met.

By the words written first, the reading is "not shown" for both files. In plain words: returning the hidden call
as code removes most dead first turns, but it does not raise task passes. The return arm passed fewer tasks in
both files. That difference is not significant, and it has the same sign as in the first full-task test (26
against 29 of 40). The limits: the host fault stopped the test early, so it has about a third of the planned
pairs of the public file and half of M2's; two seeds per file; the two runs of a pair are two sampled runs; the
proxy is a shim in front of the server, not the engine's own parser; one task family; and the public 2-bit file
stands in for the official weights.

*The cheapest lever is on the client side: one code tool declared, and its calls executed (reading words written
first).* Can a client get the first action back today, with no change of the server? An amendment written before the
rows fixed a test. The requests are the first calls of seed 102 again, 417 for each file, with one change: the
request declares one tool, named `python`, with one string argument for the code. The agent prompt is unchanged. The
server's own chat endpoint, template and tool-call parser are used; there is no proxy. All three files ran on one
box with one engine commit [E8.9]. The words of the reading: "declaring a code tool recovers the action on the
client side" if 5 % of the first replies or fewer are dead and 80 % or more of the code runs, for the official
weights and for M2.

- *The official weights.* With no tool declared, 261 of 417 first replies have no code (62.6 %). With the tool
  declared, none is dead. All 417 replies have a well-formed tool call, and none has a fenced block. The code of the
  call runs with no exception in 417 of 417 cases, and it shows output in 416.
- *M2.* With no tool, 64 of 417 (15.3 %). With the tool, none is dead: 349 replies have a tool call (83.7 %) and 68
  have a fenced block (16.3 %). The code of the call runs in 342 of 349 cases.
- *The public 2-bit file.* With no tool, 192 of 417 (46.0 %). With the tool, none is dead: 348 replies have a tool
  call (83.5 %) and 69 have a fenced block (16.5 %). The code of the call runs in 327 of 348 cases (94.0 %).
- No file has a malformed tool call, and no reply is cut at the cap.

By the words written first, declaring a code tool recovers the action on the client side. The workaround has two
parts, and it needs both: the client declares a code tool, and the client executes the tool calls. A client that
declares the tool and runs only fenced blocks gets nothing from the official weights: 0 of their 417 replies have a
fenced block. The unchanged AppWorld client is such a client. The limits: one seed; the first call only; no
full-task pass rate with the tool declared; these rows ran on 24 GB cards with the Linux build, and the counts with
no tool come from the confirm, which ran on other cards; and for about an hour a second client used M2's server by
an error of the lab (the server takes one request at a time, and 306 of the 327 replies of that second pass equal
the first pass).

*Are the native tool calls correct? A check with the tools declared (a rule written first; report only).* With no
tools declared, M2 sends its first action through the native tool channel far less often than the official
weights. AppWorld takes code blocks, so it cannot show whether M2 makes worse calls on that channel. A plan written
before any row fixed a check [E8.10]. The set is the four single-turn AST categories of BFCL v3 [BFCL]
(simple_python, multiple, parallel and parallel_multiple: 1,000 entries). Each request declares the tools of its
entry. The server's own template and tool-call parser are used, and the official AST checker scores each entry,
at BFCL's temperature of 0.001. The official weights, M2 and the public 2-bit file ran on one box with one engine
commit. The rule, for M2:
"M2 is clearly below the official weights on this channel" if its pooled accuracy is 3 points or more below
theirs and the paired sign test gives p < 0.01; if not, "no loss on the native tool channel shown".

- *Accuracy.* Each file passes 889 of the 1,000 entries (88.9 %). By category (the official weights first):
  373 and 368 of 400 (simple_python), 179 and 180 of 200 (multiple), 177 and 179 of 200 (parallel), 160 and 162
  of 200 (parallel_multiple).
- *Paired by entry.* 30 entries pass only for the official weights and 30 only for M2 (p = 1.0). The difference is
  +0.0 points, with a 95 % bootstrap interval of -1.5 to +1.5 points. No category is separated (p = 0.33 to 1.0).
- *The public 2-bit file (a report row; no line).* It passes 888 of 1,000 (88.8 %). Paired with the official
  weights: 25 entries pass only for them and 24 only for the 2-bit file (p = 1.0); -0.1 points, with an interval
  of -1.5 to +1.3 points.
- *The channel.* 989, 990 and 987 of the 1,000 replies hold tool calls (official weights, M2, public 2-bit file).
  The others are text with no call.

By the rule written first, no loss on the native tool channel is shown. In plain words: when no tools are
declared, M2 uses the native tool channel far less than the official weights; when tools are declared, its calls
are as correct as theirs on this set, and so are the calls of the public 2-bit file. So the first-call habit is a
choice of channel, not a loss of tool-call skill. The limits: one draw per entry at temperature 0.001;
single-turn calls only (no multi-turn or live sets); effort medium for every file; 24 GB cards with the
Linux build, not the 12 GB card of our users.

*Does the decision cost the task? Not in this client.* A habit read has two parts. Part 1: is the decision
different? Part 2: does it cost the task? We tested part 2 on the recorded full runs of the standard split, with the
reads and a rule written before the count (a post hoc check on existing runs; no line of the confirm depends on it)
[E7.13].

- *The raw split is a task effect.* Runs whose first reply has no code block pass less often than the other runs of
  the same arm: 83.7 % against 90.3 % (official weights), 79.1 % against 87.3 % (public 2-bit file in its own build), 86.0 %
  against 88.9 % (M2). But the tasks differ between the two groups: the decision shows more on harder tasks. This
  split is not a cost.
- *With the task held fixed, no cost is shown.* For each task that has both kinds of run on the seeds of one arm, we
  compared the pass rates of the two kinds. Over 273 arm-task units the runs with no code first pass 1.5 points
  *more* often (95 % bootstrap interval [-1.8, +4.7]; 33 units better, 18 worse, 222 equal; sign p = 0.049). The
  rule written before the count gives this case the label "a small cost", because its pooled p is under 0.05. The
  rule did not foresee the direction that came, so the label does not fit. The plain reading is: no task cost shown.
  A cost under about 2 points is not excluded.
- *The cost is about one call.* The run gives code at the next call in 89.0 %, 75.2 % and 96.0 % of the cases
  (official weights, public 2-bit file, M2), and uses about one call more (mean +0.68, +1.61 and +1.62).
- *The gap between the official weights and M2 is not at this decision.* M2 passes 4 runs more than the official
  weights (596 against 592). All 4 are in the 426 task-runs where both files give code first. In the 246 task-runs where one file
  or both give no code first, the two are level (205 and 205).

So on Inkling 2 Mini this habit is a *decision marker*. The method detects it, replays it and confirms it across
builds. It is not damage, and the lower rate of M2 is not a quality gain. What we state is this: M2 departs from its
parent at this decision, a standard 2-bit quant stays at the parent's rate, and the departure has no measured task
effect in this client. A client that ends the turn on a reply with no tool call would lose the turn; that case is
not measured.

The contrast with the 27B model is the point. There, the miss at the return turn *is* the scored failure of that
turn, and the unasked answer *is* the failed test of the run. Here, part 2 is null. It turns the older point of this
paper around: a change in behaviour can be large (43 % against 11 % of the first replies) and still be invisible in
the task total.

*Limits of the confirm.* (1) Four seeds are four clusters (Section 4.1). The official weights have a wide range
over the seeds (30.0 % to 62.6 %; seed 102 is far above the three others); the range is 40.5 % to 54.4 % for the
public 2-bit file and 7.4 % to 15.3 % for M2. The rows of two of the four seeds were known when the amendment for
the other two was written. (2) M2's rate is higher on the harder split (10.8 %) than in the record of the standard
split (7.4 %); on the one seed that both have, it is 15.3 % against 10.7 %. (3) The decision was found after the fact on
old transcripts, and then confirmed on fresh tasks with the lines written first. (4) The official weights ran on
another card class. Their replies are not token-identical to the record there (the same text on 21 of 168 tasks of the
standard split; the rate holds: 74 against 80 of 168), while the replay on our workstation is (163 of 168). The
parent's rate on the harder split is therefore from another card than the two 12 GB rows. (5) In the record the
public 2-bit file ran in its own build; in the confirm it ran in our engine and setup, so the confirm compares
weights in one setup. (6) Over the four seeds, the cap of 1,024 tokens cut 9, 70 and 11 replies (M2, public file,
official weights); the lines count them against the claim.

**A fourth habit, repaired outside the weights on tasks held out from drafting the rule: the early hand-over (27B,
tau3-bench, effort xhigh).** The one trial of tau3-bench (Section 6) showed a pattern in the telecom tasks: the agent often hands the
user to a person, after it never asked about the user's situation (for example that the user is abroad), or before it
guides the user through any step on the phone [E8.11]. Those reads were post hoc, and they used all 114 telecom tasks:
every held-out task below informed the discovery of the failure classes, but none informed the text of the rule. A
fix study then ran with its plan,
its split and its lines committed first [E8.14]. Every arm ran the release launcher v1.2.2 at reasoning effort xhigh (the arms with the rule: a test build of it that
only adds the note), on one
rented box of four 24 GB cards, on one day, with the benchmark's default user simulator, judge and agent scaffold.

- *The split, fixed before any new row.* A seed committed first split the 114 telecom tasks by task type into a
  development half (DEV, 58) and a held-out half (56), stratified, so the held-out tasks are of the same types. The rule was to be written on DEV only; at most four looks at DEV
  were allowed, and two were used.
- *The diagnosis on DEV.* At effort xhigh, 39 of the 58 DEV tasks pass. Each of the 19 failures ends in a hand-over. By
  two counting rules (keywords for the counts only, never in the rule), 15 are "the user is abroad and the agent never
  asked" (class A) and 7 are "a hand-over before any step on the user's side" (class B). A read of the class B cases
  shows the mechanism: the thinking plans a check that, in this task, is the user's tool ("So I'll call can_send_mms
  first"); that tool is not in the agent's list, and the call that comes out is the hand-over, with a summary such as
  "requires on-device diagnostics ... which are not available via agent tools". It is the absence belief of the
  return turn in another form: the agent acts on what it believes it lacks, not on the steps that it can take.
- *The rule, frozen before its first row.* Rule r1 has 141 words and three parts: (1) only the tools in the list can be
  called; a check or action that the instructions describe and that is not in the list is a step for the user: ask
  the user to do it and to report; (2) before a hand-over, try every allowed step, the user's steps included, and ask
  about the user's circumstances that could change the cause; (3) hand over only when the allowed steps are used up or
  the instructions require it. It names no domain, tool or task: it has no word of a list of the benchmark's own terms
  and no five-word sequence in common with the benchmark's 851 files (a checker with a planted negative test). The
  serving layer adds it to the first system message of each request that declares tools; a request without tools is
  forwarded byte for byte.
- *Development.* With the rule, DEV passes 54 of 58 (16 tasks up, 1 down against 39); the written line (2 or more
  above) is met, so the rule became the lever. This is a development number: DEV was used to write the rule.
- *The confirm on the held-out half (lines H1 and H2 written first; one read).* H1, the rule helps telecom: 50 against
  37 of 56 held-out tasks (15 up, 2 down; exact McNemar, one-sided p = 0.0012, two-sided 0.0023). Holds. H2, it does
  not hurt elsewhere (a margin of 5 tasks): airline and retail 137 against 138 of 164 (11 up, 12 down; two-sided
  p = 1.0). Holds. A second seed of the simulator on the held-out half: 53 against 35 (18 up, 0 down; one-sided
  p = 3.8e-6). Over the two seeds 103 against 72 of 112 task-runs; by task 26 tasks up and none down (one-sided sign
  test p = 1.5e-8). Each run of tau3-bench shares one simulator seed over all its tasks, as an AppWorld run shares one
  seed over all its task-runs (Section 4.1), so the tasks of one run are not independent draws. Both arms of a pair
  ran on the same seed, and the second seed repeats the result on a fresh one: in practice that covers the shared
  seed, although two seeds give no seed-level test.
- *The mechanism, counted on the held-out half after the freeze (seed one).* Without the rule 19 tasks fail: class A
  12, class B 7. With it 6 fail: class A 3, class B 0. So the rule removes the class it was written for and most of
  the other one, on held-out tasks of the same types, which the rule was not written on.
- *The cost, measured.* With a person who can act, the cost is time: about 1.3 times the wall time per held-out
  telecom task (129 against 100 seconds). With nobody who can act, the cost is tasks (the release guards, on another
  box, rules off against on at the default effort [E8.15]): BFCL v3 multi_turn_base 151 against 140 of 200 (3 up, 14
  down; p = 0.013), against a written line of 3; one reply asks the user for a username and a password, where the
  expected path is to act with the tools. On 1,000 single-turn BFCL entries 938 against 933 (inside its line of 1.5
  points); 4 of the 10 failed entries that we read ask the user for a value that the request leaves open. At the return
  turn of Section 4.10 the rule does not move the misses beyond noise (no call 67 against 70 of 398 units; absence
  belief 36 against 28, p = 0.33). An AppWorld agent of our kind sends no tools, so it gets the same prompts with the
  rule on or off (339 of 339 recorded requests byte-equal; a planted tool shows the rule in 339 of 339).
- *The release.* Release v1.2.3 ships the rule as an option that is off by default; its notes say to turn it on for an
  agent that talks to a person who can do steps, and to keep it off for an autonomous agent, with the BFCL number as
  the reason. With the option off, the release gives the earlier release's tokens (50 of 50 greedy prompts identical).
  A clean run of the v1.2.3 package as staged (its sha256 equal to the published asset's, checked after the run) with
  the option on, all 278 tasks, a new simulator seed, at effort xhigh (its label: "v1.2.3, effort xhigh, tool rules on
  (opt-in)"):
  245 of 278 = 0.881 (95 % interval 0.838 to 0.914); airline 40 of 50, retail 98 of 114, telecom 107 of 114. Its label
  must say that the rule was written on 58 of the 114 telecom tasks. One held-out task ended when one assistant turn
  sent 675 parallel tool calls (a runaway turn of the model, counted as a fail). Side by side, not paired (another
  seed and package): effort xhigh with no rule, 214 of 278; the earlier trial at medium effort, 203 of 278.
- *Against the parent.* BF16 ran the same tasks with the earlier release launcher at effort xhigh, with no rule and
  with every setting that can only favour it (a 16-bit K/V cache, no drafting, an exact head and read, an 80 GB card),
  paired by task with the run at effort xhigh and no rule, with words written first ("level with BF16" if the 95 %
  interval of the paired difference covers 0) [E8.20]. On all 278 tasks our file passes 214 and BF16 216 (29 tasks pass
  only for our file, 31 only for BF16; McNemar p = 0.90); the difference is -0.007, 95 % interval [-0.062, +0.048]. By
  domain: airline 43 against 39 (+0.080 [-0.045, +0.207]), retail 95 against 93 (+0.018 [-0.071, +0.106]), telecom 76
  against 84 (-0.070 [-0.153, +0.013]). Every interval covers 0, so the verdict is "level with BF16" in each domain and
  in total, in this setup. The setup differences can only favour BF16; the pair also crosses card types (RTX 4090
  against H100) and the time of day, a noise of unknown sign. One trial and one seed. Telecom has more rows: on the 56
  held-out telecom tasks, two seeds with no rule give our file 72 and BF16 86 of 112 (8 against 22, exact two-sided McNemar
  p = 0.016; by task over the two seeds, lower on 16 tasks, higher on 2) [E14.5]. So telecom without the rule is a lead that our file is BELOW BF16, not
  level; the rule brings both to 103 and 104. BF16's own repeat of one seed changed 16 of 56 outcomes, and the pair
  crosses cards: we give no size.
- *The rule on the parent: origin, amplification, repair (11-29).* BF16 then ran the same 56 held-out tasks on both
  seeds with the rule off and on, matched to the Kintsugi arms by task and seed, with the words of the reading
  committed before any row [E10.4]. BF16's own gain is significant: 86 to 104 of 112 (on only 21, off only 3;
  one-sided p = 0.00014). The gain of our file is larger: 72 to 103 (33 / 2; one-sided p = 1.8e-8). The interaction (our
  gain minus BF16's, per task and seed) is +0.116, 95 % cluster bootstrap over tasks [+0.045, +0.188] (permutation
  p = 0.0064). By the words written first the verdict is "not separated" (the habit is not separated from the parent's,
  because BF16's own gain is significant): the rule helps both, and its gain is larger on our file. A description, not a line: over all 112 task-runs, hand-overs before any step on the user's side are 9
  for BF16 and 27 for our file with the rule off (about three times as common in our runs), and 8 and 5 with the rule;
  counted on the failed task-runs only, they are 4 and 20, and 3 and 0. So the habit is the parent's, it is about three
  times as common in our runs (descriptive), and the rule removes most of it in our file. It is not a habit of
  quantization alone. We do not compare the two end scores as a pair: they come from two setups, and the gap between
  them (one task) is under the run-to-run noise of one arm. The limits: the two arms of the pair crossed card types (RTX 4090 against H100) and days; the run-to-run noise
  is large (BF16 with the rule off on seed 300 scored 39 on 11-28 and 43 on 11-29; 16 of 56 tasks changed outcome); and
  the rule was written from our file's development transcripts, which may favour our file.

The limits: one benchmark, one scaffold, one user simulator, one box and one day; the comparison of the confirm is one
setup (both arms on the same box and seed); the arms of the BF16 pair cross card types. The rule was found and tested on
this benchmark only: other agent harnesses, coding agents, the 262,144-token window and the Windows launcher are not
tested with it. It does not remove a habit of the weights; it changes what the model is told, and the model's own
decision then changes. It is the first habit of this paper with a repair that is confirmed on held-out tasks, and its
trade is measured where it costs.

**From a habit to a lever.** A diagnosis is useful when it names the cheapest change that moves the habit. The
levers have an order of cost. The prompt is the cheapest: a wording, a template option or a declared tool, tested on
the frozen call in minutes. The serving stack is next: a parser, a cap or an effort setting, with no new file. The weights are the
slow lever: a new fit or a new map needs GPU time, a noise floor from seed twins, and a sealed test. Table H5 is the
habit card of this paper. It has one row for each habit, with the cheapest lever on record, what the lever buys and
what it costs. Every cell is a result of this paper. A cost that we did not measure is written as "not measured" or
"open".

*Table H5. The habit card: where each habit shows, the cheapest lever on record, what the lever buys, and what it
costs. The last row is the slow lever for the return-turn habit. Only the lever of the early hand-over is in a
release, as an option that is off by default, and no row says that a habit is gone [E6.9, E7.5, E7.6, E7.15, E7.16,
E8.2-E8.10, E8.12, E8.14-E8.16].*

| Habit | Where it shows | Cheapest lever on record | What the lever buys | What it costs | Ref. |
|-----------|---------------|-----------------|------------------------|----------------------|--------|
| Returned tool not called (27B) | BFCL return turn: the model says that the tool is absent. The shipped file's rate holds to about 118,000 tokens | Prompt: (i) strip the thinking of earlier turns (a template option); (ii) a user line that asks for the last request again | (i) Shipped file: 62 % fewer misses under rule 1, 40 % fewer under rule 2 (27 against 71; 72 against 120). (ii) 5 misses against 71 under rule 1 | (i) Per model: free on earlier tool turns for this model (216 turns); on AppWorld no cost is shown at two seeds (pooled p = 0.35), not shown free. For Inkling 2 Mini, users report worse results without the earlier thinking (not measured by us); test it per model before use. (ii) The wording is the client's choice | [E7.5, E7.6, E8.4, E8.8, E14.1] |
| Unasked answer (27B) | Last call of an AppWorld action task, temperature 1.0 | Serving: reasoning effort xhigh | 70 targeted tasks: 3 unasked answers against 13 at medium (p = 0.013) | 1.7 times the minutes per task; 4 runs end at a full window (medium: 1), 3 give up (medium: 0); "pass or unasked only" level (56, 56) | [E6.9] |
| First action sent as a tool call that the server drops (Inkling 2 Mini) | First call of an AppWorld task: the client receives one sentence and no code | (i) Client: declare one code tool AND execute the tool calls. (ii) Serving: the dropped block given back as code (a test proxy; in no release) | (i) Dead first replies of 417: 261 to 0 (official weights), 64 to 0 (M2), 192 to 0 (public 2-bit file); the code runs in 417 of 417, 342 of 349 and 327 of 348. (ii) No code: 42.7 % to 1.7 %, 14.9 % to 0.7 %; the returned code runs with no exception (81 %, 92 %) and shows output in 13 % and 61 % of the blocks; 40 full tasks: dead turns 72 to 4 | (i) A client change; with fenced blocks only, 0 of 417 from the official weights; full-task pass rate not measured; BFCL with tools: M2's calls pass 889 of 1,000, as the official weights' do. (ii) A server change; pass rate: not shown; fewer passes in two tests (not significant) | [E8.2, E8.3, E8.9, E8.10, E8.12] |
| Early hand-over (27B) | tau3-bench telecom: a hand-over to a person before a user-side step | Prompt: a 141-word general rule for requests with tools (v1.2.3, off by default) | Effort xhigh (at medium not measured): held-out half 37 to 50 of 56 (one-sided p = 0.0012); second seed 35 to 53 | With nobody who can act (medium effort): BFCL multi_turn_base 151 to 140 of 200; 1.3 times the time per task | [E8.14, E8.15] |
| Returned tool not called (27B): the weights | The same turn | Weights (slow): our fits of the attention and linear-attention kinds, grafted into the second-fit file | Fewer misses than its base, of 230 units, rule 1: 16 to 23 (development half, four draws), 24 (first sealed half), 21 to 27 (second sealed part); post hoc, in the replies that ask first. Fits designed against the habit: no change out of the spread | Not confirmed: the control failed on both sealed reads; no lead over the shipped file beyond the twin noise (8, 11); more misses when the user names the function. About 17 GPU minutes per fit | [E7.15, E7.16, E8.5-E8.7, E8.16] |

Three things follow from the card. First, each of the four habits has a lever outside the weights, and the frozen
call or a split of the tasks finds it at a cost of minutes to hours; the weights have no lever on record. Second, no
cost cell is closed: each is not zero, or open, or measured on one kind of turn only; the one lever that went into a
release has its cost measured where it costs, and that cost decided its default. Third, a
lever outside the weights changes what a comparison of weights measures. With the thinking stripped, the gap between
the shipped file and KL-tools-3 is +12 under rule 1 and is not shown under rule 2. With the block given back, the
first replies with no code are 0.7 % for M2 and 1.7 % for the public file, against 14.9 % and 42.7 %. So a habit
count is a count of weights in one serving stack, and a habit card must name the stack. For the return-turn habit,
effort xhigh was measured on KL-tools-3 only (67 misses against 106).

**What this section shows, and what it does not.** Table H4 puts the three habits of the parent comparison side by
side; the early hand-over has no habit count for BF16 (its pass rate on tau3-bench is level with ours, above).

*Table H4. Three decision-point habits. Rates for the full-precision weights (Section 2), a standard quant and our build
[E6.4, E7.4, E7.11, E7.13, E8.1].*

| Habit | Model, turn | Full-precision weights | Standard quant | Our build | Does it cost the task? |
|--------------|------------------------|----------------|--------------|--------------|------------------|
| Unasked answer (Section 4.3) | 27B, the last call of an AppWorld action task, temperature 1.0 | BF16: 258 of 1,668 runs | not run | shipped: 112 of 1,668 | yes: it is the failed test of the run |
| Returned tool not called | 27B, the BFCL return turn, temperature 0.001, one setup | BF16: 61 of 200 | not run | shipped: 36 of 200 | yes: it is the scored failure of the turn |
| First reply with no code, as the client receives it | Inkling 2 Mini, the first call of an AppWorld task, temperature 1.0 | official weights: 710 of 1,668 | public 2-bit file: 772 of 1,668 | M2: 180 of 1,668 | none shown in this client; about one call |

On two model families, a build of ours differs from its parent at one decision: it shows the parent's habit less
often. **Neither build was made to do that.** The shipped 27B map is the published L0xRE-V2 allocation with our fits, and our own candidate
maps are at BF16's rate at the return turn. M2 was chosen on KL. So these are observations of what our builds do, not
results of a repair. The steps that this paper supports are: detect a habit that a total hides; freeze it and replay
it for the cost of minutes; test levers and controls on the frozen turn; and, on the public entries only and with the limits
above, point at the tensors that carry a difference between two files. **The missing step is a map built to remove a habit, and then
confirmed on held-out turns.** We have not done it. The hunt for such a map on the 27B model ended at its own stop
line (part 1 of the locate step). The result of part 2 is suggestive only: on the development half of a private set
the gap between the two files is not shown, and one of its four leads shows again. Seed twins put the noise of one
fit at 8 to 11 misses of 230 units. A graft that we chose on the development half is not confirmed: the control
failed on both sealed reads. With four fit draws for each file, the gap of the candidate map shows in the replies
that say the tool is absent; the size clause written first missed by 1.8, it was amended after the read, and its
test, a sealed half, is not reported in this document. Fits designed against that belief, read against that family control, did
not move it: one raised it, and one moved its replies to questions, so the route of the fit objective closes at the
dose that we tried. What version 1.4 adds to the diagnosis is the lever (Table H5): for each habit, a change in the
prompt or in the serving stack that moves it, with its cost stated or marked as open. Three habits move at the
decision point outside the weights. One repair is confirmed on tasks held out from drafting it; two have supporting
evidence, and we name them so: the returned tool on 300 fresh entries of the
private set, live, for the candidate map (76 to 30 misses; a report, and for the shipped file a cut is not shown there,
40 to 30) [E8.8]; the dropped first action on 417 tasks, by reading words written first (dead first replies to 0 for
all three files) [E8.9]; and, confirmed on held-out tasks of the same types at effort xhigh, the early hand-over on the task score of a held-out half
and a second seed, by lines written first, with its trade measured where nobody can act [E8.14, E8.15]. **So the claim of this version is this: repair at the decision point is shown outside
the weights; repair inside the weights is open, and the first designed attempt is a negative result.**

### 4.11 An independent test of the 27B build, and the serving defect that it found

Every result above is ours. Another lab tested the public Kintsugi-27B files on its own machines, with our engine
built from the public source. Its report is not quoted in this version, pending the lab's permission. One finding of
that test is public, as the release notes of Kintsugi-27B v1.2.2 and our credits state it: with the DFlash drafter on
and 10 requests on one server, 17 of 1,164 answers broke (a thought turned into text that has nothing to do with the
task, and often the turn ended with no answer); with one request on a server, or with the drafter off, 0 of 1,164
[E9.4]. The launcher's default is one request at a time.

This is a fault outside the weights, as in Section 4.8: a serving choice changes the answers. It is also the logic
of the habit card (Table H5). Name the serving stack of a count before you read the count as a property of the
weights; the cheapest lever here is a serving setting (one request on a server, or the drafter off).

**Our reproduction and the fix.** We read the engine code and found the cause [E8.13]. When three or more
requests share one server and a drafter is on, the engine can move the recurrent state of a request that is not
in the current batch to another cell. It moved the live state of that cell, but not the saved copies that a
rollback of rejected drafts reads. A later rollback then read the old state of another request. A new engine test
moves such a cell and then rolls back. It fails on release v1.2.1 and passes on the fix, on the CPU and on RTX
4070, RTX A40 and RTX 4090 cards. The fix moves the saved copies with the cell. It shipped on 2026-11-27 in
[Kintsugi-27B v1.2.2](https://github.com/professorpalmer/Kintsugi-27B/releases/tag/v1.2.2) (engine commit 726bcfb15). With one request per server, v1.2.2 gives the same
tokens as v1.2.1 on 50 of 50 prompts, at the same speed. At the lab's setting (10 requests per server, the DFlash
drafter on), a smoke run of v1.2.2 had 0 corrupted answers of 148. On v1.2.1 we found 0 of 400 at 4 requests and
1 of 131 at 10 requests; we stopped that arm early. So we did not reproduce the lab's rate end to end, and we
will ask the lab to run its test again on v1.2.2. The engine test shows the mechanism; it is not a rate. An audit of our own
records found that 0 of 22 of our run families had both conditions: every server of ours with a drafter on took
one request at a time. So no published number of ours changes. The same code is in upstream llama.cpp.

## 5. Negative results (repairs measured and rejected)

All lines below were written before the run. Rejected items stay in the record. The hypotheses of Sections 4.2 and
4.4 that failed are in Table 10.

*Table 9. Repairs that we measured and rejected.*

| Repair | Idea | Measured | Decision | Ref. |
|---|---|---|---|---|
| M2 with a 4-bit head | Q4_0 output head, saves 232 MB | +6.9 % KL vs M2 (diff +0.0021 [+0.0019, +0.0024]) | option note only | [E2.8] |
| Copy-aware map | bits to layers that help copy rows | +10.3 % KL on scored rows; copy rows only -2.4 % | not shipped | [E2.9] |
| Borrowed allocation | the byte allocation of the old LookAtMyQuant file on our fits | +43 % KL (multilingual +153 %) | not shipped | [E2.10] |
| Exact attention / exact experts | fix copy rows with precision | attention BF16 or F16: no gain; all downs exact: -2.6 %; all gate/ups exact: -13 % (far over budget) | no lever | [E2.11] |
| Drafting on the MoE | block drafter + a draft-only head copy | +7.9 % decode at 4k, pooled over 4 runs, against a +8 % line (one run pair: +8.6 %, not quoted) | next version | [E2.12] |
| Drafting at long context (MoE) | the same drafter past 100k | line +20 % at 117k and 245k; 117k 18.2-20.0 vs 32.3 tok/s (the drafter's memory pushes K/V to the host); 245k 8.5-9.3 vs 8.6 | not shipped | [E2.21] |
| Sparse attention past 200k (27B) | read V only for high-weight rows of the host tail | speed 1.31x at 245k and full recall (24/24 + 20/20), but 0.55x on copy-heavy text (line 0.95x) | not shipped | [E2.20] |
| Five task-guided 27B maps | bits by measured task damage | each failed one line; best missed one document | start map stays | [E1.13] |
| Agent-trace probe | NLL of fixed agent actions | could not see a known loser | probe dropped | [E1.14] |

Sparse attention shows why one task gate is not enough even for a runtime setting: it passed the speed line and both recall
lines, and lost on the third line, copy-heavy text. The likely cause (not yet profiled) is that drafting makes each
step verify about 27 rows there, not the 5 rows the kernel was built for [E2.20].

The borrowed allocation shows why copying an allocation across codecs fails: the third-party file stores cheap rows of the head and
embedding as 2-3 bit trellis codes, while the ggml types available to us at that size are much coarser, so the same
byte split costs far more [E2.10].

## 6. Limitations

- **One benchmark, one sampler chain, and the temperature.** The lead over BF16 and the map ordering of Section 4.4
  are from AppWorld test_challenge at temperature 1.0, with top-k 20, top-p 0.95 and min-p 0.05. On the standard
  split the same files are level. At temperature 0 the lead over BF16 is +11 [-5, +28] of 417, and one greedy run
  cannot show whether it is smaller than the lead at 1.0 [E5.18, E6.1]. Three maps of Section 4.4 have one
  temperature-0 run each [E6.7]. The temperature-0 control is one run of 417 tasks for each arm. A second agent
  benchmark (BFCL v3 multi-turn) is used for the screen of the held candidate [E6.14] and for the return-turn study
  of Section 4.10.
- **Few seeds.** Most comparisons on the harder split have two seeds. The seed-level p uses a design effect that is a
  mean over arm pairs with a wide range, so it is approximate; a strict test across two seeds has almost no power.
  Three effects sit in one seed and are marked in the text: the losses of the uniform and the HAWQ-style maps (seed
  107), and the gain of M2 over the official Inkling weights on the harder split (seed 113) [E5.1, E5.13, E5.23].
- **Teacher-forced instruments cannot see free-generation behaviour.** KL, the recall margins and the held-out recall
  test (B1) score tokens that we force. They cannot see what a model does when it writes freely. Two observations
  show it. (a) On the 24 needle questions at 245k, in free generation, the shipped file thinks for 197-209
  characters on every item. KL-tools does the same on 23 items (207-211). On one item it thinks for 1,184
  characters: it lists all 24 codes and then gives the correct answer. The text is the same on two operating
  systems, with or without drafting, and in any question order, so it is in the weights [E5.26]. In free
  generation BF16 is short too: 199-232 characters on every item, 221 on that item, no other code named, all 24
  answers correct [E5.30]. KL, the margins and B1 did not see the difference: KL-tools has lower KL than the shipped
  file, full recall counts and no held-out margin loss. (b) An independent port of Inkling 2 Mini
  to another runtime reported a 2-bit map that failed a 245k needle by a copy loop in free generation, while the
  teacher-forced margin of that item was not low [E5.27]. That report is not our run.
- **A line on a single item is fragile.** We wrote a line before the free-generation run: no item with more than
  1,000 characters of thinking. KL-tools missed it by one item. Three results make this line a poor instrument, and
  we report them as findings about the instrument. First, when one group of KL-tools went back to the shipped bits
  (the attention projections, or the output projections, of the linear-attention layers), the long thinking on that
  item went away, and 3 *other* items of the 24 got it; every answer stayed correct [E5.26]. So a map tuned until the
  one item passes moves the event; we tuned no map. Second, the limit is not a validated threshold: the independent
  port reported that the official Inkling weights exceed 1,000 characters on 3 of 20 held-out items [E5.27]. Third,
  and most important, the line misread the event. We forced the three replies to that item (the shipped file's, the
  KL-tools reply and BF16's own) through BF16 and read BF16's probability of each token [E5.31]. Both quantized files
  leave BF16's path at the same two early tokens, before any code is written: token 22 ("it" where BF16 prefers
  "this"; BF16 gap 1.41 nats) and token 34, where both start a list on a new line and BF16 prefers to quote the line
  inline (gap 2.95). After that shared list prefix, BF16 itself prefers to list the codes: at token 43 it puts 0.94
  of its probability on the first code of the list (the KL-tools token) and gives the vault 9 code, which the shipped
  file writes, a log probability of -2.75 (gap 2.68 nats). On the whole 1,184-character KL-tools reply, BF16's top
  token equals the forced token on 478 of 480 tokens. BF16 is short in free generation only because it never takes
  the list form. So the long reply is not a further departure of KL-tools from the reference; on this prefix the
  shipped file's short answer is itself a departure (at token 43). The two early departures are damage that both
  files share; they are not damage in the new map. The length fact stays true; the reading that the length showed
  damage in the new map does not. This is the thesis of the paper in a small case: a line on an output
  statistic (here, length) misread a departure that both files share, and only a reading against the reference at
  each token separated the two. The decision stays: the shipped build keeps the published allocation, because
  KL-tools failed a line written before the run and we do not ship a miss, not because damage was shown. Limits: BF16
  ran with a 16-bit K/V cache, an exact head and no drafting (KL-tools gives the same text with and without
  drafting); the forced reading is one item and one run.
- **Two meanings of "fragile".** For teacher-forced items we call an item fragile when the *shipped map's* own
  minimum margin on it is below 1 nat (the code-copy item of Table 3: 0.43, and 0.26 in the graded probe). A second
  definition asks if the *reference weights* have a small gap between their two best tokens at the place where two
  maps go different ways. For the free-generation item above it is measured: the place where the two files go
  different ways is clear in BF16 (gap 2.68 nats), and the earlier shared departures are clear too (1.41 and 2.95)
  [E5.31]. Verdicts on fragile teacher-forced items in this paper use the first definition.
- **The limits of the mechanism.** Section 4.3 puts the lead over BF16 and the map order at one decision, the
  unasked answer at the end of an action task. Its classes were added after the first reading (post hoc); the maps
  have two seeds; the counts have no p value, because the task-runs of a seed are one cluster; and "pass + unasked
  only" is not a score. We do not know why a map changes the rate of the habit: no single group of layers explains
  why the lower-KL maps give more unasked answers. The xhigh result is one seed on a selected set in a later
  launcher. The sharpness and token-class tests use golden-set text, not AppWorld traffic, and drafting exactness is
  from code reading [E5.7, E5.8, E5.16, E6.4, E6.9]. One benchmark and one prompt show the habit; on another
  prompt its rate can differ.
- **Decision-point habits: what the word covers.** "Habit" means what these benchmarks punish or count. It is not
  a general statement of quality. A habit read has two parts: is the decision different, and does it cost the task.
  On the 27B model the miss is the scored failure of the turn. On Inkling 2 Mini the second part is null: the
  first-call decision is a marker of a departure from the parent, not damage, and its lower rate in our build is not
  a quality gain (Section 4.10) [E7.13].
- **No build was made to remove a habit, and the first designed fits did not.** The shipped 27B map is the published
  allocation, and M2 was chosen on KL. That our builds show a parent habit less often is an observation. The repair
  step of Section 4.10 is open inside the weights: a first graft, chosen after a look, was not confirmed on held-out
  turns, and fits with a Hessian designed against the absence belief did not move it out of the spread of their base
  family (one raised it) [E8.16]. That read has one dose, one group of 208 projections, one development set and four
  draws for each arm; other groups, doses or objectives are not tested. The repair that is shown is outside the
  weights (the early hand-over, Section 4.10); it was confirmed on one benchmark.
- **The return turn (27B).** The turn was found after the fact, as 1 of about 10 turn classes of one benchmark; the
  replay is its confirmation [E7.1, E7.2]. Under the plan's miss rule the gap of the candidate map is on one of the
  two histories and on both together, not on each ("mixed"). Rule 2 was added after the first results and is
  exploratory. The counts of what the misses say are counts of fixed phrases; a second phrase list moves them by up
  to 6 [E7.3]. The levers (wording, stripped thinking, effort, sampler) were measured at this turn only; none is a
  product change. What stripped thinking costs elsewhere: on AppWorld no cost is shown at two seeds (seed 141: 150
  against 140 of 168, p = 0.041; seed 142: 147 against 150, p = 0.66; pooled p = 0.35); it is not shown free [E14.1].
- **The parent check is narrow.** BF16 misses the returned tool more often than the shipped file on one history, on
  one card, in one setup, at temperature 0.001 [E7.4]. The benchmark's own BF16 arm ran in another setup (engine
  build, K/V type, card); we then ran the shipped file in that exact setup, and on the 800 entries it is "above BF16
  in the same setup" (507 against 461), with a setup effect that is not shown (+2 against the release setup, p = 0.91)
  [E8.17]. That is one draw per entry, one setup and one temperature (0.001, the benchmark's default); the BF16 arm was
  not run again. The second history has no complete BF16 cell. The AppWorld lead over BF16 is at temperature
  1.0; at temperature 0 it is not shown (Section 4.2). On tau3-bench our file at effort xhigh with no rule is
  level with BF16 on all 278 tasks (214 against 216; -0.007 [-0.062, +0.048]), with setup differences that favour
  BF16 [E8.20]; on held-out telecom tasks with no rule, two more seeds put it below BF16 (72 against 86 of 112,
  8 against 22, exact two-sided McNemar p = 0.016; cross-card) [E14.5]. We make no statement about BF16 without the benchmark, the setup and
  the temperature.
- **The locate step is suggestive only, and a private set gives a mixed answer.** On the development half of a
  fresh private set of our own, the control gap of the candidate map shows, and the gap between the two same-map
  files does not: +12 misses of 230 units (p = 0.15; rule 2: p = 0.11). The set could show a gap of the public size
  only at the edge, so this reads "not shown", not "absent". By the plan's rule the lines on the fit copies and on
  the graft arms were then not read. As a report, one of the four public leads shows again (the copy of the
  attention and linear-attention fits) and three do not; and one graft arm, chosen after the look, is below both
  files. These two leads sit mostly under one of the set's two vague user lines [E7.15]. On the sealed half, in one
  read, the control did not reach its line, so the graft's lines were not read. As a report, the graft misses less
  often than its own base there and is not below the shipped file: no repair is confirmed [E7.16]. On the
  public entries, the fit result of Section 4.10 holds under rule 1 and, over both histories,
  under rule 2, but not under rule 2 on the plan's history, and its half splits do not hold under rule 2. Its labels
  differ between the amendment's rule and the plan's rule. It was tested on the public entries that gave the lead,
  with a reference gap of 47 entries up and 25 down, and with six primary and six secondary tests without a
  correction [E7.9]. A habit is located in one model family only, and only on the public entries. On Inkling 2 Mini the decision is detected and
  confirmed. A cross-over places it at the step after the thinking, and no group of weights is located [E7.12,
  E7.18]. Seed twins on the development half show that a new seed of the fits of one group moves a file's count by
  up to 8 misses of 230 units under rule 1 and 11 under rule 2; the fit results above were read without this floor
  [E8.5]. On a second sealed part, in one read, the control failed again (+2, p = 0.69), so the line on the grafts
  was not read. As a report, four grafts miss less often than their base there, and more often when the user names
  the function [E8.6]. The control of these reads is one fit of the candidate map against one fit of the shipped
  file: a one-fit gap is not a stable control at this set size. With four fit draws for each file on a larger
  development set, two written size clauses failed the gap of the candidate map: "inside the twin spread" on the
  rule-1 and rule-2 counts, and "not separated" by 1.8 on the absence-belief count, where the families do not
  overlap (by entry 78 / 11). The second clause was amended after the read. So this family control is a pass after
  the fact; its test, the sealed half of that set, is not reported in this document. The absence-belief count comes from a text classifier that two
  LLM readers checked; no person read the samples. The reading that the grafts move replies from "asks first" to
  "acts" is post hoc [E8.7]. Every comparison of two maps in Tables H1 and H2 has one fit for each map.
- **What the first-call decision is.** The confirm counts what the client receives. A read by token ids shows that
  in most replies with no code the model writes its action in a second block, shaped like a tool call, which this
  server drops because the request declares no tools [E7.19, E8.2]. So the decision is a choice of channel. A test
  proxy that gives the block back cuts the dead turns on 40 full tasks from 72 to 4, with no weight change. The pass
  count is 26 against 29 of 40: a pass gain is not shown. Most of the returned code runs, but for the public file
  only 13 % of the returned blocks show output, because a bare call prints nothing. The test has one seed, one file
  and 40 tasks, and its proxy is in no release [E8.3]. A larger test with a new return rule did not show its lines:
  the return arm passed fewer tasks in both files (not significant). A host fault stopped it after a random subset
  of its pairs (115 of 339 and 56 of 109) [E8.12]. With one code tool declared in the
  request, no first reply is dead for any of the three files, if the client executes the tool calls; a client that
  runs only fenced blocks gets nothing from the official weights. That read has one seed and the first call only:
  no full-task pass rate with the tool declared is measured [E8.9]. With the tools declared, M2's native calls pass
  as often as the official weights' on 1,000 single-turn BFCL entries (889 and 889; the public 2-bit file 888).
  That check has one draw per entry and no multi-turn or live set [E8.10].
- **The Inkling confirm.** Four seeds are four clusters. The official weights range from 30.0 % to 62.6 % over the
  seeds, and two of the four seeds were known when the amendment for the other two was written [E8.1]. M2's rate is higher on the harder split than in the record of the standard split. The
  decision was found after the fact on old transcripts and then confirmed on fresh tasks with the lines written
  first. The parent is the official weights (this model has no BF16 release); they ran on another card class, where their
  replies are not token-identical to the record (21 of 168), while the replay on our workstation is (163 of 168)
  [E7.11]. The task-cost check is post hoc and observational, on the standard split, in one client that asks again
  after a reply with no code; a cost under about 2 points is not excluded, and a client that ends the turn is not
  measured [E7.13].
- **Context length.** The habit replays on the public entries are at short context. The return-turn units have
  3,111 to 48,571 prompt tokens, with a median of 5,742; 3 of the 398 units are above 16,384 tokens. The units of the
  private set's development half have 1,718 to 13,123 prompt tokens, with a median of 4,119. The first-call requests
  of Inkling 2 Mini have 3,969 to 4,153 prompt tokens, with a median of about 4,000 [E7.17]. One depth test exists,
  for the return turn. On 120 units of the development half, with neutral text in front of the conversation, the
  shipped file and the candidate map hold their rates to about 118,000 prompt tokens, and the misses of the
  second-fit file grow [E8.4]. The test has one kind of filler in one place, four files, and no correction for the
  number of tests. It ran on 16 GB cards with the whole window in VRAM, not on the 12 GB path. It did not go to
  245,000 tokens. The unasked answer and the first call of Inkling 2 Mini have no depth test. The other long-context
  evidence of this paper (recall at 117k and 245k tokens [E4.3], and the long-copy gates) is about retrieval and
  copying. It is not about these decisions. A trial on tau3-bench did not test long context either: 3,402 of its
  3,404 agent calls are under 16,384 tokens (see the item on many-turn tool use below) [E8.11].
- **The levers.** Table H5 lists levers that we measured on a frozen call, with a test proxy or on a split of a
  benchmark's tasks. None is a product default; the tool rule is in a release as an option that is off by default,
  and it was confirmed on one benchmark, one box and one day, with its cost measured on BFCL [E8.14, E8.15]. Stripped thinking is free on 216 earlier tool turns of short conversations; its cost is not measured on
  multi-step agent tasks, in long sessions, on free text, at long context or on the 12 GB path [E8.8]. Effort xhigh
  was measured on 70 targeted
  tasks and one seed [E6.9]. The serving-side return of the dropped block was measured with one file, one seed and
  40 full tasks, and then in a larger test that a host fault stopped early; a pass gain is not shown in either
  [E8.3, E8.12]. The card has four habits of two model families on three
  benchmarks; it is not a survey of habits.
- **A serving defect (found by an independent test).** Another lab's test found broken answers when the drafter is
  on and a server takes more than one request at a time (17 of 1,164 at 10 requests per server; none at one request
  or with the drafter off) [E9.4]. Our gates ran
  one request at a time and did not see it. We found the cause and fixed it in release v1.2.2; an engine test fails
  without the fix and passes with it, but we did not reproduce the lab's rate end to end (0 of 400 at 4 requests,
  1 of 131 at 10) [E8.13]. The numbers of the lab's test are the other lab's; we did not recount them, and its
  report is not quoted in this version.
- **Another lineage.** The allocation rule of the 27B model did not carry to Inkling 2 Mini, a model of another
  lineage and architecture (Section 4.7). What carries within one lineage is knowledge of the base (Section 4.9),
  read from one base model here.
- **Coding agents (a description of one run each, not a test).** A public third-party board has 20 repository-repair
  tasks [PatchEval]; each setup has one run with the Pi agent. On release v1.1.1 the shipped file solved 13 of 20. We
  read each of the 7 misses of that run against the hidden test and the upstream fix: 6 were the model's own patches,
  1 was a valid fix that an exact token snapshot rejected, and 0 came from the setup [E6.16]. On release v1.2, with
  the same model file, the board's run solved 18 of 20, and 17 at the first try [E6.16b]. Between the two runs the
  serving stack changed and the weights did not. One change is in release v1.1.6, and the board's note names it:
  with thinking on, the server now keeps a token cap of 4,096 or more that the agent sends, and it ends the thinking
  early enough to leave room for the answer (the reasoning budget is the cap minus 1,024). Before that release it
  raised every cap to 24,576. The other releases between the two runs changed the stack too, and we did not measure
  which change caused the rise. It is one more case where a task run shows an effect from outside the weights
  (Section 4.8). The official API run of the base model
  solved 16 of 20 on the same tasks. Paired by task, the v1.2 run solves 3 tasks that the API run does not, and the
  API run solves 1 that the v1.2 run does not (exact sign test p = 0.63) [E6.16b]. This is not a test of the weights:
  each setup has one run, and the two runs use different serving stacks.
- **Terminal tasks (a description of one run, not a test).** We ran all 89 tasks of Terminal-Bench 2.1
  [Terminal-Bench] once, with the Harbor harness 0.27.0 and the pi agent 0.83.0, on the 27B release v1.2.2 at effort
  xhigh, one task at a time on rented single-card servers (RTX 4090 and RTX 5090). To take speed out of the score,
  every task's time limit was raised ten times. With the limit lifted, 58 of 89 tasks pass (0.652; Clopper-Pearson
  95 % interval 0.543 to 0.750). At a limit scaled to each card's measured speed 48 pass, and at each task's own limit
  45. Over the 87 tasks that are not void the three readings are 58, 48 and 45 of 87 (0.667 with the limit lifted;
  0.557 to 0.764) [E8.18]. One rule changed during the run, and we state it as a departure from the plan: to stay inside the
  spending cap, a trial whose server had no model call for 2 hours, and that was already past its speed-scaled limit,
  was ended and scored by its verifier (5 trials; one of them has no verifier result and counts as a fail). As that
  rule asks, the upper bound is given too: if every cut trial had passed, 63 of 89. The 31
  failures, read by hand: 13 say that the task is done and the verifier says no; 10 end at the end of the
  262,144-token window; 6 wait on a shell command that never returns (5 ended by that rule, 1 at the lifted limit); 2
  are void (the agent's install step failed before any model call, also on the rerun) and count as fails. A candidate
  habit, read after the fact: the agent's shell tool takes an optional timeout, and the model sets it on 757 of 5,635
  shell calls (in 41 of the 90 trials). None of the 6 commands that never returned had one, and none of those 6 trials
  passed. A replay of that decision on the frozen call is not run, so this is a lead, not a habit result.
- **Many-turn tool use with a simulated user (a description of one trial, not a test).** We ran all 278 tasks of
  the base split of tau3-bench v1.0.1 [tau-bench] (airline, retail and telecom) on the 27B release v1.2.1, with
  one trial and one seed. The user simulator and the judge are the benchmark's default model,
  gpt-4.1-2025-04-14, and the agent scaffold is the benchmark's default, with no change to prompts or tools. Each
  server was the Linux release launcher with a window of 65,536 tokens, one request at a time and its MTP and
  lookup drafting (no DFlash file); four such servers, one on each RTX 4090 card of one box. The score is 203 of
  278 = 0.730 (95 % interval 0.675 to 0.779): airline 44 of 50, retail 98 of 114, telecom 61 of 114. 3,402 of the
  3,404 agent calls are under 16,384 tokens, and none is over 65,536 (the largest prompt is 17,185 tokens). So the
  benchmark tests many-turn tool use with a user here, not long context. The study read every failed task after
  the fact. In the telecom tasks where the user is abroad, every pass had the agent ask about roaming or travel,
  and in 32 of the 41 failures the agent never asked. In 19 telecom failures the agent transferred the user to a
  person before it guided the user through any step on the phone, and its text often said that it lacks the
  device tools, although the policy says that it guides the user through those steps. These classes are post hoc.
  The score can sit next to another pass^1 made in the same way (one trial, one seed). It is not a leaderboard
  result: the board needs 4 or more trials. An earlier pilot of 15 of these tasks gave the same reward on each
  of the 15 [E8.11]. These post hoc classes led to the fix study of Section 4.10 (the early hand-over), which has
  its own split and lines [E8.14]. Its runs are single trials too: at effort xhigh with no rule, 214 of 278; with the
  rule on the v1.2.3 package as staged (sha256 equal to the published asset) and a new seed, 245 of 278, labelled as a run whose rule was written on 58 of
  the 114 telecom tasks. None of them is a leaderboard result.
- **The tool rule on the parent (v1.5).** The rule helps BF16 too (86 to 104 of 112 held-out telecom task-runs), and it
  helps our file more (72 to 103; interaction +0.116 [+0.045, +0.188]); by the words written first this is "not
  separated", not a habit of quantization alone. The amplification reading (all hand-overs before a user-side step,
  9 of 112 for BF16 against 27 for our file, about three times as common in our runs; on the failed task-runs 4 against
  20) is a description, not a line. The pair crosses card types and days, the
  run-to-run noise is large (16 of 56 tasks changed outcome between two BF16 runs with the rule off), and the rule was
  written from our file's development transcripts [E10.4].
- **Act, ask or give up: the levers trade between three moves (v1.4 addition).** At a tool decision the model has
  three moves. It can act (call the tool or do the step), ask (give the step or a question to the person), or give
  up (say that the tool is absent or that the task cannot be done, or hand the conversation to a person). Each
  lever that we measured moves replies from one move to another, and none lowers one move without raising another
  (Table H6). One example is a short general rule that our serving layer adds to the system text of requests with
  tools (141 words: a step that is not in the tool list is a step for the user; try every allowed step and ask
  about the user's situation before a hand-over). It moved give-ups to asks. With a simulated user who can do the
  steps, that was a gain: on the 56 held-out telecom tasks of tau3-bench (the rule was written on the other 58),
  the 27B release v1.2.2 passed 50 tasks with the rule against 37 without it, at effort xhigh, on one box and one
  seed (exact one-sided McNemar p = 0.0012; two-sided 0.0023), and airline and retail did not move (137 against 138 of 164). With no user, the same rule was a cost:
  BFCL v3 multi_turn_base fell from 151 to 140 of 200 (exact sign p = 0.013), and one reply asked the user for a
  username and a password. So release v1.2.3 makes the rule an option that is off by default. Two weights levers
  for the return turn trade too: a fit designed against the absence belief moved replies from "the tool is absent"
  to "asks first", and the number of turns with no call did not change (a second designed fit raised the belief);
  our grafted fits moved replies from "asks
  first" to a call and did not lower the absence belief. What is shown is the trade, each in one setup. What is
  only a reading is the cause: the right move depends on whether a person in the conversation can act, so the
  target is the right choice for the situation, not fewer replies of one kind. We now score every lever on all
  three moves, in a setting with a user and in one without, before we call it a fix. A test of one rule for both
  settings is planned and not run [E8.14-E8.16].

*Table H6. Three moves at a tool decision: what each measured lever changed. One draw per arm unless named. "With
a user" = a simulated person who can do steps; "no user" = the model must act with its tools.*

| Lever | Set and setting | Give up | Ask | Act, or the task score |
|---|---|---|---|---|
| Tool rule, effort xhigh | tau3-bench telecom, 56 held-out tasks; with a user | failed tasks with a hand-over after the agent never asked about the user's situation: 12 to 3; before any step on the user's side: 7 to 0 | not counted | passes 37 to 50 (p = 0.0012); a second seed 35 to 53 |
| Tool rule, effort medium | the return turn, 398 public units; no user | 36 to 28 (p = 0.33) | 26 to 33 (p = 0.19) | the returned function called 283 to 293; no call 67 to 70 |
| Tool rule, effort medium | BFCL v3 multi_turn_base, 200 entries; no user | not counted | 1 clear ask for credentials in the 8 failed entries read | passes 151 to 140 (3 / 14, p = 0.013) |
| Tool rule, effort medium | BFCL v3 single-turn AST, 1,000 entries; no user | not counted | 4 of the 10 failed entries read ask for a value | passes 938 to 933 (p = 0.41) |
| Weights: a fit designed to release the absence belief, on KL-tools-3 (four draws) | the larger development set, 599 units; no user | family mean 50.2 to 27.2 (the families overlap) | 91.0 to 115.8 | no call: -0.5 (p = 0.76) |
| Weights: a fit designed to protect the tool-update signal, on KL-tools-3 (four draws) | the same set; no user | family mean 50.2 to 74.5: up, the wrong way (the families overlap) | 91.0 to 86.2 | no call: +26.5 (p = 0.0013) |
| Weights: our fits grafted into the second-fit file (four files) | 300 units per set; no user | -7 to +8 (lower in 2 of 9 reads) | lower in 9 of 9 reads (-9 to -26) | no call lower on the development half (-10 to -21) |

- **An error in our record.** Our record said for some hours that KL-table B had one cut against the shipped map. The
  model files show two (Section 4.4). We now read bit maps from the model files, not from map tables [E5.19].
- **One fragile item.** Three recall-gate failures (KL-table A and the uniform and HAWQ-style baselines) are on that
  one code copy; in the baselines the body was exact
  and the comment line above the function was copied too. The gate counted all three, as written, and the text treats
  all three the same: a failed gate, weak evidence. Graded margins support that reading for the baselines: on the
  other 43 items they have more margin than the shipped file [E1.33]; KL-table A has no graded run.
- **Selection inside the study.** The fit library, the probes and the named documents were built and chosen on the
  same golden-set half (p1). The untouched half and fresh seeds limit, but do not remove, this.
- **Confounds in the reference rows.** On the standard split BF16 ran on 80 GB GPUs and the shipped build on 12 GB
  GPUs. On the harder split the run of the shipped file in BF16's setup removes that difference for two seeds
  [E5.5]. The Inkling official-weights arms differ from ours in the weights, the K/V precision and the card class;
  they have no weights-only arm [E4.8, E5.23].
- **Setup against setup.** The Inkling rows of Section 4.6 compare two shipped products. The comparison with the
  setup equal is Section 4.7. Two Unsloth task-runs on seed 105 did not finish (bound given).
- **The golden set and a third party's calibration text.** Five of our 298 Inkling golden documents overlap the
  calibration text of the LookAtMyQuant files; we give the comparison with and without them [E5.25]. We measured only
  the old file of that project; its newer file is not yet measured on our golden set [E5.24].
- **Copy-row KL** saturates and its meaning is unclear (Section 4.7).
- **Runtime repair on tasks.** The per-class K/V choice changed KL and memory but not pass / fail recall (blanket
  arms were full at every depth) and not graded recall margins at a resolution of about 0.2 nats. On AppWorld only
  the global cache type was varied on fixed weights (4-bit 595 vs 8-bit 596 of 672 [E4.12]); the blanket settings
  have no agent score. The head repair has a KL gain and no shown task effect [E5.17].
- **Repeated copy items.** The copy bench can ask for the same function in adjacent slots (117k: 13 distinct
  functions in 20 slots), so the 44 items are not 44 independent questions. Two post-hoc readings (not the statistic
  fixed before the run, so not claims) put the blanket q8_0 interval below 0: each function counted once (-0.157
  [-0.285, -0.028]) and the needles alone (-0.189 [-0.335, -0.069]); the needles alone also put the 4-bit global
  cache below 0 [E2.23]. A follow-up needs more distinct items, with its lines written first.
- **A failed gate stays failed.** The Inkling harness gate on the final build failed one hard line (one OpenCode loop);
  we report the model-behaviour reading from checks with rules written first, not a pass.
- **Saturated code benchmark.** HumanEval cannot rank our files.
- **Hardware.** One GPU family for all speed and recall numbers; other architectures were checked by KL only. The
  Inkling release engine also ran on an Ampere card (RTX 3080 Ti): KL within 0.6 % of the RTX 4070 value once one
  near-tie token is set aside, and 24/24 needles at 32k [E4.13]. An RTX 4080 gave other tokens than an RTX 4070 on 19
  of 50 greedy identity prompts with the same file, so the 12 GB arms of the 27B model in the second batch ran on RTX
  4070 cards only [E5.29].
- **Every missed line.** Table 10 lists every pre-written line that a run missed and what we did.

*Table 10. Every pre-written line that a run missed, and what we did. Lines that rejected a candidate map or repair
are in Table 3 and Section 5. The first ten rows are new in version 1.4 (the first four are from 11-28). The blocks after them are from versions
1.3, 1.2 and 1.1.*

| Line (written before the run) | Measured | What we did | Ref. |
|---|---|---|---|
| Release guard G3b: with the tool rule on, BFCL v3 multi_turn_base is not lower than with it off by more than 3 of 200 entries | 140 against 151 (3 up, 14 down; p 0.013) | failed: a trade, not a fault; the rule ships in v1.2.3 as an option that is off by default, with this number in the notes | [E8.15] |
| Dose arm E3-U (protect the tool-update signal; four draws): the family is below the KL-tools-3 family on the absence belief, by the amended clause | 98, 40, 96, 64 against 55, 45, 41, 60: the families overlap; the mean is 24.2 higher (by entry 29 / 74, p 1.1e-5) | the prediction does not hold, and the arm moved the wrong way; no follow-up arm | [E8.16] |
| Dose arm E3-R (release the absence-belief directions; four draws): the family is below the KL-tools-3 family on the absence belief, by the amended clause | 60, 13, 30, 6 against 55, 45, 41, 60: the families overlap; a mean drop of 23.0 (64 / 36, p 0.0066); the replies that ask first rise by 24.8; no call -0.5 | "inside the spread"; with E3-U, no arm steers, so by the design's line the route of the fit objective closes at this dose | [E8.16] |
| Sign check E3-P0 (toward the parent's states; one draw): "UP", its absence belief at 33 or more | 24 | not UP; one draw, never a family line | [E8.16] |
| Families of four fit draws: the gap of KL-tools-3 over the shipped file is "outside the twin spread" (no overlap, a mean gap of twice the larger family range, p < 0.01) under both miss rules; if "inside" under either rule, the general sentence about the parent leaves the paper | no overlap; mean gap +38.2 against family ranges of 40 (rule 1) and 44 (rule 2); by entry 98 / 36 and 95 / 36 | "inside the twin spread" by the written clause; the sentence is withdrawn; one-fit comparisons name the range of one fit | [E8.7] |
| Family control on the absence-belief count: the KL-tools-3 family is above the shipped family (every member above, a mean gap of twice the larger range, p < 0.01) | every member above (41 to 60 against 7 to 20); mean gap +36.2 against 38; by entry 78 / 11, p 1.4e-13 | "not separated" by 1.8; the size clause was amended AFTER the read (nearest members apart by the larger range); the sealed half of that set tests the amended rule; it is not reported in this document | [E8.7] |
| Classifier check: the precision of the class "says the tool is absent" is 0.9 or more against two blind readers | first classifier 45 of 73 = 0.62 | failed; a second classifier was written and passed on a fresh sample (45 of 45; readers' kappa 0.98); the counts of the first classifier are not used | [E8.7] |
| Private set, second sealed part, one read: the control (KL-tools-3 above shipped, p < 0.05 under rule 1); if it holds, line L-AS on four grafts (each below its base under both miss rules; three or more with p < 0.05 under both; a mean cut of 12 or more per 230 units) | control +2 of 230 units, p 0.69. Report: the grafts are 21, 22, 27 and 21 below their base (rule 2: 20, 23, 28 and 20) | line not read; the graft counts are a report under a failed control; a one-fit control is not stable at this set size | [E8.6] |
| Seed twins: "the graft's lead can be rounding" (a twin noise of 10 or more under rule 1), or "a recipe, not a draw" (each of three twins 6 or more below shipped, and near the graft) | twin noise 8 (rule 2: 11); the three twins are 8, 9 and 4 below shipped | neither line met: "not separated at this size"; the +12 of the second-fit file gets no reading | [E8.5] |
| Serving-side test, full tasks: with the dropped block given back, the pass count is not lower by more than 2 of 40 tasks | 26 against 29 (paired 1 / 4, p 0.375); the first-call parts and the dead-turn part pass (dead turns 72 to 4) | the written reading is "not shown as removable"; the pass part is open; a larger test followed (next row) | [E8.3] |
| Serving-side test, stage 2 (rule R2, its first test): for each file, the pass count over all tasks is not lower by more than 5 points (one-sided 95 % bound) AND the dead first replies fall by 80 % or more | public 2-bit file: bound 6.2 points; dead 90 to 16 (82 %). M2: bound 2.0; dead 31 to 7 (77 %). Pass 62 against 71 of 115 and 38 against 41 of 56 | "not shown": the public file misses the pass line, M2 the dead-reply line; a host fault stopped the test after a random subset of the pairs | [E8.12] |
| Private set, development half: the gap between the two same-map files shows on fresh entries (above 4 misses, p < 0.05, under both miss rules) | +12 of 230 units (p 0.15); rule 2: +12 (p 0.11) | not shown at this size; by the plan the lines on the fit copies and on the graft arms were not read (their counts are a report); the control line of the set holds (+21, p 0.0076) | [E7.15] |
| Private set, sealed half, one read: the control (KL-tools-3 above shipped, p < 0.05 under rule 1); if it holds, the graft is below its base (S-1, with 75 % of the base's misses or fewer) and below shipped (S-2), and the reverse copy is above shipped (S-3), each under both miss rules | control +16 of 230 units, p 0.065. Report: S-1 -24 (p 3.1e-4, ratio 0.70), rule 2 -16 (p 0.014, ratio 0.80); S-2 -7 (p 0.42), rule 2 -10 (p 0.23); S-3 +13 (p 0.087), rule 2 +6 (p 0.70) | the control fails, so the lines are not read; by the counts S-2 fails under both rules and S-1 fails its 75 % part under rule 2: the development lead did not hold; no repair is confirmed | [E7.16] |
| Return-turn replay: the gap of the candidate map shows on each history (10 misses or more, p < 0.05) | +8 (p 0.17) on one history, +27 on the other; +35 on both together | valid by the line for both together; the reading is "mixed"; the locate step uses the one history | [E7.2] |
| A replay of a file on its own history equals the live call on 90 % or more of the units (an expectation) | call / no call agrees in 95.0 % (190 of 200) and 89.4 % (177 of 198); live no call 32 and 57, replay no call 40 and 58 (the replays ran on another machine) | reported | [E7.2] |
| Return-turn hunt: the 40 common raises or the 33 common cuts of the candidate maps carry 60 % or more of the gap (p < 0.05) | raises 0.48 (partial); cuts 0.19 (clear) | stop line "diffuse at the side level"; the hunt at the level of the map stopped; no candidate map built | [E7.8] |
| Wording (a): the gap between the two files holds (above 0 on each history, p < 0.05) | +4 and +4; p 0.092 | not shown; the misses almost go away for both files | [E7.6] |
| Wording (c), "ceiling": no call in 5 % or less of the units for both files | 7.0 % and 24.4 % | not met | [E7.6] |
| Wording (c) is the stronger probe for the two same-map files (gap above 26, p < 0.013) | +11; p 0.14 | not met; the later arms ran on the benchmark line | [E7.9] |
| Fit transplants, by kind: a group arm of the attention half meets the half-gap rule (13 misses or more, p < 0.05) | 1 of 4, at the edge (+21, p 0.044); +8, -2 and +4 for the other three | three group arms did not carry; the result is suggestive only | [E7.9] |
| Inkling turn split: one class holds half of the score gap or more (p < 0.05) | top class 0.30 and 0.31 of the gap (p 0.12, 0.096) | "diffuse"; no class located | [E7.10] |
| Inkling task-cost check: the rule's label for a pooled p under 0.05 that is not a clear cost | "a small cost"; the sign is the other way (+1.5 points) | the label does not fit; the plain reading is given beside it | [E7.13] |
| The KL-only winner and KL-table B at temperature 0 are each within 17 of the shipped file (their loss is slip damage) | 322 and 312 (shipped 330) | not met: KL-table B is one task below; reported per map | [E6.7] |
| One targeted sentence at medium effort lowers the unasked-answer habit (exact McNemar p < 0.05) | 10 vs 13, p 0.65 | not shown | [E6.10] |
| The sentence does not suppress asked answers (missing answers rise by 2 at most, passes drop by 3 at most) | missing answers 0 vs 0; passes 43 vs 47 | failed as written by one task; no asked answer was stopped | [E6.10] |
| The candidate map (KL-tools-2) ships only if AppWorld is level or positive | 666 vs 670 (and BFCL 492 vs 505) | held; the file is kept | [E6.14] |
| The coded bias, switched on, lowers the habit (forced read) | it raises it: -0.951 against a floor of 0.079 | the bias stays off | [E6.12] |
| Gradient map: a PyTorch forward equal to the engine's margins within 0.005 nats | max 0.041 | stopped before any gradient | [E6.13] |
| The band alone (down-projections of layers 20-27 at 2 bits in the shipped map) is below the shipped file, p < 0.05 | 671 vs 670 | not met; no band rule | [E5.12] |
| KL-table B with the down band restored is not below the shipped file and is above KL-table B | 627: below the shipped file (seed-level p 0.045); above KL-table B only at the task level (seed-level p 0.089) | not met; the cause of the remaining gap is open | [E5.14] |
| The uniform and HAWQ-style maps are below the shipped file (p < 0.05) and under 640 | 630 and 637; task-level p 0.0045 and 0.022; seed-level p 0.094 (without the doubled shard) and 0.15; seed 107 only | met as written at the task level; not kept at the seed level; no loss claimed | [E5.13] |
| The agent loss of the lower-KL maps grows with context length | the direction is the opposite | not shown | [E5.10] |
| The band damage concentrates on one token class | spread over four classes | not met | [E5.16] |
| The two-stage head lifts the score | 670 with it, 687 without it (+14 without the doubled shard, seed-level p 0.44) | not shown | [E5.6, E6.3] |
| The head repair improves agent work | 687 vs 670 (+15 without the doubled shard, seed-level p 0.46) | not shown on tasks | [E5.17, E6.3] |
| Sharpness explains the agent ordering | every map is flatter than BF16 | not met | [E5.8] |
| BF16 fails by running out of steps more than the shipped file | 3.8 % vs 6.1 % of the failed runs | not shown | [E5.9] |
| KL-tools is worse than the shipped file on chat documents (mean and median) | mean above with an interval that holds 0; median lower | "two documents, not the class" | [E5.11] |
| Free generation: no item over 1,000 characters of thinking (KL-tools) | one item of 24 with 1,184 characters | reported as an observation; the limit is not a validated threshold; map not shipped | [E5.26, E5.27] |
| Inkling: at equal bytes the per-group map lowers KL against the uniform rule | -2.5 %, 97.5 % interval holds 0 | "level"; the KL gap is credited to the codec, the fits and the format | [E5.20] |
| Inkling: the uniform map loses agent work on the harder split | 649 vs 638 for M2 | not met; no transfer claimed | [E5.23] |
| Inkling: the uniform map's tool-call KL gap has its interval above 0 | +14.5 % [-0.00300, +0.01282] | not met | [E5.23] |
| Inkling K/V setting: top-1 >= 98 % at 32k | 97.97 % +- 0.06 % | failed as written; setting kept on the KL line, which passed | [E2.2] |
| Inkling engine vs simulation: per-document r >= 0.95 | 0.919 (0.997 on documents with >= 500 rows) | failed as written; proceeded, decision recorded | [E2.6] |
| Harness gate hard lines on the final Inkling build: 0 loops | 1 OpenCode loop | failed; model-behaviour checks with rules written first; stated as a known limit | [E1.24, E1.25] |
| Inkling loop guard: >= 8 / 10 runs unstuck at each stuck point | 6, 6 and 7 / 10 (0-4 / 10 without it) | failed; guard on by default, release text gives the measured effect, not a pass | [E2.24] |
| Inkling loop guard: prompt-cache reuse >= 0.9 after a firing | 0.656 and 0.735 | failed; recorded | [E2.24] |
| Inkling release engine on Ampere (RTX 3080 Ti): KL within 2 % of the RTX 4070 value | 0.003092 vs 0.003341 (7.5 % lower); without one near-tie token on the 4070, -0.6 % | failed as written; the gap was traced to summation order (one token); top-1, recall and memory lines passed | [E4.13] |
| Inkling two-slot memory: shared (host) memory <= start + 64 MiB | 394 MiB (the tiered cache's pinned tail) | failed; two slots opt-in, the default stays one slot | [E2.25] |
| KL-only selection costs agent work (standard split, fresh seeds, p < 0.05) | 296 vs 292 | not met on that split | [E1.31] |
| Selection effect: interval of the selection effect above 0 | +13.3 [+0.0, +27.0] | not met; stated as a procedure | [E3.15] |
| Per-class K/V matters for recall (pass / fail) | every arm full | not met; repair shown on KL and memory only | [E2.22] |
| Per-class K/V matters for recall (graded) | intervals include 0 | not met; 4-bit global cache inconclusive | [E2.23] |
| Agent-trace probe sees a known loser | +0.0021 [-0.0030, +0.0072] | probe dropped | [E1.14] |
| Task-guided map search: best candidate on doc 529 | 0.728 vs line 0.422 | failed; study paused | [E1.13] |

## 7. What we did not do (honest scope)

We did not invent the quantizer, the trellis codec, or the 27B bit map, which is L0xRE-V2 by YourHighnessLA. We did
not find a better 27B map that we could ship. The method found and repaired damage in context: KL-tools scores 70
task-runs above the KL-only winner (seed-level p = 0.0017), its 8 raised projections carry the gain, and it is level
with the published allocation on agent work at 8.1 % lower KL. Class-level KL found that repair, not a task probe.
KL-tools thinks much longer than the published allocation on one deep item in free generation and so failed a line
written before the run; a forced reading under BF16 shows that this is not damage in the new map (both files share
the departure from BF16, and after it BF16 prefers the long reply). A second candidate, with lower KL than the shipped
file and every other gate passed, was held because both agent benchmarks came out a little negative. The shipped
build keeps the published allocation because of these lines, not because of shown damage. We found where the lead
of the 2.47-bit file over BF16 at temperature 1.0 sits (one end-of-task habit of the base model, at a lower rate), but
not why a bit map changes that rate. At temperature 0 the lead is not significant. On Inkling 2 Mini our rule chose
the map and the K/V setting; the measured value of the per-group map over a uniform one is in long-range copy
margin, not in KL and not in agent work, and a public file with exact down projections has more copy margin than
ours. The method kept six other changes out of that release (Section 5), held one public claim on fresh seeds, and
its harness gate caught an engine fault that the KL gate passed. The engine fault came from our own porting, and the
fix came from upstream work by others. The statistics of versions 1.0.x were too optimistic; version 1.1 corrected
them (Appendix B).

For the decision-point habits of Section 4.10 the scope is the same. We did not build a map to remove a habit. The
hunt for the part of our candidate maps that brings the return-turn misses to BF16's rate ended at its stop line
("diffuse at the side level"). The fit transplants point at the fits of the first half of the layers, and we call
that suggestive only; on the development half of a fresh private set the gap between the two files was not shown,
one of the four leads showed again, and a graft chosen there was not confirmed on the sealed half. Seed twins put the
noise of one fit at 8 to 11 misses of 230 units, and on a second sealed part the control failed again. On Inkling 2
Mini the turn split found no class that holds a score gap. A cross-over places the first-call decision at the step
after the thinking, and no group of weights is located. The model writes its first action in a block that the server
drops. A client that declares one code tool and executes the tool calls gets the action with no server change
(first call only). With tools declared, M2's native calls pass as often as the official weights' on single-turn
BFCL entries, so the decision is a choice of channel. A test proxy that gives the block back cuts the dead turns with no weight change, and it does
not raise task passes in two tests.
The decision has no measured task cost. Fits with a Hessian designed against the absence belief did not move it at
the one dose that we tried, so inside the weights we have no repair. Outside the weights we have one confirmed
repair (the early hand-over on tau3-bench), and it trades: it costs tasks where no person can act, so it ships off by
default. It was found and confirmed on one benchmark. What we have is a way to detect a habit that a total hides, to
replay it in minutes, to test levers and controls on the frozen turn, to confirm a lever on held-out tasks, and to
state what each lever buys and costs (Table H5).

## 8. Future work

The step that this paper does not have is the repair of a habit inside the weights (Section 4.10); the next version
of this work aims at it. Outside the weights one repair is confirmed on held-out tasks; the rule that both settings
need (one that helps where a person can act and costs nothing where nobody can) is planned, with its lines written,
and not run. Inside the weights the step has three parts, and we claim no result for any of them. (a) A map that is
built to remove a habit: for the return turn, a file built from the prediction of the locate step. The first
designed attempt, a change of the fit objective of one group at one dose, did not steer the habit, so the next
attempt must change the group, the dose or the kind of change. (b) A confirmation on held-out turns. A private set now exists. On its
development half one graft arm, chosen after the look, missed less often than both of its parent files. On the
sealed half it was not confirmed: the control of the read did not reach its line, and the graft was not below the
shipped file (Section 4.10). On a second sealed part the control failed again, so the line on four grafts was not
read. The next test needs a group that the locate step names before any look, a control with several fit draws for
each file, and more entries. A first family control exists on a larger development set; it passed only after an
amendment of its size clause, so the sealed half of that set must confirm it (Section 4.10). (c) A check that the map
loses nothing else that we measure. Until these exist, the claim of the paper stops at the diagnosis, the levers of
Table H5, the one repair outside the weights and the locate attempt.

*Donors that a lab already has (a direction, not a result).* The tensor copies of Table H2 use a donor file with the
same parent weights and the same bit map. A lab that quantizes or trains a model has more such files: its own other
attempts from the same parent weights, with other calibration sets, seeds or Hessians, and its rejected candidates.
A habit replay can say which of those files has less of a given habit in the located groups, also when that file lost
on the total score. Then the rejected candidates are a pool of donors for a graft, and a habit profile for each file
selects from the pool. Two conditions apply. The files must come from the same parent weights, so that the tensors
line up. They must have the same bit layout in the grafted groups, so that the copy is exact. Two questions are open.
First, do grafts for two habits compose? Our records show that habits can trade between files: KL-tools gives fewer
unasked answers than the shipped file (39 against 58 runs) and more misses at the return turn (59 against 28
entries), and on BFCL the candidate map KL-tools-3 has more turns with no call (93 against 73) and fewer failures
with a wrong state (150 against 167) [E6.4, E7.1]. Second, does a graft hold on held-out turns? The one that we
read was not confirmed (Section 4.10). We claim no result for any of this beyond the rows of Table H2. In those rows every copy
moved the count toward the file with more misses. One graft in the other direction, chosen on the development half
of the private set, was not confirmed on the sealed half; a graft that lowers a habit on held-out turns has not been
built.

Open steps of the studies of Section 4.10. For the 27B model: the cost of stripped thinking in long sessions and on
more AppWorld seeds (two seeds show no cost and do not show it free [E14.1]); designed fits of other groups or at other doses (the objective route of one group closed at one dose), read as
families against that control; the depth test at 245,000 tokens and on the
12 GB path; the transplant arms that did not run (the output-projection fits of the linear-attention layers in
layers 0-31 alone, and their complements; the split of the lower layer half; the split of the MLP kinds; the
metadata keys alone); and a repeat of the group result on other histories and under sampling. For Inkling 2 Mini: the
serving-side test to its planned size, with the official weights; why the return arm passes fewer tasks; full tasks, on more seeds, in a client that declares the code tool and executes the tool
calls; the native tool-call check on multi-turn and live sets; and the same decision in a client that ends the turn on a
reply with no tool call. For both: a *habit profile* of a map, one replay count for each known habit, set against
the parent and the shipped map, as a screen before any full benchmark; and a habit card (Table H5) for each new
habit, with every cost cell measured. For the 27B release: 4 or more trials of tau3-bench, which the benchmark's
board needs, after the one trial of Section 6; the tool rule on other harnesses, on coding agents, at the
262,144-token window and with the Windows launcher; one rule that is right in both settings, scored on all three
moves (planned, not run); and, on the terminal tasks, a replay of the
decision to set a timeout on a long shell command, the candidate habit of Section 6.

The earlier results point to more instruments that this paper does not have. We name five directions and claim no
result for any of them. (1) Probes of fidelity to the reference: count the places where a map changes the
reference's own choice, in place of an average distance. (2) Near-tie fragility: judge an item by the reference's own
gap between its two best tokens, so that a flip at a near tie is not read as damage. (3) Drowning tests: for each
repair that adds bits to a group, test the mirror map that removes them, to find groups whose bits buy nothing.
(4) Signals inside the model, validated by planted damage before any use. (5) A gradient map from the reference's
decision margins; its forward pass did not match the engine within the line (0.041 nats against 0.005), so it
stopped before any gradient [E6.13]. For the agent benchmark itself: per-call seeds (Section 4.1), three or more
seeds for each comparison, a temperature-0 arm, and a full arm at effort xhigh on fresh seeds.

## 9. Related work

Mixed-precision allocation by sensitivity [HAWQ; HAWQ-V2; HAWQ-V3; SqueezeLLM], by learned or searched policies
[HAQ; EvoPress] and outlier-aware PTQ [SpQR; GPTQ; AWQ] choose bits by a proxy, a hardware signal, a calibration
fitness or a reconstruction error. Trellis and lattice codes [QuIP#; QTIP; EXL3] give the codec we use. K/V-cache
quantization [KIVI; KVQuant] proposes codecs, and KVTuner [KVTuner] searches a key / value precision per layer; we
choose existing types per cache class. MoE-specific PTQ balances calibration across experts [MoEQuant] or calibrates
the router against expert shift [EAC-MoE]; we did not change the quantizer for the MoE. Long-context evaluation moved
from single needles [NIAH] to broader suites [RULER], and long-context tasks lose more at 4 bits than at 8 [Mekala et
al.]; our probes are needle-type with continuous margins. Closest in spirit are evaluations showing that averages hide
changes in compressed models [Dutta et al.; Jaiswal et al.; Marchisio et al.; Liu et al. 2025]. Dutta et al.
recommend KL divergence (with flips) as the evaluation metric; we disagree for selection at about 2.5 bits, because
maps with lower KL lost agent work and recall at depth in our tests (Tables 2 and 3), and we keep KL as one gate among
several. We put
task probes inside the allocation loop and add a held-out confirmation [Cawley & Talbot; Recht et al.; Dwork et al.].
Our lines written before each run are an informal, private form of preregistration [Nosek et al.; Prereg-ML]. For
the decision-point habits of Section 4.10, the closest work reports changes in single decisions under quantization
that a total hides [ACBench; Jang et al.; Roshaan et al.; Ponrajan et al.; Mehboob et al.; Prejzner]; we add
a replay instrument for one decision, not the observation. Full list with one-line differences, with the work on
tool-use evaluation, multi-turn state and patching: `evidence/RELATED.md`.

## Data and licences

- Qwen3.8-27B weights, tokenizer and template: Apache-2.0. Our release file is derived from them (quantized, rebuilt
  as GGUF) and is Apache-2.0.
- Public Hessians, golden set and KL scorer of the Qwen3.8-27B quantization challenge: CC BY 4.0; the corpora behind
  them keep their own licences. Our scorer is a port of the challenge's scorer.
- exllamav3 (quantizer, EXL3 codebook, GEMV kernels): MIT. escha-mlx (codec tables, reference): Apache-2.0.
  llama.cpp / ggml and the engine fork chain, including llama.cpp-escha: MIT.
- The 27B bit allocation is taken unchanged from L0xRE-V2. Its model card shows the licence
  "qwen-research-terms-derivative" with no licence text. We use the list of bit widths with credit; readers who reuse
  it should check that card.
- Inkling 2 Mini official weights: Apache-2.0. LookAtMyQuant: code MIT, Inkling files Apache-2.0. Unsloth's Inkling
  GGUFs (UD-Q2_K_XL, UD-Q8_K_XL) and Unsloth's llama.cpp build were used for evaluation only.
- Benchmarks: AppWorld, BFCL v3 (the Gorilla project, Apache-2.0), HumanEval, WikiText-2 (test split), tau3-bench
  v1.0.1 (the sierra-research/tau2-bench repository at tag v1.0.1, MIT), Terminal-Bench 2.1 (the
  harbor-framework/terminal-bench repository, Apache-2.0) with the Harbor harness (Apache-2.0); we found no separate
  licence file for the 2.1 task set; used for evaluation only. The evidence repository holds outcomes for each entry or task (ids and 0 / 1 flags), with no
  prompt or reply text.

## AI use

Large language model agents, run as coding agents, ran most experiments, wrote most of the code and drafted most of
this text, under the author's direction. The pass lines were written before each run, by the author or by an agent
under the author's direction, and kept in a timestamped private record. The author checked the results against the logs and
decided what ships and what is claimed. Every number in this paper is read from a log or a scorer output listed in
`evidence/EVIDENCE.md`.

An LLM assistant also wrote the adversarial review of the first draft, at the author's request and with access to
the private record. The three stop-rule tests (B1, the naive file, test_challenge) came from that review. The review
continued for version 1.1: it asked for the baselines and the controls of the second batch, and lab agents ran them.
The review did not ask for the seed-level statistics: the lab found the shared seed stream while it compared the
transcripts of passing and failing runs (Section 4.1). A second LLM review, of version 1.1, gave the text changes of
version 1.2 and two recomputed numbers, which we recomputed from the per-task files [E6.1, E6.2]. Neither review is an
independent peer review.

Version 1.3. LLM agents planned, ran and analysed the studies of Section 4.10 and drafted this text, under the
author's direction. The author approved each study and decided what is claimed. A coordinating agent read some
cells of the return-turn study after it had seen earlier results; the record marks those reads as not blind. To
check them, a separate agent recounted every cell of both studies from the raw rows. Before its first commit it had
read only the plans (for the rules) and the tools that wrote the rows (for the format), and not the entries, the
reports or any result file [E7.14]. The agent that drafted this text counted the cells a third time with its own
code, which is in the evidence repository. Every count of a complete cell agrees. The counts of the private set came after the blind recount; two agents
counted them from the raw rows, and they agree. This is a check of the counting,
not of the design, and it is not an independent peer review.

Version 1.4. LLM agents planned, ran and analysed the added studies of Section 4.10 (the seed twins, the second
sealed read, the families of fits with their reply classifier, the cost read of stripped thinking, the depth test,
the two added seeds, the block-type read, the serving-side test, the row with one tool declared, the native
tool-call check, the tau3-bench trial, the tool rule with its split and its release guards, the designed fits, BFCL
in BF16's setup and the terminal tasks) and drafted this
text, under the author's direction. The agent that drafted this text counted every added cell from the rows with its
own code, which is in the evidence repository where the data can be public. The counts equal the studies' result
files. A second blind recount, by a fresh agent that did not read the entries, reports or result files before its
counts were committed, covers the studies that ran before 11-28 (rows E8.1 to E8.13); every count and line verdict
that both sides have is the same once the same rule is applied, and the five places that it asked us to fix or state
are fixed or stated [E8.19]. A third blind recount covers the results of 11-28 (rows E8.14 to E8.18, E8.20): every count, p value and verdict is
the same, and its six text changes are made [E8.21]. The independent test of Section 4.11
was run on the other lab's machines; we had no part in it.

## Acknowledgements

This work stands on the work of many others (from the public CREDITS of the release): the Qwen team (Qwen3.8-27B);
turboderp (exllamav3, the EXL3 codec, kernels); Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa (QTIP);
Escha Labs (the Escha W2 format and reference, and the first exact 8-bit head export); YourHighnessLA (the L0xRE-V2
bit allocation shipped unchanged, and the
L0xRE runtime); StillDeadcode (the public Hessians, golden set and KL scorer, CC BY 4.0) and the publishers of the
corpora behind them; the ggml / llama.cpp contributors; Ajay9o9, spiritbuun, PrismML, sudoingX (batch-invariant
mode), Chirag Patnaik, alesha-pro, Mirai Labs, usmaneth, zhaoyilun, cklxx, Empressia, lenny76, abdulaziz, Scott
Guyton, Strike3D, Ankit Khandelwal, Mark Schatza, Jason Titus, Tomer Weller (engine work); syv-ai / HyperQwen, z-lab
(DFlash), Inco AI and ggml-org (drafting), Magnitude (mixed K/V idea); Thinking Machines (Inkling 2 Mini, Apache-2.0),
Unsloth (the Inkling build and GGUFs we compared against, and the UD-Q8_K_XL file we used to run the official
weights) and ShinMegamiBoson (LookAtMyQuant); Piotr Wilkin (llama.cpp Inkling 2 support and the DSpark drafter
code we ported); Aldehir Rojas (the llama.cpp Inkling chat parser and the grammar-trigger guard whose absence in our
port caused the harness failures of Section 4.8, and the lazy-grammar reasoning gating); Alexey Fateev (alesha-pro)
and Peasant Smith and the Project Maya contributors (the per-token launch-overhead measurement on Inkling 2 Mini and
the idea to fuse its glue launches); Killy (the voxel-pagoda prompt behind the bad-token check, and the independent test that found the drafter fault of Section 4.11); DogukanUrker (the PatchEval board and its public traces); Mia's AI Lab (the ask, the recipe and the independent
report of patch 0050, Section 4.8b), TensorFold (Ash Hart and contributors), Jürgen Schmied (the TensorFold Inkling 2
Mini CUDA engine), ajensenwaud (the TensorFold Inkling 2 reply and tool parser) and the vLLM team (the Inkling parser
table); the authors of HumanEval and
AppWorld.
Testers and reporters of the releases: Lazm, Abdelrahman Waref, Mustafa YILDIRIM, loadnl and luluijn (AMD builds);
Amel (donamelo), Doğukan Ürker, xgxx666, hyf03288 and XeonG (reports and fixes); Elhussein Ahmed (emourad; the Linux
launcher of the Inkling release).
No person or company named here endorses this work.

## References

[ACBench] P. Dong, Z. Tang, X. Liu, L. Li, X. Chu, B. Li. Can Compressed LLMs Truly Act? An Empirical Evaluation of
Agentic Capabilities in LLM Compression. ICML 2025. arXiv:2505.19433.

[AppWorld] H. Trivedi, T. Khot, et al. AppWorld: A Controllable World of Apps and People for Benchmarking Interactive
Coding Agents. ACL 2024. arXiv:2407.18901.

[AWQ] J. Lin et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys 2024.
arXiv:2306.00978.

[BFCL] S. G. Patil, H. Mao, F. Yan, C. C.-J. Ji, V. Suresh, I. Stoica, J. E. Gonzalez. The Berkeley Function Calling
Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models. ICML 2025, PMLR 267:48371-48392.
Software and data (v3,
multi-turn): <https://github.com/ShishirPatil/gorilla>.

[Cawley & Talbot] G. C. Cawley, N. L. C. Talbot. On Over-fitting in Model Selection and Subsequent Selection Bias in
Performance Evaluation. JMLR 11:2079-2107, 2010.

[Dutta et al.] A. Dutta, S. Krishnan, N. Kwatra, R. Ramjee. Accuracy is Not All You Need. NeurIPS 2024.
arXiv:2407.09141.

[Dwork et al.] C. Dwork, V. Feldman, M. Hardt, T. Pitassi, O. Reingold, A. Roth. The reusable holdout: Preserving
validity in adaptive data analysis. Science, 2015.

[EAC-MoE] Y. Chen, Y. Shao, P. Wang, J. Cheng. EAC-MoE: Expert-Selection Aware Compressor for Mixture-of-Experts
Large Language Models. ACL 2025. arXiv:2508.01625.

[EvoPress] O. Sieberling, D. Kuznedelev, E. Kurtic, D. Alistarh. EvoPress: Accurate Dynamic Model Compression via
Evolutionary Search. ICML 2025. arXiv:2410.14649.

[EXL3] turboderp. ExLlamaV3. Software, <https://github.com/turboderp-org/exllamav3>.

[GDN] S. Yang, J. Kautz, A. Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. ICLR 2025.
arXiv:2412.06464.

[GPTQ] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ (OPTQ). ICLR 2023. arXiv:2210.17323.

[HAQ] K. Wang, Z. Liu, Y. Lin, J. Lin, S. Han. HAQ: Hardware-Aware Automated Quantization with Mixed Precision.
CVPR 2019. arXiv:1811.08886.

[HAWQ] Z. Dong, Z. Yao, A. Gholami, M. W. Mahoney, K. Keutzer. HAWQ. ICCV 2019. arXiv:1905.03696.

[HAWQ-V2] Z. Dong et al. HAWQ-V2. NeurIPS 2020. arXiv:1911.03852.

[HAWQ-V3] Z. Yao et al. HAWQ-V3: Dyadic Neural Network Quantization. ICML 2021. arXiv:2011.10680.

[HumanEval] M. Chen et al. Evaluating Large Language Models Trained on Code. arXiv:2107.03374, 2021.

[Jaiswal et al.] A. Jaiswal, Z. Gan, X. Du, B. Zhang, Z. Wang, Y. Yang. Compressing LLMs: The Truth is Rarely Pure
and Never Simple. ICLR 2024. arXiv:2310.01382.

[Jang et al.] J. Jang, K. Yang, H. Lim, H. Park. Flat Score, Amplified Failures: How the Error Budget Masks Damage in
Quantized LLM Agents. arXiv:2607.27275, 2026.

[KIVI] Z. Liu et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024. arXiv:2402.02750.

[Koehn] P. Koehn. Statistical Significance Tests for Machine Translation Evaluation. EMNLP 2004.

[KVQuant] C. Hooper et al. KVQuant. NeurIPS 2024. arXiv:2401.18079.

[KVTuner] X. Li, Z. Xing, Y. Li, L. Qu, H.-L. Zhen, W. Liu, Y. Yao, S. J. Pan, M. Yuan. KVTuner: Sensitivity-Aware
Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference. ICML 2025.
arXiv:2502.04420.

[Liu et al. 2025] R. Liu et al. Quantization Hurts Reasoning? COLM 2025. arXiv:2504.04823.

[LookAtMyQuant] ShinMegamiBoson. LookAtMyQuant. Software, <https://github.com/ShinMegamiBoson/lookatmyquant>
(commit 826e5dde for the newer build; the README at commit 92bb52d lists eight ideas taken from the Kintsugi
repositories). Model files: Hugging Face shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB,
revision 1318b804e687 (2026-11-21; the file measured in this paper) and revision 6a953d2d1787 (2026-11-23; newer,
not measured here).

[Marchisio et al.] K. Marchisio et al. How Does Quantization Affect Multilingual LLMs? Findings of EMNLP 2024.
arXiv:2407.03211.

[Mehboob et al.] A. Mehboob, M. A. Shafique, M. U. Qadeer, H. Farooq. Beyond Accuracy: How Quantization Affects Coding
Agents. NeurIPS 2026 Workshop on Small Language Models for Agentic Systems. arXiv:2611.02368.

[Mekala et al.] A. Mekala, A. Atmakuru, Y. Song, M. Karpinska, M. Iyyer. Does quantization affect models' performance
on long-context tasks? EMNLP 2025. arXiv:2505.20276.

[MoEQuant] X. Hu, Z. Chen, D. Yang, et al. MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language
Models via Expert-Balanced Sampling and Affinity Guidance. ICML 2025. arXiv:2505.03804.

[NIAH] G. Kamradt. Needle In A Haystack. Software, 2023.

[Nosek et al.] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, D. T. Mellor. The preregistration revolution. PNAS
115(11):2600-2606, 2018.

[PatchEval] DogukanUrker. PatchEval: repository-repair tasks for coding agents. Board and public dataset
DogukanUrker/PatchEval, 2026. <https://patcheval.dogukanurker.com/>

[Ponrajan et al.] S. Ponrajan, M. R. Behera, T. S. Rögnvaldsson, P. Tiwari. Right Tool, Wrong Arguments: Permission
Drift in Quantized Tool-Calling LLMs. Poster, NeurIPS 2026 workshop "Who Verifies the Agents? Toward Reliable Agent
Development". <https://neurips.cc/virtual/2026/173065>

[Prejzner] J. Prejzner. Quantization Thresholds Replicate, Failure Modes Do Not: A Three-Model Study of Agentic Tool
Use in Polish from 8-bit to 2-bit. arXiv:2609.32042, 2026.

[Prereg-ML] S. Albanie, J. F. Henriques, L. Bertinetto, A. Hernandez-Garcia, H. Doughty, G. Varol (eds.). NeurIPS
2021 Workshop on Pre-registration in Machine Learning. PMLR 181, 2022.

[QTIP] A. Tseng, Q. Sun, D. Hou, C. De Sa. QTIP: Quantization with Trellises and Incoherence Processing. NeurIPS 2024.
arXiv:2406.11235.

[QuIP#] A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa. QuIP#. ICML 2024. arXiv:2402.04396.

[Recht et al.] B. Recht, R. Roelofs, L. Schmidt, V. Shankar. Do ImageNet Classifiers Generalize to ImageNet? ICML 2019.

[Roshaan et al.] M. Roshaan, M. Aaliyan, S. Bin Zubair. Compression Breaks Discipline: Quantization Increases Missed
Tool Calls in Small Language Models, but Not Mid-Size Ones. Poster, NeurIPS 2026 workshop "SLM-Agents: 1st Workshop
on SLMs for Agentic Systems". <https://neurips.cc/virtual/2026/171153>

[RULER] C.-P. Hsieh et al. RULER. COLM 2024. arXiv:2404.06654.

[SpQR] T. Dettmers et al. SpQR. ICLR 2024. arXiv:2306.03078.

[SqueezeLLM] S. Kim et al. SqueezeLLM: Dense-and-Sparse Quantization. ICML 2024. arXiv:2306.07629.

[tau-bench] S. Yao, N. Shinn, P. Razavi, K. Narasimhan. tau-bench: A Benchmark for Tool-Agent-User Interaction in
Real-World Domains. arXiv preprint, 2024. arXiv:2406.12045. The trial of Section 6 used tau3-bench v1.0.1: the
repository sierra-research/tau2-bench at tag v1.0.1 (commit fc0055d).

[Terminal-Bench] R. Marten, A. Shaw, et al. Terminal-Bench: a benchmark for AI agents in terminal environments.
Software, version v4.0.0, 2026. https://github.com/harbor-framework/terminal-bench, DOI 10.5281/zenodo.22105680
(cited as its CITATION.cff asks; checked 11-28). The run of Section 6 used the dataset
terminal-bench/terminal-bench-2-1 with the Harbor harness 0.27.0 and the pi agent 0.83.0.

[Thaler] R. H. Thaler. Anomalies: The Winner's Curse. Journal of Economic Perspectives 2(1):191-202, 1988.

[Unsloth] Unsloth AI. Unsloth Dynamic 2.0 GGUFs. Blog, 2025.

[L0xRE-V2] YourHighnessLA. L0xRE-V2-27b-Low. Hugging Face, 2026. <https://huggingface.co/YourHighnessLA/L0xRE-V2-27b-Low>

[Escha W2] Escha Labs. escha-mlx (Escha W2 format and reference). Software, <https://github.com/EschaLabs/escha-mlx>

[llama.cpp-escha] Ajay9o9. llama.cpp-escha (the Escha op for ggml). Software, <https://github.com/Ajay9o9/llama.cpp-escha>

## Appendix A. Names in the text and in the records

| Name in this paper | Name in the records / `evidence/EVIDENCE.md` | What it is |
|---|---|---|
| shipped file, start map | V3ac-h32 (= V3a with a per-32 Q8_0 head), Kintsugi-27B-12G.gguf | the L0xRE-V2 allocation with our fits |
| KL-group | V3s2 | lower-KL map from a measured KL table per group |
| KL-table A, KL-table B | V5a, V5c (V5cc-h32 with the release head) | lower-KL maps from the KL table |
| KL-only winner | V5bc-h32 | the lower-KL map that passed every non-agent gate |
| KL-tools | V5tc-h32 (V5t) | the KL-only winner with the down band of layers 20-27 restored |
| band-only map | S-fd | the shipped map with only the down-projections of layers 20-27 at 2 bits |
| KL-table B, down band restored | W2-C g3 | KL-table B with the down-projections of layers 16-31 back at 3 bits |
| uniform baseline, HAWQ-style baseline | U1c-h32, H1c-h32 | the G-B baselines |
| shipped file in BF16's setup | W2-S (arm pv3acB) | the weights-against-setup control |
| head-off arm, 3-bit-head arm | W2-H (pv3ac0), W2-K (pv3ack) | the shipped file without the two-stage head; the same with the 3-bit head and embedding |
| author's fits | L0xRE-V2 body | the original author's fits of the shipped layout |
| proxy map | V3b | Hessian-weighted fit-error map |
| five task-guided maps | C1-C5 | task-damage map candidates |
| expert-layer map, M2 | M1, M2 | the two Inkling maps named before any result |
| uniform Inkling map; Unsloth's file in our engine; official weights on the harder split | U, A (W2-D); FULL (W2-I) | the Inkling baselines of the second batch |
| M2 with a 4-bit head, copy-aware map, borrowed allocation | M2h, M3, M5 | rejected Inkling repairs |
| sparse attention past 200k | S1v2 | rejected 27B runtime repair |
| KL gate, recall gate, harness gate, bad-token check | G1, G2 / G3, G6, GATE P | release gates |
| free-generation check | gate F | thinking length on the 24 needles at 245k |
| graded margin probe | P1 (Qwen), ink_margin gf (Inkling) | teacher-forced recall margins |
| seed-level statistics | G-G, G-G2 | the design-effect test and the cluster-robust interval |
| tests of the first batch (agent ablation, selection effect, K/V ablation, graded K/V, graded baselines) | G-A1, G-A2, G-C, G-C2, G-B2 | test names in `evidence/LINES.md` |
| tests of the second batch | W2-A to W2-U, W3-C, W3-E, W3-T, W4-L | test names in `evidence/LINES.md` |
| KL-tools-2 (the held candidate) | V5td-h32 | KL-tools with 26 projections back at the shipped widths |
| raises-only map, cuts-only map | R8c-h32, C13c-h32 (W6-R) | the KL-only winner with only the 8 raises, or only the 13 cuts, of KL-tools |
| unasked answer; unasked answer only; pass + unasked only | history row A12; A12-only; pass + A12-only (L-S2) | the end-of-task class of Section 4.3 |
| tests of version 1.2 | W6-R, W7-X, W7-A, W7-S, W8-S, W9-V, W10-T, L-S2 | test names in `evidence/LINES.md` |
| KL-tools-3 | V5tf (W11-F) | KL-tools with 29 projections back at the shipped widths; passed the long-copy gates; not shipped |
| second-fit file | V2body (a row of Table 5) | the shipped bit map with a second set of fits |
| return turn; HS\*, HT\* | miss_func return turn; histories HS\*, HT\* | the turn in which a held-back function comes back; the histories made by the shipped file and by KL-tools-3 |
| rule 1, rule 2 | fields `call`, `called_held` | no tool call; the returned function not called |
| cells of Table H1 | s0-* (the 2 x 2 and two repeats), b-* (the 80 GB card), a6-* and s3-* (stripped thinking, effort xhigh), a3-* (wordings va, vb, vc), a2-* (sampling) | cell names in `data/habits/` |
| arms of the locate step, part 1 | S+R, S+C; k-qkv, k-gate, k-sso, k-down, k-up (cells s1-*, s2-*) | the shipped file with the common raises, the common cuts, or one kind of them |
| arms of Table H2, in table order | L1a, L1b, L1c, AS, FF, LO, HI, Kqkv, Kag, Ksso, Katt (cells l1-*, l2-*, l3-*) | tensor copies between the shipped file and the second-fit file |
| the official weights of Inkling 2 Mini, in Section 4.10 | FULL (the record), FP (the confirm) | the official NVFP4 / MXFP8 release, run as Unsloth's UD-Q8_K_XL file (an exact copy of the release, E4.10) |
| first-call arms | P1 (M2), P2 (UD-Q2_K_XL in our engine), FP, R1, C1, C2, FPR; PB1, PB2 (the probe); TW1, TW2 (the cross-over: M2 weights, the 2-bit file's weights) | the arms of the first-call confirm and of its two probes |
| studies of version 1.3 | return-turn hunt (steps 0-3, amendments A1-A8; lines V-1, V-2, P-1, S-1, W-a, W-b, W-c); Inkling turn split; first-call confirm (lines L1-L3, amendments A1-A4); blind recount | study names in `evidence/LINES.md` |
| seed twins | TW-a, TW-b, TW-c (the fits); S-TWa, S-TWb, S-TWc; V-TWa, V-TWb, V-TWc | three new fits of the attention and linear-attention kinds (208 projections) with new seeds; the shipped file with each (S), the second-fit file with each (V) |
| the graft; the reverse copy | R-AS; AS | the second-fit file with the shipped file's fits of the attention and linear-attention kinds; the shipped file with the second fits of those kinds |
| depths of the depth test | D0, D32, D117 | no filler; about 30,000 prompt tokens; about 118,000 prompt tokens |
| seeds 104 and 105 of the first call | P1b, P2b, FPb | the later runs of the arms P1, P2 and FP |
| block-type read; serving-side test | two block-read arms (M2 weights, the 2-bit file's weights); SA-U, SA-M (first call), SB-d, SB-r (full runs: drop, return) | the reads of Section 4.10 on what the client receives |
| families of fits | family S (shipped, S-TWa, S-TWb, S-TWc), family F (V5tf, F-TWa, F-TWb, F-TWc) | a file read as four draws of the fits of one group of 208 projections; F-TWx = KL-tools-3 with a new fit of the group at its own widths |
| absence belief; asks first | class A; class Q (classes N, O, W, H are the other replies) | the classes of the reply classifier: the reply says that the tool is absent; the reply names the tool and asks before it acts |
| the larger development set | DEV2 (cells d2-*, d2live-*, d2strip-*) | the development half of the second private set: 300 entries |
| rows with one tool declared | TD-F (official weights), TD-M (M2), TD-U (public 2-bit file) | the first call with one code tool in the request |
| native tool-call check | FP (official weights), OURS (M2), UQ2 (public 2-bit file) | BFCL v3, four single-turn AST categories, the tools of each entry declared |
| tool rule; DEV, HELD-OUT | rule r1 (`layer/tool-rules.txt` of release v1.2.3, sha256 71b111e3...; switch `KINTSUGI_TOOL_RULES`); the telecom split of the fix study | the 141-word rule of Section 4.10; the development half (58) and the held-out half (56) of the telecom tasks |
| arms of the fix study | D1 (effort xhigh, DEV), D2 (xhigh + r1, DEV); M = arm x (xhigh), L = arm xr1 (xhigh + r1); seeds 300 and 301; lines H1, H2 | the arms of the early-hand-over repair |
| classes of the early hand-over | class A (the user is abroad and the agent never asked), class B (a hand-over before any user-side step) | counted by keywords, for counts only |
| release guards | G1 (the return turn), G2 (BFCL single-turn AST), G3a (AppWorld request capture), G3b (BFCL multi_turn_base), G4a (identity) | the checks of release v1.2.3, rules off against on |
| three moves | act / ask / give up | the moves at a tool decision of Table H6 |
| designed fits | E3-U (FU0-FU3), E3-R (FR0-FR3), E3-P0 | the dose arms: a Hessian that protects the tool-update signal; one that releases the absence-belief directions; one draw toward the parent's states |
| shipped file in BF16's BFCL setup | K-ss (same-setup) | the 507 of Section 4.10 |
| terminal-task readings | L (time limit lifted 10x), (a) speed-scaled, (c) own limit; classes E, S, N / T, H | the readings and failure classes of the Terminal-Bench 2.1 run |
| studies of version 1.4 | seed twins (amendment lines), second sealed read (lines C, L-AS), depth test (lines D-1, D-2), families of fits (the lines on the twin spread; the family rule and its amendment; the classifier check), cost read of stripped thinking, seed amendment of the first-call confirm (line S), block-type read, serving-side test (parts D, a, a2, b), one tool declared, native tool-call check (its rule) | study names in `evidence/LINES.md` |

## Appendix B. Version history

**Version 1.5.0 (2026-12-02).** The final version of this report: it corrects version 1.4 and adds the results
of its reviews. Changes from two external reviews of version 1.4, from a review of 2026-12-02 and from the review of
the release candidate:

- Every figure takes its plotted numbers from the data at build time, and the check of the evidence repository now
  compares those numbers (recomputed) with the committed ones, so a data change without a figure change fails; a
  mutation self-test shows it. Figure 6 had its numbers typed in; a reviewer changed one observation in a copy, the
  statistic moved (+21 to +20) and the figure did not. Figure 6 now plots the exact cluster-robust interval [E10.3].
- New title: "Kintsugi: Where Average KL and Agent Totals Mislead at 2.5 Bits, and What Catches It" (version 1.3 and 1.4 had "Kintsugi: Task-Gated Repair
  Reaches Full-Precision Agent Scores at 2.5 Bits"). The new title follows the data: average KL misranks maps,
  agent totals hide single decisions, and task gates and decision-point probes catch both.
- The abstract is about 300 words; the history of the versions moved from the introduction to this appendix.
- The lineage of the shipped map (Scope), and what reaches full precision against what the task gate adds
  (Section 1, Section 4.4): four maps that no task gate chose (the uniform map, the HAWQ-style map, the KL-only winner and KL-table B) are not
  separated from BF16 at the seed level, and the shipped map is above it [E10.1, E10.2].
- Section 4.4 gives the current trade of KL-tools (above the shipped file at temperature 0, level at 1.0, the return
  turn at BF16's rate) next to the chronology of its gate.
- The repair split is told in the words of its body (the raises carry it by the line; the 13 cuts alone give +38,
  p = 0.097 [E6.5]; "both parts help" is not
  excluded).
- The tau3-bench repair: all 114 telecom tasks informed the discovery of the failure classes before the split; the 56
  held-out tasks (of the same types) were held out from drafting the rule; effort xhigh is named next to the gain and
  medium next to the BFCL cost; one-sided and two-sided p are labelled; the shared simulator seed of a run is stated.
- The return turn in the abstract under both rules, with the whole-category count of BFCL in BF16's setup.
- The tool rule on the parent (BF16, both seeds, matched): it also helps BF16, the parent model (86 to 104 of 112),
  and helps our file more (72 to 103; interaction +0.116 [+0.045, +0.188]); by the words written first the habit is
  "not separated" from the parent's; the hand-over before a user-side step is the parent's habit, about three times as common in our
  runs (descriptive: 27 against 9 of 112), and the rule's gain is larger on our file (interaction p = 0.0064) [E10.4].
- Corrections of the blind recount of v1.5 (E10.5): the hand-over counts are given over all task-runs first (the
  failed-only counts labelled); "both end level" is not a pair claim; the maps behind "level with BF16" are named, with
  the shipped map above BF16.
- tau3-bench (audit 12-01): "level in each domain" holds for the one 278-task run only; on the 56 held-out telecom
  tasks two more seeds put our file below BF16 without the rule (72 against 86 of 112, 8 against 22, exact
  two-sided McNemar p = 0.016; cross-card) [E14.5].
- Section 4.8b (new): the method applied for a lab that asked, patch 0050 for Inkling 2 Mini (the case that the
  evidence repository's README names for version 1.5) [E14.2, E14.3, E11.1].
- Corrections of a review of 12-02: the AppWorld KL-tools file has 8.1 % lower KL than the shipped file, not 7.9 %
  (7.9 % is the plain file of the same map that the recall gate read; Table 2, Figure 3 (b), Sections 1, 4.4, 4.10
  and 7) [E14.4]; the strip-thinking drop for the shipped file on fresh entries is not shown (Section 1) [E8.8]; the
  cost of stripped thinking on AppWorld: no cost is shown at two seeds, and it is not shown free (it was "not
  measured on agent tasks") [E14.1]; the four-seed first-call counts of Inkling 2 Mini name their rule (Section 4.10).
- Corrections of the review of the release candidate: the abstract says that a line written first kept the repaired
  map out of the release, and that class-level KL (not the task gate) found it; Inkling 2 Mini "is level with" its
  official weights; the tau3-bench level result is "in one run"; the shipped map above BF16 is given in both setups
  with the rows of each (+56 in the 12 GB setup [E5.2]; seed-level p = 0.014 in BF16's setup [E5.5]; it was given as
  p = 0.015 with no row); the paired counts of the held-out telecom pair without the rule have their own row, with
  the p labelled exact two-sided [E14.5]; the hand-over counts of Section 1 name their seed.
- The return-turn replay (Section 4.10): the replay agrees with the live call on call / no call (190 of 200 and 177
  of 198 units), not on the reply itself; 57 of 198 against 32 of 200 are the live counts (the replay counts of the
  same cells are 58 and 40), and p = 2.5e-4 tests the live pair [E7.2].
- The sentences on the sealed half of the private set now say that it is not reported in this document.
- Persons: contributors are named or written as "they / their" (the LookAtMyQuant author's text; the statement on
  the use of AI). Acknowledgements add Mia's AI Lab, TensorFold (Ash Hart and contributors), Jürgen Schmied,
  ajensenwaud and the vLLM team for Section 4.8b.
- New and changed rows of `evidence/EVIDENCE.md`: E10.1-E10.5, E11.1, E14.1-E14.5; E5.11 states both KL values with their
  files. Section numbers W12 and W13 are not used in this copy of the evidence table.
- The evidence repository: README.md is an index; the tables of what each script recomputes are in `REPRODUCE.md`.

*The history of the versions (moved from the introduction in version 1.5).* Version 1.2 added the mechanism of the
agent result: a reading of every failed run of the second batch, and four tests that followed from it (Section 4.3).
Version 1.3 made that reading a procedure and applied it to a second decision of the 27B model and to a second model
family (Section 4.10). Version 1.4 added the lever: for each habit, the cheapest change that moves it, and what that
change costs; it also repaired one habit outside the weights on held-out tasks, and it reported the negative result
of the first designed attempt inside the weights.

**Version 1.4 (2026-11-28).** Section 4.10 now goes from the diagnosis of a habit to its lever.
New results, each from a study made after version 1.3:

- A habit card (Table H5): for each of four habits, the cheapest lever on record, what it buys and what it costs
  [E6.9, E7.5, E7.6, E8.2-E8.6]. The procedure has five steps in two parts; the levers of step 3 were inside step 2
  of version 1.3.
- Inkling 2 Mini, two more seeds for the first-call confirm: its lines pass on the fresh pair, and a line with the
  seed as the unit passes. Over four seeds the rates are 42.6 %, 46.3 % and 10.8 % (version 1.3, two seeds: 46.3 %,
  45.1 % and 11.4 %). On four seeds the public 2-bit file is a little above the official weights by task (p = 0.020)
  and not separated from them with the seed as the unit (p = 0.64) [E8.1].
- The block that the server drops at the first call is shaped like a tool call [E8.2]. A serving-side test with a
  test proxy gives it back: the dead turns on 40 full tasks fall from 72 to 4 with no weight change; a pass gain is
  not shown, and the pass part missed its line by one task [E8.3]. A larger test with a new return rule, stopped
  early by a host fault, did not show its lines: most dead first replies go, and the return arm passed fewer tasks
  in both files (not significant) [E8.12].
- A depth test of the return turn: the shipped file and the candidate map hold their rates to about 118,000 prompt
  tokens; the misses of the second-fit file grow [E8.4].
- Seed twins: a new seed of the fits of one group moves a file's count by up to 8 misses of 230 units under rule 1
  and 11 under rule 2 [E8.5]. A second sealed read: the control failed again, so the line on four grafts was not
  read; the graft counts are a report, with a trade when the user names the function [E8.6].
- Families of fits: with four fit draws for each file on a larger development set, the gap of the candidate map
  shows in the replies that say the tool is absent (7 to 20 against 41 to 60 of 599 units). Two written size clauses
  failed it; one was amended after the read, and the sealed half of that set is its test. The general sentence of
  version 1.3, "a file that is closer to the parent has more of the parent's habit", is withdrawn by a line written
  first. After the fact, the grafts lower the replies that ask first, not the absence belief [E8.7].
- The cost of stripped thinking: free on 216 earlier tool turns of short conversations; not measured on agent tasks
  [E8.8] (version 1.5: on AppWorld no cost is shown at two seeds, pooled p = 0.35; it is not shown free [E14.1]). With one code tool declared in the request, no first reply is dead for the official weights (261 of 417
  with no tool), for M2 or for the public 2-bit file, if the client executes the tool calls [E8.9]. With the tools
  declared, M2's native calls pass as often as the official weights' on 1,000 single-turn BFCL entries (889 and
  889): no loss on the native tool channel is shown [E8.10].
- One trial of tau3-bench on the 27B release (a description in the Limitations): 203 of 278 tasks (0.730), with
  3,402 of 3,404 agent calls under 16,384 tokens, so it tests many-turn tool use with a user and not long context;
  not a leaderboard result [E8.11].
- An independent test by another lab (new Section 4.11) found that the launcher corrupts answers when the drafter is
  on and a server takes more than one request (17 of 1,164; none at one request) [E9.4]; the lab's report is not quoted
  in this version, pending the lab's permission. We found the cause (a state cell moved without its saved rollback copies) and fixed
  it in release v1.2.2; 0 of 22 of our run families had the conditions, so no published number changes [E8.13].
- A repair outside the weights, confirmed on held-out tasks (new in Section 4.10; results of 11-28): a 141-word
  general rule in the serving layer, written on the development half of the telecom tasks of tau3-bench, lifts the
  held-out half at effort xhigh from 37 to 50 of 56 (one-sided p = 0.0012) and a second seed from 35 to 53, with airline and retail level; it
  removes most hand-overs before a user-side step (all such hand-overs 10 to 2; on the failed task-runs 7 to 0). It costs BFCL multi_turn_base tasks with no user (151 to
  140), so release v1.2.3 ships it as an option that is off by default. A run of the v1.2.3 package as staged (equal to the
  published asset) with the option on: 245 of 278, labelled [E8.14, E8.15]. A new card row and a new procedure step 5 (score each lever on act, ask
  and give up, with and without a person who can act).
- The designed fits (a negative result): two fit objectives designed against the absence belief, four draws each,
  did not move it out of the spread of the base family (one raised it); the route closes at this dose. The replay is
  deterministic on one machine type (4,792 of 4,792 units) [E8.16].
- BFCL v3 multi-turn in BF16's exact setup: 507 against 461 of 800, "above BF16 in the same setup" by the words
  written first; the setup effect is not shown (+2 against the release setup) [E8.17].
- Terminal-Bench 2.1, one run with the time limit lifted (a description in the Limitations): 58 of 89; a candidate
  habit about timeouts on long shell commands, post hoc [E8.18].
- A blind recount of rows E8.1 to E8.13 by a fresh agent; its five points are fixed or stated (one unit count,
  600 to 599; a validity line's n; a scorer's error rule; both readings of an amended clause; a grouping of one
  reply) [E8.19]. On tau3-bench our file with no rule is level with BF16 on all 278 tasks (214 against 216) [E8.20]; on held-out telecom
  tasks two more seeds put it below BF16 without the rule (72 against 86 of 112, 8 against 22, exact two-sided
  McNemar p = 0.016; cross-card) [E14.5].
- Ten lines that a run missed are new in Table 10 (four from 11-28).
- The abstract, the introduction, Sections 6 to 8 and the AI-use statement now state the claim of this version:
  repair at the decision point is shown outside the weights; repair inside the weights is open.

Text changes:

- Prior work is cited where the observation is made (the introduction, the contributions and the start of Section
  4.10): other groups have reported that an agent or tool-use total hides changes in single decisions under
  quantization [ACBench; Jang et al.; Roshaan et al.; Ponrajan et al.; Mehboob et al.; Prejzner]. This paper
  claims the instrument and its record, not the observation.
- The author order of [BFCL] follows the proceedings (PMLR 267). Version 1.3 followed the BibTeX entry of the
  project page, which has another order.
- The supplement has the habit procedure as steps (`evidence/ALGORITHM.md`), a related-work section for this subject
  (`evidence/RELATED.md`), and a list of what cannot be recomputed from the evidence repository, and why (`README.md`).

**Version 1.3 (2026-11-27).** The central result is now decision-point habits (new Section 4.10), from studies made
after version 1.2:

- A procedure in four steps (detect, freeze and replay, locate, repair). This version does the first three and states
  that the fourth is open: no build of ours was made to remove a habit.
- The return turn of BFCL miss_func on the 27B model: found by a split by turn type while the totals were level
  (E7.1); a replay of one frozen call, valid by its line, with two miss rules given everywhere (E7.2); the mechanism
  (most misses say that the tool is absent) (E7.3); the parent check in one setup (E7.4); stripped thinking, effort
  and three wordings (E7.5, E7.6); sampling on three seeds (E7.7).
- The locate step: a stop line for the common changes of the candidate maps (E7.8), and tensor copies between two
  files with one bit map, reported as suggestive only, with both sets of labels (E7.9). On the development half of a
  fresh private set the control holds, the gap between the two files is not shown, one of the four leads shows again,
  and one graft arm, chosen after the look, is below both files (E7.15). One read of that arm on the sealed half did
  not confirm it: the control did not reach its line, and the graft was not below the shipped file (E7.16).
- Inkling 2 Mini: a turn split that found no class that holds the score gap (E7.10); a pre-registered confirm of a
  first-call decision on fresh tasks, with its three lines passed and the official weights as a report row (E7.11); a
  decision probe that did not locate it (E7.12); a pre-registered cross-over of the thinking, which places the
  decision at the step after the thinking (E7.18); a post hoc correction of what the decision is (the client
  receives one sentence, and the model writes the action in a second block that the server drops; E7.19); and a
  task-cost check that shows no cost in this client (E7.13).
- A blind recount of both studies by a separate agent (E7.14), and per-unit outcome files with a script that repeats
  the counts.
- The coding-agent description in the limitations has the board's later run on release v1.2 (E6.16b).
- The title is the one chosen for this version; the abstract leads with the mechanism. "Full precision" is defined
  in Section 2. The AI-use statement is
  updated. New names in Appendix A; new missed and stop lines in Table 10.

**Version 1.2 (2026-11-26).** Text and evidence. No run was made for this text; the new results come from lab runs
made after version 1.1, and the review items from a second LLM review of version 1.1:

- The title now says what the method does (it gates on tasks); class-level KL, not a task probe, found the repair.
- The temperature claim is narrowed: at temperature 0 the lead is +11 [-5, +28], and one greedy run cannot show
  whether it is smaller than at 1.0; the difference of the two leads does not keep p < 0.05 at the seed level (E6.1).
  A descriptive split of each arm's temperature-1.0 runs by its greedy result is added (Table 1b, E6.2).
- New Section 4.3: the mechanism of the lead over BF16, one end-of-task habit of the base model (the unasked answer),
  with its post hoc limits; the maps at temperature 0; reasoning effort xhigh lowers the habit on a targeted set, one
  targeted sentence does not; the coded bias stays off (E6.4, E6.6-E6.12).
- The repair split: the 8 raised projections carry the gain of KL-tools; with the band test, an interaction (E6.5).
  KL-tools on four seeds (E6.6). A held candidate, KL-tools-2 (E6.14).
- Clean numbers for two doubled shards: uniform -37 (p 0.094), head off +14 (p 0.44), head repair +15 (p 0.46); no
  verdict changes (E6.3).
- Inkling 2 Mini is named as another lineage; new Section 4.9 on readings across compressions of one base.
- Vault 9: the two early departures are damage that both files share, not damage in the new map.
- The AI-use statement is corrected: the lab, not the review, found the shared seed stream.
- A coding-agent audit is added to the limitations as a description (E6.16). The abstract is cut to about 260
  words, and this appendix holds the version history.

**Version 1.1 (2026-11-24).** A second batch of tests (17 new arms, about 14,500 more task-runs, most of them on the
harder agent split) and a correction of the statistics of versions 1.0.x. Those versions tested every AppWorld
comparison with an exact sign test over task-runs; Section 4.1 shows that the task-runs of one seed share one random
stream, so those p-values were overstated. Under the seed-level method:

- Keep p < 0.05: shipped above BF16 on the harder split at temperature 1.0 (four seeds); the same file above BF16 in
  BF16's setup; KL-tools above the KL-only winner; the KL-only winner and KL-table B below the shipped file; our
  Inkling build above the public 2-bit file with the setup equal; the shipped file above the naive 2-bit file. The
  three tests of the stop rule of version 1.0 keep their verdicts at their family alpha of 0.0167 (the two AppWorld
  tests have seed-level p = 0.0056 and 0.0078) [E5.1, E5.28].
- Do not keep it: the losses of the uniform and the HAWQ-style maps on the harder split (Section 4.4); the partial
  recovery of one flip map (Section 4.4); and three results on the selection seeds that versions 1.0.x already
  reported as not replicated or withdrawn (the loss of the KL-only winner there, p 0.019 at the task level and 0.13
  at the seed level; the lead of 21 over BF16, 0.0025 and 0.057; a public head-to-head, 0.0079 and 0.090) [E5.28].

Version 1.1 also replaced the scope sentence of version 1.0.3 (the method found and repaired damage in context), made
the Inkling headline a task result in place of a KL ratio (a uniform map at the same bytes keeps 93 % of the KL gap),
named the measured LookAtMyQuant file exactly, and corrected one error of the record (KL-table B has two cuts against
the shipped map, not one).

**Versions 1.0-1.0.3 (2026-11-23).** The first public version (1.0) with the three tests of the stop rule; then
presentation fixes (1.0.1), text corrections against the held-out recall test (1.0.2) and a scope statement (1.0.3).
No result changed in 1.0.1-1.0.3. `CHANGELOG.md` of the evidence repository gives each item.
