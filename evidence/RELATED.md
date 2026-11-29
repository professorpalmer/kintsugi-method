# Related work (verified citations)

Status: draft in the private repo, 2026-11-21 (cleared for a public version); section 9 added 2026-11-22. Every entry below was checked on 2026-11-21 against the arXiv, proceedings or
project page given (title, authors, year, venue). Where a venue could not be confirmed, the entry says "preprint".
Software without a paper is cited as software, with its URL and the date we read it. Section 10 was added on 2026-11-27 for the
decision-point habits (paper v1.4); each of its entries was opened that day on the page that it names.

Each entry ends with one sentence on how our method differs ("Ours:").

## 1. Sensitivity-based mixed precision

1. **HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision.** Zhen Dong, Zhewei Yao, Amir Gholami,
   Michael W. Mahoney, Kurt Keutzer. ICCV 2019. https://arxiv.org/abs/1905.03696
   Picks each layer's precision from its Hessian spectrum (top eigenvalue).
   Ours: we do not rank layers by a curvature score; our closest analogue (a Hessian-weighted per-projection fit error,
   V3b) gave +36.7 % KL at equal size, and we rank by measured effects on the output and on task probes instead.
2. **HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks.** Zhen Dong, Zhewei Yao, Daiyaan Arfeen,
   Amir Gholami, Michael W. Mahoney, Kurt Keutzer. NeurIPS 2020. https://arxiv.org/abs/1911.03852 ;
   https://papers.nips.cc/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html
   Uses the average Hessian trace as the sensitivity.
   Ours: sensitivity is measured end to end (KL per MiB and recall margins per MiB, one group flipped at a time), and
   the two rankings disagree on which groups are safe.
3. **HAWQ-V3: Dyadic Neural Network Quantization.** Zhewei Yao, Zhen Dong, Zhangcheng Zheng, Amir Gholami, Jiali Yu,
   Eric Tan, Leyuan Wang, Qijing Huang, Yida Wang, Michael W. Mahoney, Kurt Keutzer. ICML 2021 (PMLR 139).
   https://arxiv.org/abs/2011.10680 ; https://proceedings.mlr.press/v139/yao21a.html
   Solves bit allocation as an integer linear program under size and latency limits.
   Ours: the allocation is a constrained choice too, but every candidate must also pass task lines written before the
   run; a better objective value is not enough to ship.
4. **SqueezeLLM: Dense-and-Sparse Quantization.** Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li,
   Sheng Shen, Michael W. Mahoney, Kurt Keutzer. ICML 2024 (PMLR 235). https://arxiv.org/abs/2306.07629
   Sensitivity-weighted non-uniform codes plus a sparse full-precision part for outliers.
   Ours: we keep the codec fixed (trellis K2 / K3) and move whole projections between widths; the question is where,
   judged by tasks.
5. **SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression.** Tim Dettmers, Ruslan Svirschevski,
   Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, Dan Alistarh.
   ICLR 2024. https://arxiv.org/abs/2306.03078
   Keeps outlier weights at higher precision; judged mainly by perplexity.
   Ours: we show cases where lower average error (KL, perplexity, NLL by depth) coexists with task loss, so perplexity
   is used as a gate input, not a target.
6. **Unsloth Dynamic 2.0 GGUFs.** Unsloth AI. Blog and documentation, 2025-04-24. https://unsloth.ai/blog/dynamic-v2 ;
   https://docs.unsloth.ai/basics/unsloth-dynamic-2.0-ggufs
   Chooses a llama.cpp quant type per layer and reports mean KL divergence as the main quality metric.
   Ours: we use their UD-Q2_K_XL files as baselines; our maps are lower in KL on Inkling and our runtime / map
   choices are gated by recall and agent tasks, not by KL alone.
7. **LookAtMyQuant.** ShinMegamiBoson. Software (MIT), https://github.com/ShinMegamiBoson/lookatmyquant (read
   2026-11-21; Inkling files on Hugging Face under shinmegamiboson/, Apache-2.0). The file that we measured is the
   8.9 GB pack at Hugging Face revision 1318b804e687 (2026-11-21; 8,874,213,027 B). A newer 8.9 GB file exists
   (revision 6a953d2d1787 of 2026-11-23, code at GitHub commit 826e5dde); we did not measure it, and no sentence here
   applies to it. The author's README (commit 92bb52d) lists eight ideas taken from the Kintsugi repositories, among them per-class KL on chat-templated text and dense expert Hessians.
   Measures how much each stored piece degrades the output, then picks a code per piece under a size budget, with a
   distillation fine-tune of the small tensors.
   Ours: we found the allocation of the old file (M5) does not transfer to our codes (+43 % KL), and the old file is
   equal to ours on average KL but worse on long contexts and copy rows; we choose with task probes and confirm on
   held-out data. Three of our golden documents are copies of public text that is in that project's calibration
   text; the comparison holds without them (EVIDENCE E5.25).
8. **L0xRE-V2-27b-Low.** YourHighnessLA. Hugging Face model release, 2026.
   https://huggingface.co/YourHighnessLA/L0xRE-V2-27b-Low (card licence: "qwen-research-terms-derivative", no text
   shown; noted in the paper's data and licence statement).
   The 400 per-projection bit choices that Kintsugi-27B ships unchanged.
   Ours: we did not invent this allocation; our contribution on Qwen is the gate set that rejected every lower-KL
   map we built (V3s2, V5a-V5t, task-damage candidates).

8a. **escha-mlx (Escha W2 format).** Escha Labs. Software (Apache-2.0), https://github.com/EschaLabs/escha-mlx.
    EXL3 code with Hadamard input / output scales; our converter computes its codec tables with this reference.
    Ours: the format we store our fits in; not our contribution.
8b. **llama.cpp-escha.** Ajay9o9. Software (MIT), https://github.com/Ajay9o9/llama.cpp-escha.
    The Escha op for ggml (CPU and CUDA) that our engine port starts from.
    Ours: our engine builds on it; not our contribution.

## 2. Post-training weight quantization

9. **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** (ICLR title: "OPTQ: Accurate
   Quantization for Generative Pre-trained Transformers"). Elias Frantar, Saleh Ashkboos, Torsten Hoefler,
   Dan Alistarh. ICLR 2023. https://arxiv.org/abs/2210.17323
   One-shot second-order (Hessian-based) weight quantization.
   Ours: we use an existing second-order quantizer (exllamav3) as a black box; the method is about what to do after
   the fits.
10. **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.** Ji Lin, Jiaming Tang, Haotian
    Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han. MLSys 2024.
    https://arxiv.org/abs/2306.00978
    Protects salient channels found from activation statistics.
    Ours: salience is defined by the tasks users run (recall at depth, agent work), measured per group, not by
    activation magnitude.

## 3. Incoherence processing and trellis codes

11. **QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks.** Albert Tseng, Jerry Chee,
    Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa. ICML 2024 (PMLR 235). https://arxiv.org/abs/2402.04396 ;
    https://proceedings.mlr.press/v235/tseng24a.html
    Randomized Hadamard incoherence + E8 lattice codebooks.
    Ours: not a codec paper; our fits inherit the Hadamard input / output scales of this line through EXL3.
12. **QTIP: Quantization with Trellises and Incoherence Processing.** Albert Tseng, Qingyao Sun, David Hou,
    Christopher De Sa. NeurIPS 2024. https://arxiv.org/abs/2406.11235
    Trellis-coded quantization with compute-based Gaussian codes; the codec family we use.
    Ours: we take the codec as given and study allocation and runtime settings on top of it.
13. **ExLlamaV3 / EXL3.** turboderp. Software (MIT), https://github.com/turboderp-org/exllamav3 (format notes in
    doc/exl3.md; read 2026-11-21). A QTIP variant with its own regularization and packing, and the `quantize_exl3`
    quantizer that made every fit in this paper.
    Ours: we use EXL3 fits (K2, K3) as the fit library; no change to the codec.

## 4. K/V-cache quantization

14. **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.** Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen
    Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu. ICML 2024 (PMLR 235).
    https://arxiv.org/abs/2402.02750
    Per-channel keys, per-token values, a full-precision recent window.
    Ours: we do not propose a K/V codec; we choose among existing types per cache class (global vs sliding-window)
    by a KL / top-1 line, and spend precision where it costs little memory.
15. **KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization.** Coleman Hooper, Sehoon Kim,
    Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami. NeurIPS 2024.
    https://arxiv.org/abs/2401.18079
    Per-channel, pre-RoPE, non-uniform K/V codes; judged by perplexity.
    Ours: our K/V choice is checked by KL at depth and then by recall at 64k-245k with the shipped launcher.

## 5. Long-context recall evaluation

16. **Needle In A Haystack: pressure testing LLMs.** Greg Kamradt. Software, 2023.
    https://github.com/gkamradt/LLMTest_NeedleInAHaystack
    Plants a fact at different depths and asks for it.
    Ours: our needle set is the same idea; we add exact code copies and teacher-forced margins on the gate's own
    prompt, which turn a pass / fail item into a continuous, deterministic score.
17. **RULER: What's the Real Context Size of Your Long-Context Language Models?** Cheng-Ping Hsieh, Simeng Sun, Samuel
    Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, Boris Ginsburg. COLM 2024.
    https://arxiv.org/abs/2404.06654
    Shows that vanilla needle tests are easy and adds multi-needle, tracing and aggregation tasks.
    Ours: we agree that easy items lack power (our wide probes passed a map that lost a needle); we use RULER-type
    breadth as a gap, not yet as a gate.
18. **Lost in the Middle: How Language Models Use Long Contexts.** Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin
    Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang. TACL 12, 2024. https://arxiv.org/abs/2307.03172
    Recall depends on position in the context.
    Ours: we place needles at evenly spaced depths; we do not study position effects.

## 6. Evaluating compressed models beyond the average

19. **Accuracy is Not All You Need.** Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, Ramachandran Ramjee. NeurIPS 2024.
    https://arxiv.org/abs/2407.09141
    Aggregate accuracy hides "flips"; proposes flips and KL divergence as distance metrics.
    Ours: closest in spirit, but we disagree on one point: they recommend KL (with flips) as the metric; at about 2.5
    bits KL misranked our maps on recall at depth, so KL is one gate among several, and we repair at the layer level
    (see "Disagreement with Dutta et al." in section 9).
20. **Compressing LLMs: The Truth is Rarely Pure and Never Simple.** Ajay Jaiswal, Zhe Gan, Xianzhi Du, Bowen Zhang,
    Zhangyang Wang, Yinfei Yang. ICLR 2024. https://arxiv.org/abs/2310.01382
    LLM-KICK: perplexity is a weak yardstick for compressed models; task suites reveal losses.
    Ours: we put task probes inside the allocation loop (diagnose, locate, repair), not only in the final evaluation.
21. **How Does Quantization Affect Multilingual LLMs?** Kelly Marchisio, Saurabh Dash, Hongyu Chen, Dennis Aumiller,
    Ahmet Ustun, Sara Hooker, Sebastian Ruder. Findings of EMNLP 2024. https://arxiv.org/abs/2407.03211
    Automatic metrics understate harm; non-Latin scripts are hit hardest.
    Ours: consistent with our one non-English long-chat document (doc 529) and the +153 % multilingual KL of M5; we
    use such documents as named checks.
22. **Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models.** Ruikang Liu et al. COLM 2025.
    https://arxiv.org/abs/2504.04823
    Low bit widths hurt hard reasoning tasks more.
    Ours: task-specific damage again; we localize it to layer groups instead of reporting it per method.
23. **"Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization.** Eldar Kurtic et al.
    ACL 2025. https://arxiv.org/abs/2411.02355
    Large-scale evaluation of 4-8 bit formats; most are near-lossless on standard suites.
    Ours: we work at about 2.5 bits per weight, where damage is real and local, and on one 12 GB card.

## 7. Selection bias, the winner's curse and held-out confirmation

24. **Anomalies: The Winner's Curse.** Richard H. Thaler. Journal of Economic Perspectives 2(1):191-202, 1988.
    https://doi.org/10.1257/jep.2.1.191
    The winning bid in a common-value auction tends to overpay.
    Ours: the same effect on a benchmark: the map chosen as best on AppWorld seeds 100 / 101 scored 8 fewer on fresh
    seeds, and its gap to BF16 went from +21 to +1.
25. **On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.** Gavin C. Cawley,
    Nicola L. C. Talbot. JMLR 11:2079-2107, 2010. https://www.jmlr.org/papers/v11/cawley10a.html
    A noisy selection criterion over-fits and biases the reported score of the chosen model.
    Ours: an instance in LLM quantization, with the fix applied (fresh seeds, the same harness, the claim withdrawn).
26. **Do ImageNet Classifiers Generalize to ImageNet?** Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt, Vaishaal
    Shankar. ICML 2019 (PMLR 97). https://arxiv.org/abs/1902.10811
    New test sets show accuracy drops, mostly not from adaptive over-fitting.
    Ours: our fresh-seed rerun is a small version of a replication test set; with n = 2 seed pairs we cannot split
    selection bias from seed noise, and we say so.
27. **The reusable holdout: Preserving validity in adaptive data analysis.** Cynthia Dwork, Vitaly Feldman, Moritz Hardt,
    Toniann Pitassi, Omer Reingold, Aaron Roth. Science, 2015. https://cis.upenn.edu/~aaroth/reusable.html ;
    technical version https://arxiv.org/abs/1506.02629
    Reusing a holdout adaptively breaks its guarantees unless access is controlled.
    Ours: we use the simplest control: a fresh evaluation set used once, after selection is closed.

## 8. Statistics, benchmarks and architecture

28. **Statistical Significance Tests for Machine Translation Evaluation.** Philipp Koehn. EMNLP 2004.
    https://aclanthology.org/W04-3250/
    Paired bootstrap resampling. Ours: we use the paired bootstrap over documents for KL and the exact sign test on
    discordant pairs for task counts.
29. **AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents.** Harsh Trivedi,
    Tushar Khot, et al. ACL 2024. https://arxiv.org/abs/2407.18901
    Our agent benchmark (test_normal, 168 tasks).
30. **Evaluating Large Language Models Trained on Code.** Mark Chen et al. arXiv preprint, 2021.
    https://arxiv.org/abs/2107.03374
    HumanEval; saturated for every file we built (158-162 / 164), so we use it as a health gate only.
31. **Gated Delta Networks: Improving Mamba2 with Delta Rule.** Songlin Yang, Jan Kautz, Ali Hatamizadeh. ICLR 2025.
    https://arxiv.org/abs/2412.06464
    The linear-attention (GDN) layer type of the dense hybrid model we compress.

## 9. Added 2026-11-22 after an adversarial review by an LLM assistant (each checked on 2026-11-22 on the arXiv / proceedings page given)

32. **EvoPress: Accurate Dynamic Model Compression via Evolutionary Search.** Oliver Sieberling, Denis Kuznedelev,
    Eldar Kurtic, Dan Alistarh. ICML 2025 (arXiv comment "ICML camera-ready"). https://arxiv.org/abs/2410.14649
    Searches non-uniform per-block / per-layer compression levels under a global target with an evolutionary search.
    Ours: also a search over per-group widths, but a candidate is judged by task probes and pre-written lines as well,
    and a held-out confirmation decides what is claimed.
33. **KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM
    Inference.** Xing Li, Zeyu Xing, Yiming Li, Linping Qu, Hui-Ling Zhen, Wulong Liu, Yiwu Yao, Sinno Jialin Pan,
    Mingxuan Yuan. ICML 2025. https://arxiv.org/abs/2502.04420
    Offline multi-objective search for a key / value precision pair per layer; finds keys generally more sensitive.
    Ours: our K/V choice is per cache class (global vs sliding-window) of a looped MoE, chosen by a KL line and then
    checked on recall at 64k-245k; our blanket-type ablation found no recall difference.
34. **Does quantization affect models' performance on long-context tasks?** Anmol Mekala, Anirudh Atmakuru, Yixiao
    Song, Marzena Karpinska, Mohit Iyyer. EMNLP 2025 (to appear per arXiv). https://arxiv.org/abs/2505.20276
    8-bit quantization barely changes long-input task accuracy; 4-bit methods can lose a lot, by method, model and task.
    Ours: we work at about 2.5 bits and measure recall at 117k-245k with teacher-forced margins, per bit map.
35. **HAQ: Hardware-Aware Automated Quantization with Mixed Precision.** Kuan Wang, Zhijian Liu, Yujun Lin, Ji Lin,
    Song Han. CVPR 2019. https://arxiv.org/abs/1811.08886
    Reinforcement learning picks per-layer bit widths with feedback from the target hardware.
    Ours: the per-group choice is made from measured output and task effects at fixed bytes, not from a learned policy.
36. **MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and
    Affinity Guidance.** Xing Hu, Zhixuan Chen, Dawei Yang, et al. ICML 2025 (PMLR 267). https://arxiv.org/abs/2505.03804
    Calibration that covers every expert, and an expert-sample affinity term in the quantization error.
    Ours: we did not change the quantizer for the MoE; we chose which expert matrices get 3 bits by KL on a golden set.
37. **EAC-MoE: Expert-Selection Aware Compressor for Mixture-of-Experts Large Language Models.** Yuanteng Chen,
    Yuantian Shao, Peisong Wang, Jian Cheng. ACL 2025 (long). https://arxiv.org/abs/2508.01625 ;
    https://aclanthology.org/2025.acl-long.633
    Low-bit quantization shifts the router's expert choice; a router calibration (and expert pruning) repairs it.
    Ours: a router shift is one possible reason for our Inkling copy-row KL result; we did not measure router choices.
38. **The preregistration revolution.** Brian A. Nosek, Charles R. Ebersole, Alexander C. DeHaven, David T. Mellor.
    PNAS 115(11):2600-2606, 2018. https://doi.org/10.1073/pnas.1708274114
    Fix the question and the analysis before the outcome is seen, to keep prediction apart from postdiction.
    Ours: our "lines written before the run" are informal preregistration in a private record with timestamps, not a
    registry; we list every line that was missed.
39. **NeurIPS 2021 Workshop on Pre-registration in Machine Learning (Preface).** Samuel Albanie, Joao F. Henriques,
    Luca Bertinetto, Alex Hernandez-Garcia, Hazel Doughty, Gul Varol. PMLR 181, 2022.
    https://proceedings.mlr.press/v181/albanie22a.html
    A review model in which the protocol is reviewed before the results exist.
    Ours: the same discipline applied inside one project, without external review of the protocol.

**Disagreement with Dutta et al. (entry 19).** They recommend distance metrics (KL divergence and flips) next to
accuracy for evaluating compressed models. We agree that KL belongs in the evaluation, but not as the selection
criterion at about 2.5 bits: in our study maps with 7-11 % lower KL lost recall at depth (Table 1 of the draft). The
held-out tests decide how far this goes (see evidence/LINES.md; record section STOP RULE): if they find no task loss, the honest reading is
that KL misranked recall items in our gate set but did not cost tasks on held-out data.

## 10. Added 2026-11-27 for decision-point habits (paper v1.4; each entry checked on 2026-11-27 on the page given)

Every entry of this section was opened on the day named, on the page given, and its title, authors, year and venue
were read there. Where the page names no venue, the entry says "arXiv preprint". Nothing in this section is from
memory alone.

### 10.1 Changes from quantization that a total hides

40. **Can Compressed LLMs Truly Act? An Empirical Evaluation of Agentic Capabilities in LLM Compression.** Peijie
    Dong, Zhenheng Tang, Xiang Liu, Lujun Li, Xiaowen Chu, Bo Li. ICML 2025 (arXiv comment "Accepted by ICML2025 as
    Poster"). https://arxiv.org/abs/2505.19433
    A benchmark of agentic abilities under quantization and pruning: 4-bit quantization keeps workflow generation and
    tool use within 1-3 %, and real-world application accuracy drops by 10-15 %.
    Ours: we work at about 2.5 bits on one model at a time, and we go below the capability class to one decision at
    one turn type, with a replay of the frozen call and the parent weights in one setup.
41. **Flat Score, Amplified Failures: How the Error Budget Masks Damage in Quantized LLM Agents.** Jiwon Jang, Kisu
    Yang, Heuiseok Lim, Hyunwoo Park. arXiv preprint, 2026. https://arxiv.org/abs/2607.27275
    Under 4-bit quantization the task score of an agent benchmark stays flat while the agents make more of the
    tool-name errors that the full-precision model already makes; the benchmark's error budget hides it.
    Ours: the same reading (a total hides a change in the rate of an error of the parent), found from the other
    side: at one turn type our 2.47-bit build makes the parent's error less often, and we test where the rate comes
    from by tensor copies.
42. **Compression Breaks Discipline: Quantization Increases Missed Tool Calls in Small Language Models, but Not
    Mid-Size Ones.** Muhammad Roshaan, Muhammad Aaliyan, Saifullah Bin Zubair. Poster at the NeurIPS 2026 workshop
    "SLM-Agents: 1st Workshop on SLMs for Agentic Systems". https://neurips.cc/virtual/2026/171153
    4-bit quantization raises missed required tool calls in a 1.7B model (6.0 % to 17.3 %) and not in a 4B model.
    Ours: the closest result to our return-turn miss; we count the miss on a frozen history under two miss rules,
    for a 27B model at about 2.5 bits, and the direction in our files is not one direction (the shipped build misses
    less than the parent, and our candidate maps miss as often as the parent).
43. **Right Tool, Wrong Arguments: Permission Drift in Quantized Tool-Calling LLMs.** Sivadinesh Ponrajan, Monik Raj
    Behera, Thorsteinn S Rögnvaldsson, Prayag Tiwari. Poster at the NeurIPS 2026 workshop "Who Verifies the Agents?
    Toward Reliable Agent Development". https://neurips.cc/virtual/2026/173065
    Aggregate function-calling scores stay stable at 4 bits while up to 13.5 % of the single decisions change, some
    of them across a permission boundary.
    Ours: also per-decision changes under a stable total; we read one decision type (a returned tool that is not
    called) and add levers, a parent control and a locate step.
44. **Beyond Accuracy: How Quantization Affects Coding Agents.** Areej Mehboob, Muhammad Ali Shafique, Muhammad Usman
    Qadeer, Hamza Farooq. NeurIPS 2026 Workshop on Small Language Models for Agentic Systems (arXiv comment).
    https://arxiv.org/abs/2611.02368
    4-bit quantization leaves the final accuracy of coding agents without a significant loss and changes the solve
    paths, the tool use and the failure modes.
    Ours: the same point for agent benchmarks; our coding evidence is a description of single runs only, and our
    measured work is on tool-return and first-call decisions.
45. **Quantization Thresholds Replicate, Failure Modes Do Not: A Three-Model Study of Agentic Tool Use in Polish from
    8-bit to 2-bit.** Jakub Prejzner. arXiv preprint, 2026. https://arxiv.org/abs/2609.32042
    Three models lose agentic tool use between 3 bits and 2 bits, with different failure patterns for each model;
    some smaller results do not hold under a multiplicity correction.
    Ours: we work inside that range (2 and 3 bits per projection) and ask which projections hold a decision; we also
    report our tests without a correction and say so.
46. **Decoding Compressed Trust: Scrutinizing the Trustworthiness of Efficient LLMs Under Compression.** Junyuan Hong,
    Jinhao Duan, Chenhui Zhang, Zhangheng Li, Chulin Xie, Kelsey Lieberman, James Diffenderfer, Brian Bartoldson, Ajay
    Jaiswal, Kaidi Xu, Bhavya Kailkhura, Dan Hendrycks, Dawn Song, Zhangyang Wang, Bo Li. ICML 2024 (arXiv comment
    "Accepted to ICML'24"). https://arxiv.org/abs/2403.15447
    Compression changes trust dimensions that task accuracy does not show; moderate quantization can improve some,
    and 3-bit quantization lowers them.
    Ours: a behaviour that moves under compression in either direction; ours is an agent decision, counted by replay.
47. **Characterising Bias in Compressed Models.** Sara Hooker, Nyalleng Moorosi, Gregory Clark, Samy Bengio, Emily
    Denton. arXiv preprint, 2020. https://arxiv.org/abs/2010.03058
    Pruning and quantization keep the top-line accuracy and put large errors on a small subset of examples.
    Ours: the same structure for agent turns: the change sits in one turn type, and we give a procedure to find it.
48. **A Comprehensive Evaluation of Quantization Strategies for Large Language Models.** Renren Jin, Jiangcun Du,
    Wuwei Huang, Wei Liu, Jian Luan, Bin Wang, Deyi Xiong. Findings of ACL 2024 (arXiv comment "ACL 2024 Findings").
    https://arxiv.org/abs/2402.16775
    4-bit models are close to the unquantized ones, and perplexity can serve as a proxy on most of their benchmarks.
    Ours: at about 2.5 bits the average error did not rank our maps on agent work, and one decision moved by a wide
    margin with the lower-KL file further from its parent.

### 10.2 Tool-use and function-calling evaluation

49. **The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language
    Models.** Shishir G. Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, Joseph E.
    Gonzalez. ICML 2025, PMLR 267:48371-48392. https://proceedings.mlr.press/v267/patil25a.html
    (The author order is that of the proceedings page and of the conference page. The BibTeX entry on the project
    page, https://gorilla.cs.berkeley.edu/leaderboard.html, puts Ji before Yan.)
    The benchmark of our return-turn study (v3 multi-turn, category miss_func).
    Ours: we do not add a benchmark; we split its multi-turn category by turn type and replay one turn.
50. **tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.** Shunyu Yao, Noah Shinn, Pedram
    Razavi, Karthik Narasimhan. arXiv preprint, 2024. https://arxiv.org/abs/2406.12045
    Multi-turn agent tasks with a simulated user, domain tools and policy rules, and a reliability measure over
    repeated trials (pass^k).
    Ours: we also count over repeats (seeds) and treat the runs of one seed as a cluster; our unit is one frozen
    decision, not a whole task.
51. **ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs.** Yujia Qin, Shihao Liang, Yining
    Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Lauren Hong, Runchu
    Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, Maosong Sun. arXiv preprint, 2023.
    https://arxiv.org/abs/2307.16789
    A tool-use instruction dataset over real APIs, a search-based reasoning method and an automatic evaluator.
    Ours: we evaluate compressed files of one model on existing benchmarks and train nothing.
52. **ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities.** Jiarui
    Lu, Thomas Holleis, Yizhe Zhang, Bernhard Aumayer, Feng Nan, Felix Bai, Shuang Ma, Shen Ma, Mengyu Li, Guoli Yin,
    Zirui Wang, Ruoming Pang. arXiv preprint, 2024. https://arxiv.org/abs/2408.04682
    Tool use with a world state that the calls change, dependencies between tools, a simulated user and checkpoints
    inside a dialogue.
    Ours: the return turn is a state change of the tool list itself; we hold the dialogue fixed and vary the file.
53. **MINT: Evaluating LLMs in Multi-turn Interaction with Tools and Language Feedback.** Xingyao Wang, Zihan Wang,
    Jiateng Liu, Yangyi Chen, Lifan Yuan, Hao Peng, Heng Ji. ICLR 2024 (arXiv comment). https://arxiv.org/abs/2309.10691
    Tasks solved over several turns with tools and with feedback in natural language.
    Ours: our wording ladder is a controlled form of feedback at one turn: one user line changes, and the history
    stays byte-equal.
54. **When2Call: When (not) to Call Tools.** Hayley Ross, Ameya Sunil Mahabaleshwarkar, Yoshi Suhara. NAACL 2025,
    pages 3391-3409. https://aclanthology.org/2025.naacl-long.174
    A benchmark of the decision to call a tool, to ask, to decline or to answer without one.
    Ours: the return turn is the mirror case: the tool is now there, and the model still declines; we measure how
    that rate moves between compressed files of one model.
55. **Can Tool-augmented Large Language Models be Aware of Incomplete Conditions?** Seungbin Yang, ChaeHun Park, Taehee
    Kim, Jaegul Choo. arXiv preprint, 2024. https://arxiv.org/abs/2406.12307
    Models often call tools when the right tool is missing or the information is not enough.
    Ours: the turn before our return turn is this case (a held-back tool); our habit is at the next turn, when the
    tool comes back.

### 10.3 Multi-turn tool state and beliefs that the context has overtaken

56. **Towards Reliable Benchmarking: A Contamination Free, Controllable Evaluation Framework for Multi-step LLM
    Function Calling.** Seiji Maekawa, Jackson Hassell, Pouya Pezeshkpour, Tom Mitchell, Estevam Hruschka. ICLR 2026
    (arXiv comment). https://arxiv.org/abs/2509.26553
    Generated multi-step function-calling tasks; strong models make valid calls and carry wrong or outdated argument
    values across steps, and a restatement of the values helps.
    Ours: an outdated belief about the tool list, not about an argument value; our generated private set has the
    same purpose (no contamination) and a sealed half.
57. **LLMs Get Lost In Multi-Turn Conversation.** Philippe Laban, Hiroaki Hayashi, Yingbo Zhou, Jennifer Neville.
    arXiv preprint, 2025. https://arxiv.org/abs/2505.06120
    Models do worse over several turns than in one turn: they make early assumptions, rely on them and do not
    recover.
    Ours: the mechanism that our misses state in words (the model keeps its earlier view of its tools); we show that
    the rate of it differs between compressed files and falls when the thinking of earlier turns is stripped.
58. **Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts.**
    Jian Xie, Kai Zhang, Jiangjie Chen, Renze Lou, Yu Su. ICLR 2024 (Spotlight; arXiv comment).
    https://arxiv.org/abs/2305.13300
    When external evidence conflicts with what a model holds, the model can accept it, and it also shows a strong
    confirmation bias.
    Ours: the conflict in our turn is between the model's own earlier statements in the dialogue and the new tool
    block; we measure it as a miss rate on a frozen call.
59. **Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents.** Peigui Qi, Kunsheng Tang, Yide
    Song, Weiming Zhang, Nenghai Yu. arXiv preprint, 2026. https://arxiv.org/abs/2610.04409
    A fix for tool-selection errors in one tool configuration raises them in others; the cause is a conflict between
    the model's built-in tool tendencies and the current configuration.
    Ours: our records show the same kind of trade between files (fewer misses of one kind, more of another), and we
    list it as an open question for any repair.
60. **Callability Is Not Operability: Controlled Interface Interventions for LLM Agents.** Zihao Wang. arXiv preprint,
    2026. https://arxiv.org/abs/2608.23628
    A valid tool call can still leave an agent without the information for its next step; the paper varies only the
    tool interface, with the task, the model and the failure held fixed.
    Ours: our serving check is the same design on the reply side: we hold the model fixed and ask what the server
    returns of what the model wrote.

### 10.4 Seeds, error bars and held-out checks in agent evaluation

61. **Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations.** Evan Miller. arXiv preprint,
    2024. https://arxiv.org/abs/2411.00640
    Treats evaluations as experiments: uncertainty to quantify, models to compare and designs to plan.
    Ours: the same view, applied to agent runs: the runs of one seed share one random stream and are one cluster
    (found in our own data), and our rule R8 plans the size of a habit set from the effect.
62. **AI Agents That Matter.** Sayash Kapoor, Benedikt Stroebl, Zachary S. Siegel, Nitya Nadgir, Arvind Narayanan.
    arXiv preprint, 2024. https://arxiv.org/abs/2407.01502
    Agent benchmarks have weak held-out sets and no standard evaluation, so reported gains can be overfit.
    Ours: a sealed half that is read once, with lines written first, inside one project; our one sealed read did not
    confirm the lead of the development half, and we report it.
63. **Deep Reinforcement Learning that Matters.** Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina
    Precup, David Meger. AAAI 2018 (arXiv comment). https://arxiv.org/abs/1709.06560
    Reported results vary widely with seeds and non-determinism; without significance measures, gains cannot be told
    from noise.
    Ours: the same problem at two levels: the seed of an agent run, and the seed of a fit (one fit per file is one
    draw; rule R9).
64. **Deep Reinforcement Learning at the Edge of the Statistical Precipice.** Rishabh Agarwal, Max Schwarzer, Pablo
    Samuel Castro, Aaron Courville, Marc G. Bellemare. NeurIPS 2021 (Outstanding Paper Award; arXiv comment).
    https://arxiv.org/abs/2108.13264
    With few runs, report interval estimates and robust aggregates in place of point scores.
    Ours: we report per-seed differences, a design-effect test and cluster-robust intervals for agent totals, and
    exact paired tests by entry for habit counts.

### 10.5 Localisation by patching: the closest relatives of the tensor-copy step

65. **Locating and Editing Factual Associations in GPT.** Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov.
    NeurIPS 2022 (arXiv comment). https://arxiv.org/abs/2202.05262
    Causal tracing finds the mid-layer modules that carry a fact, and a rank-one edit of those weights changes it.
    Ours: we also go from a behaviour to a group of weights, but by whole-tensor copies between two compressed files
    of one parent, not by a trace of activations; our located groups are suggestive only, and we edit nothing.
66. **Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.** Fred Zhang, Neel Nanda.
    ICLR 2024 (arXiv comment). https://arxiv.org/abs/2309.16042
    The metric and the corruption method change what activation patching localises.
    Ours: the same sensitivity in our step: our locate result depends on the miss rule, and we give both.
67. **Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small.** Kevin Wang,
    Alexandre Variengien, Arthur Conmy, Buck Shlegeris, Jacob Steinhardt. arXiv preprint, 2022.
    https://arxiv.org/abs/2211.00593
    A circuit of 26 attention heads for one behaviour, found by causal interventions.
    Ours: far coarser units (200 projections at a time) on a model at 2-3 bits; we claim a place, not a circuit.
68. **Editing Models with Task Arithmetic.** Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan,
    Ludwig Schmidt, Hannaneh Hajishirzi, Ali Farhadi. ICLR 2023 (arXiv comment). https://arxiv.org/abs/2212.04089
    The weight difference between a fine-tuned model and its base is a vector that can be added or negated to steer
    behaviour.
    Ours: our two files differ by fits of the same weights, not by training, and trellis codes cannot be added; so we
    copy whole tensors, and the question is which group carries a difference.
69. **Layer Swapping for Zero-Shot Cross-Lingual Transfer in Large Language Models.** Lucas Bandarkar, Benjamin
    Muller, Pritish Yuvraj, Rui Hou, Nayan Singhal, Hongjiang Lv, Bing Liu. ICLR 2025 (Spotlight; arXiv comment and
    journal reference). https://arxiv.org/abs/2410.01335
    Two fine-tuned models of one base are merged by a swap of their top and bottom layers.
    Ours: the nearest operation to our copy step (layers moved between two siblings of one base); we use it to
    locate and to test a graft of a habit, and our one sealed read did not confirm the graft.
70. **Are All Layers Created Equal?** Chiyuan Zhang, Samy Bengio, Yoram Singer. JMLR 2022 (arXiv comment).
    https://arxiv.org/abs/1902.01996
    Resets single layers of a trained network to their initial or random values and sorts layers into robust and
    critical.
    Ours: the same kind of test (replace the tensors of one group, measure the output) with a second fit as the
    replacement and a habit count as the measure.
71. **Revisiting Model Stitching to Compare Neural Representations.** Yamini Bansal, Preetum Nakkiran, Boaz Barak.
    arXiv preprint, 2021. https://arxiv.org/abs/2106.07682
    Joins the lower layers of one network to the upper layers of another through a small trained layer.
    Ours: our files share one parent, so no stitching layer is needed and the copy is byte-exact; that is also the
    condition that limits the step to sibling files.

**Where this version stands against 10.1.** Several groups have now reported that an agent total can hide changes
in single decisions under quantization (entries 40-45). We do not claim that observation as new. What this paper
adds is a procedure on one decision (a replay of the frozen call with validity checks, two miss rules, a parent
control in one setup, a sealed private half) at about 2.5 bits on a 27B model, a case where the compressed build shows
the parent's habit less often, and a plain record of what did not replicate.

## Positioning (one paragraph for the draft)

Most mixed-precision work chooses bits to minimize a proxy (curvature, activation salience, reconstruction error) or
an average output error (perplexity, KL), and evaluates task accuracy at the end. Recent evaluation papers (Dutta et
al.; Jaiswal et al.; Marchisio et al.) show that averages hide task-level changes. Our contribution sits between
the two: we put task probes (deep recall margins, long-answer documents, an agent benchmark) inside the allocation
and runtime-setting loop, write pass lines before each run, and confirm the winner on data that was not used to
select it. We do not contribute a quantizer, a codec, or (for the 27B model) a bit allocation.
