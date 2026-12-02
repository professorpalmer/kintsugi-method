"""Figures of the Kintsugi-method paper, from data already in the record only (no new runs). Deterministic.
    python -X utf8 scripts/make_figs.py      -> paper/figs/fig{1..9}-<name>.{png,pdf} (numbered in order of appearance)

Sources by output file (the paper numbers figures by the file prefix; every number is also in evidence/EVIDENCE.md):
- fig1-workflow: the workflow (no data).
- fig2-bf16-per-seed: AppWorld test_challenge per seed for the shipped file, BF16 and the shipped file in BF16's setup
  (per-task score files; E5.2, E5.4, E5.5) and the seed-level differences with cluster-robust intervals (the JSON output of
  the seed-clustering script; E5.1, E5.4-E5.6).
- fig3-kl-vs-task: KL change and recall-gate results per map (E1.3, E1.6-E1.9, E1.28, E1.29); test_challenge difference to the
  shipped file with cluster-robust intervals (E5.2, E5.12, E5.13).
- fig4-b1-recall-population: data/ (scripts/b1/b1_score.py) and data/ (KL-table B = V5c by depth; E1.34).
- fig5-item-margins: per-item capped margins, data/ (G-B2, E1.33) and data/ (G-C2,
  E2.23), paired by request order as the two scorers do.
- fig6-seed-pairs: AppWorld test_normal counts per seed pair (E3.1-E3.8, E3.15, E3.16) and the shipped - BF16 gap with
  cluster-robust intervals (E5.28).
- fig7-inkling-appworld: Inkling AppWorld test_normal per seed: seeds 102-105 (E4.8, E4.12, E3.12, E3.13) and seeds 108-111 with
  the setup equal (E5.22).
- fig8-return-turn: the return turn of BFCL miss_func, misses under both rules for pairs of cells on the same requests, from
  the per-unit outcome file return-turn-units.csv (E7.2, E7.4-E7.6).
- fig9-inkling-first-call: Inkling 2 Mini, first replies with no code block per seed and arm, from the per-unit outcome file
  inkling-firstcall-units.csv (E7.11).
Every figure also writes the numbers it plots into figvalues.json next to the figures (sorted keys, floats rounded to
6 places). The check of the evidence repository compares that file, recomputed from the data, with the committed one:
a data change that moves a plotted number fails the check even when the picture would look the same. Numbers that
have no per-item data in the record are listed under "constants" with their evidence row, so that the check can say
which numbers it did not recompute.
Style: light theme, Okabe-Ito colours (colour-blind safe) plus distinct markers / hatches (readable in grayscale). Legends
are outside the plot area.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "paper", "figs")
OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#777777"}
if os.environ.get("FIGS_ROOT"):      # the mutation self-test runs the same code on a copy of the data
    _REL = os.path.relpath(OUT, ROOT)
    ROOT = os.environ["FIGS_ROOT"]
    OUT = os.path.join(ROOT, _REL)
if os.environ.get("FIGS_OUT"):       # write to another folder (a copy of a figure); the default is unchanged
    OUT = os.environ["FIGS_OUT"]
# Panel (b) of fig3 plots the KL of the AppWorld file V5tc-h32 (-8.1 %, E14.4); panel (a) keeps the plain V5t
# file of the same map (-7.9 %, E1.9). The check of reproduce.py compares both with results/kl.txt.
KLT_B = float(os.environ.get("FIG3B_KLTOOLS", "-8.1"))
CAP = 5.0
VAL = {}


def rec(fig, key, v):
    """store a plotted number (or list of numbers) of one figure for figvalues.json"""
    def clean(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            return [clean(y) for y in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return None if np.isnan(x) else round(float(x), 6)
        return x
    VAL.setdefault(fig, {})[key] = clean(v)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "figure.dpi": 100, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.hashsalt": "kintsugi"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", metadata={"Software": None})
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "Creator": None,
                                                                              "Producer": None})
    plt.close(fig)


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


AW = os.path.join(ROOT, "data", "appworld")
GGSEED = os.path.join(ROOT, "results", "gg-seed.json")
GGSEED_TN = os.path.join(ROOT, "results", "gg-seed-tn.json")


def aw_score(stem):
    """(passed, tasks) of one arm-seed"""
    with open(os.path.join(AW, f"{stem}.csv"), encoding="utf-8") as f:
        rows = [x.strip().split(",") for x in f.readlines()[1:] if x.strip()]
    return sum(int(r[1]) for r in rows), len(rows)


def seed_level(label, path=None):
    """one comparison of the seed-clustering script: total, cluster-robust interval, design-effect p, per-seed D"""
    with open(path or GGSEED, encoding="utf-8") as f:
        for c in json.load(f)["comparisons"]:
            if c["label"] == label:
                return c
    raise KeyError(label)


HAB = os.path.join(ROOT, "data", "habits")


def hab(name):
    import csv
    with open(os.path.join(HAB, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pfmt(p):
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


# ------------------------------------------------------------------ Fig 1
def fig1():
    # (name, KL change % vs shipped/start, recall items lost at 117k, kind). No per-item gate data is in the record of
    # this figure: these are constants of the evidence rows, recorded as such in figvalues.json. The KL values that the
    # evidence repository recomputes from per-document sums (results/kl.txt) are listed in KL_SRC and checked there.
    maps = [("shipped", 0.0, 0, "ref"), ("KL-group", -9.3, 2, "real"), ("KL-table A*", -8.5, 1, "fragile"),
            ("KL-table B*", -10.6, 1, "margin"), ("KL-only winner", -7.0, 0, "pass"), ("KL-tools", -7.9, 0, "pass"),
            ("Uniform", -3.8, 1, "fragile"), ("HAWQ-style", 12.7, 1, "fragile")]
    sty = {"ref": dict(marker="*", s=140, c=OK["black"], ec=OK["black"]),
           "real": dict(marker="X", s=80, c=OK["verm"], ec=OK["black"]),
           "margin": dict(marker="D", s=55, c=OK["verm"], ec=OK["black"]),
           "fragile": dict(marker="o", s=60, c="white", ec=OK["orange"], linewidths=1.8),
           "pass": dict(marker="s", s=55, c=OK["blue"], ec=OK["black"])}
    KL_SRC = {"KL-group": ("V3s2 against V3a", "p1"), "KL-only winner": ("V5bc-h32 against V3ac-h32", "p1"),
              "KL-tools": ("V5t against V3ac-h32", "p1"), "KL-tools (b)": ("V5tc-h32 against V3ac-h32", "p1"),
              "Uniform": ("box-U1c-h32 against box-V3ac-h32", "p1"),
              "HAWQ-style": ("box-H1c-h32 against box-V3ac-h32", "p1")}
    rec("fig3-kl-vs-task", "constants", {"panel a (name: KL %, recall items lost; E1.3, E1.6-E1.9, E1.28, E1.29)":
                                         {n: [x, y] for n, x, y, _ in maps}})
    rec("fig3-kl-vs-task", "kl_checked_against_results_kl", {f"{v[0]} ({v[1]})": x for n, x, _, _ in maps
                                                             for k, v in KL_SRC.items() if k == n})
    lab = {"ref": "shipped (reference)", "real": "lost a needle and a copy (gate)", "margin": "needle below 0 (margin probe)",
           "fragile": "lost only the fragile copy item", "pass": "full recall (24/24 + 20/20)"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    seen = set()
    off = {"KL-only winner": 0.1, "KL-tools": -0.1}
    pos = {"shipped": (8, -12, "left"), "KL-group": (8, 0, "left"), "KL-table A*": (0, -14, "center"),
           "KL-table B*": (0, 9, "center"), "KL-only winner": (0, 11, "center"), "KL-tools": (-8, -3, "right"),
           "Uniform": (0, 9, "center"), "HAWQ-style": (0, 9, "center")}
    for n, x, y, k in maps:
        ax[0].scatter(x, y + off.get(n, 0), label=None if k in seen else lab[k], zorder=3, **sty[k]); seen.add(k)
        dx, dy, ha = pos[n]
        ax[0].annotate(n, (x, y + off.get(n, 0)), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                       fontsize=7.5)
    ax[0].axvline(0, color=OK["grey"], lw=0.8, ls=":")
    ax[0].set_xlabel("KL change vs the shipped allocation (%)\n(* = on the build subset T only)")
    ax[0].set_ylabel("recall items lost at 117k (of 44)")
    ax[0].set_yticks([0, 1, 2]); ax[0].set_ylim(-0.4, 2.6); ax[0].set_xlim(-13, 15)
    ax[0].set_title("(a) Recall gate at 117k")
    ax[0].legend(loc="upper center", frameon=False, fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.3),
                 columnspacing=0.8, handletextpad=0.3)
    # (b) AppWorld test_challenge, seeds 106 + 107: difference to the shipped file against the KL change (p1)
    rows = [("KL-tools", KLT_B, "V5tc vs shipped", "top"), ("band only", 4.1, "S-fd vs shipped", "top"),
            ("HAWQ-style", 12.7, "H1 vs shipped", "top"), ("uniform", -3.8, "U1 vs shipped", "bottom"),
            ("KL-only winner", -7.0, "V5bc vs shipped", "bottom-right"), ("KL-table B", -8.8, "V5cc vs shipped", "left")]
    seen = set()
    for n, x, key, side in rows:
        c = seed_level(key)
        tot, (lo, hi) = c["total"], c["ci"]
        rec("fig3-kl-vs-task", f"panel b {key}", [x, tot, lo, hi, c["p_design"]])
        src = {"KL-tools": "KL-tools (b)", "HAWQ-style": "HAWQ-style", "uniform": "Uniform", "KL-only winner": "KL-only winner"}.get(n)
        if src:
            VAL["fig3-kl-vs-task"]["kl_checked_against_results_kl"][f"panel b: {KL_SRC[src][0]} ({KL_SRC[src][1]})"] = x
        keeps = c["p_design"] < 0.05 and (all(d > 0 for d in c["D"]) or all(d < 0 for d in c["D"]))
        lab = "seed-level p < 0.05, same sign on both seeds" if keeps else "not significant at the seed level"
        ax[1].errorbar(x, tot, yerr=[[tot - lo], [hi - tot]], fmt="o" if keeps else "s", ms=7,
                       color=OK["verm"] if keeps else OK["blue"], mfc=OK["verm"] if keeps else "white", mew=1.6, capsize=3,
                       label=None if lab in seen else lab)
        seen.add(lab)
        if side == "bottom-right":
            ax[1].annotate(n, (x, lo), xytext=(-3, -5), textcoords="offset points", ha="left", va="top", fontsize=7)
        elif side == "left":
            ax[1].annotate(n, (x, tot), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7)
        else:
            ax[1].annotate(n, (x, hi if side == "top" else lo), xytext=(0, 4 if side == "top" else -4),
                           textcoords="offset points", ha="center", va="bottom" if side == "top" else "top", fontsize=7)
    ax[1].scatter([0], [0], marker="*", s=140, c=OK["black"], zorder=3)
    ax[1].annotate("shipped", (0, 0), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax[1].axhline(0, color=OK["grey"], lw=0.8, ls=":"); ax[1].axvline(0, color=OK["grey"], lw=0.8, ls=":")
    ax[1].set_xlim(-15, 17); ax[1].set_ylim(-160, 80)
    ax[1].set_xlabel("KL change vs the shipped allocation (%)")
    ax[1].set_ylabel("task-runs vs shipped (of 834)\ncluster-robust 95 %")
    ax[1].set_title("(b) Harder agent split")
    ax[1].legend(loc="upper center", frameon=False, ncol=1, fontsize=7, bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig3-kl-vs-task")


# ------------------------------------------------------------------ Fig 2
def fig2():
    pairs = ["100 + 101\n(selection)", "102 + 103\n(fresh)", "104 + 105\n(fresh)"]
    # per-task score files of AppWorld test_normal; a missing seed pair is not run for that arm
    stems = {"shipped (selected)": (["v3ac", "v3ac-s101"], ["kship-s102", "kship-s103"], ["pv3ac-s104", "pv3ac-s105"]),
             "BF16 (never selected)": (["bf16o-s100", "bf16o-s101"], ["bf16f-s102", "bf16f-s103"], ["pbf16-s104", "pbf16-s105"]),
             "KL-tools": (["v5t-s100", "v5t-s101"], None, ["pv5tc-s104", "pv5tc-s105"]),
             "author's fits": (["v2body", "v2body-s101"], None, ["pv2body-s104", "pv2body-s105"]),
             "KL-only winner": (["v5bc", "v5bc-s101"], None, ["pv5bc-s104", "pv5bc-s105"])}
    style = {"shipped (selected)": (OK["black"], "*", "-"), "BF16 (never selected)": (OK["blue"], "s", "-"),
             "KL-tools": (OK["orange"], "^", "--"), "author's fits": (OK["green"], "v", "--"),
             "KL-only winner": (OK["verm"], "D", "--")}
    arms = []
    for n, sp in stems.items():
        v = [np.nan if s is None else sum(aw_score(x)[0] for x in s) for s in sp]
        rec("fig6-seed-pairs", f"score {n}", v)
        arms.append((n, v) + style[n])
    # the shipped - BF16 gap per seed pair with its cluster-robust interval and seed-level p (gg_seed_tn, E5.28)
    g = []
    for lab in ("shipped vs BF16, selection seeds", "shipped vs BF16, 102+103", "shipped vs BF16, 104+105"):
        c = seed_level(lab, GGSEED_TN)
        g.append((c["total"], c["ci"][0], c["ci"][1], c["p_design"]))
        rec("fig6-seed-pairs", f"gap {lab}", [c["total"], c["ci"][0], c["ci"][1], c["p_design"]])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5))
    x = np.arange(3)
    for n, v, c, m, ls in arms:
        v = np.array(v, dtype=float)
        ok = ~np.isnan(v)
        ax[0].plot(x[ok], v[ok], ls=ls, color=c, marker=m, ms=7 if m != "*" else 11, mfc=c if m in "*s" else "white",
                   mew=1.5, label=n)
    ax[0].set_xticks(x); ax[0].set_xticklabels(pairs)
    ax[0].set_ylabel("AppWorld test_normal task-runs (of 336)")
    ax[0].set_title("(a) Score per seed pair")
    ax[0].legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.24), columnspacing=0.8, handletextpad=0.4)
    for i, (p, lo, hi, pv) in enumerate(g):
        ax[1].errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="o", ms=8, color=OK["black"] if i == 0 else OK["blue"],
                       mfc=OK["black"] if i == 0 else "white", mew=1.6, capsize=4)
        ax[1].annotate(f"{p:+d}\np = {pv:.2g}", (i, hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5)
    ax[1].axhline(0, color=OK["grey"], lw=0.8, ls=":")
    ax[1].set_xticks(x); ax[1].set_xticklabels(pairs); ax[1].set_xlim(-0.5, 2.5); ax[1].set_ylim(-32, 58)
    ax[1].set_ylabel("shipped - BF16 (task-runs of 336)\ncluster-robust 95 %")
    ax[1].set_title(f"(b) The {g[0][0]:+d} lead on the selection seeds")
    fig.tight_layout()
    save(fig, "fig6-seed-pairs")


# ------------------------------------------------------------------ Fig 3
def fig3():
    S = [r for r in jl(os.path.join(ROOT, "data/margins/gb2/shipped.jsonl")) if "item" in r]
    gb = {}
    for t in ("U1", "H1"):
        X = [r for r in jl(os.path.join(ROOT, f"data/margins/gb2/{t}.jsonl")) if "item" in r]
        assert [r["item"] for r in X] == [r["item"] for r in S]
        gb[t] = np.array([min(a["min"], CAP) - min(b["min"], CAP) for a, b in zip(X, S)])
        rec("fig5-item-margins", f"sorted {t}", np.sort(gb[t]))
    box = os.path.join(ROOT, "data/margins/gc2")
    gc = {}
    for arm in "bcd":
        d = []
        for D in (117000, 245000):
            for fam in ("needle", "copy"):
                A = jl(os.path.join(box, f"a-{D}-{fam}.jsonl")); X = jl(os.path.join(box, f"{arm}-{D}-{fam}.jsonl"))
                assert [r["item"] for r in A] == [r["item"] for r in X]
                d += [min(x["min"], CAP) - min(a["min"], CAP) for a, x in zip(A, X)]
        gc[arm] = np.array(d)
        rec("fig5-item-margins", f"sorted {arm}", np.sort(gc[arm]))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for t, c, m, n in (("U1", OK["orange"], "o", "uniform baseline"), ("H1", OK["blue"], "s", "HAWQ-style baseline")):
        v = np.sort(gb[t])
        ax[0].plot(np.arange(len(v)), v, ls="-", lw=1, color=c, marker=m, ms=3.5, mfc="white" if m == "o" else c,
                   label=f"{n}: {int(np.sum(v != 0))} of 44 items differ")
    ax[0].axhline(0, color=OK["grey"], lw=0.8, ls=":")
    ax[0].set_xlabel("items, sorted by difference (Qwen, 117k)")
    ax[0].set_ylabel("capped item margin vs shipped (nats)")
    ax[0].set_title("(a) Qwen baselines: the change sits in few items")
    ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for arm, c, m, n in (("b", OK["verm"], "^", "blanket q4_0"), ("c", OK["green"], "v", "blanket q8_0"),
                         ("d", OK["purple"], "D", "q4_0 global + f16 SWA")):
        v = np.sort(gc[arm])
        ax[1].plot(np.arange(len(v)), v, ls="-", lw=1, color=c, marker=m, ms=3, mfc="white", mew=1,
                   label=f"{n}: mean {v.mean():+.3f}")
    ax[1].axhline(0, color=OK["grey"], lw=0.8, ls=":")
    ax[1].set_xlabel("item-depth units, sorted (Inkling, 117k + 245k)")
    ax[1].set_ylabel("capped margin vs release K/V (nats)")
    ax[1].set_title("(b) Inkling K/V settings: spread, no shift")
    ax[1].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig5-item-margins")


# ------------------------------------------------------------------ Fig 4
def fig4():
    panels = [("(a) Seeds 102-105 (none used for a choice)", [102, 103, 104, 105],
               [("M2, release K/V (ours)", "inkm", OK["blue"], ""), ("M2, 4-bit global cache", "q65", OK["sky"], "//"),
                ("official weights, same engine", "raw", OK["black"], ".."),
                ("Unsloth's setup (setup vs setup)", "ink", OK["orange"], "xx")]),
              ("(b) Seeds 108-111, one engine and launcher setting", [108, 109, 110, 111],
               [("M2 (ours)", "w2dm2", OK["blue"], ""), ("uniform map, same bytes", "w2du", OK["green"], "//"),
                ("Unsloth UD-Q2_K_XL, same engine", "w2da", OK["orange"], "xx")])]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [4, 3]})
    for ax, (title, seeds, arms) in zip(axs, panels):
        w = 0.8 / len(arms)
        for i, (n, key, c, h) in enumerate(arms):
            sc = [aw_score(f"{key}-s{s}") for s in seeds]
            vals = [v for v, _ in sc]
            rec("fig7-inkling-appworld", key, vals)
            ax.bar(np.arange(len(seeds)) + (i - (len(arms) - 1) / 2) * w, vals, w, color=c if not h else "white", edgecolor=c,
                   hatch=h, lw=1.2, label=f"{n}: {sum(vals)} / {sum(k for _, k in sc)}")
        ax.set_xticks(np.arange(len(seeds))); ax.set_xticklabels([str(s) for s in seeds])
        ax.set_ylim(125, 158); ax.set_xlabel("seed"); ax.set_title(title, fontsize=8.5)
        ax.legend(frameon=False, ncol=1, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axs[0].set_ylabel("AppWorld test_normal\ntask-runs (of 168)")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig7-inkling-appworld")


# ------------------------------------------------------------------ Fig 5
def fig5():
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.2); ax.axis("off")
    steps = [("1. Diagnose", "KL and task probes\n(recall at depth, long\nchat, agent runs)"),
             ("2. Locate", "flip one group;\nlist the items\nthat go below 0"),
             ("3. Repair locally", "move bits / pick a\ncache type at equal\nbytes; measure it"),
             ("4. Gate", "pass lines written\nbefore the run;\na miss stays a miss"),
             ("5. Confirm", "fresh seeds and\nheld-out items;\nclaims follow these")]
    xs = np.linspace(1.0, 9.0, len(steps))
    for i, (t, d) in enumerate(steps):
        ax.add_patch(plt.Rectangle((xs[i] - 0.88, 0.25), 1.76, 1.7, fc="white", ec=OK["blue"] if i < 4 else OK["verm"],
                                   lw=1.4))
        ax.text(xs[i], 1.68, t, ha="center", va="center", fontsize=7.5, weight="bold")
        ax.text(xs[i], 0.95, d, ha="center", va="center", fontsize=6.3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.9, 1.1), xytext=(xs[i] + 0.9, 1.1),
                        arrowprops=dict(arrowstyle="->", color=OK["black"], lw=1.2))
    ax.annotate("", xy=(xs[0], 0.22), xytext=(xs[3], 0.22),
                arrowprops=dict(arrowstyle="->", color=OK["grey"], lw=1, ls="--", connectionstyle="arc3,rad=-0.25"))
    ax.text((xs[0] + xs[3]) / 2, 0.0, "a failed gate sends the candidate back", ha="center", fontsize=7, color=OK["grey"])
    save(fig, "fig1-workflow")


# ------------------------------------------------------------------ Fig 6 (B1)
def fig6():
    import re
    res = open(os.path.join(ROOT, "results/b1-result.txt"), encoding="utf-8").read()
    num = r"([+-]\d+\.\d+)"
    pat = re.compile(r"^  (\w+): L " + num + r" \[" + num + r", " + num + r"\].*?; S " + num + r" \[" + num + r", " + num +
                     r"\].*?; C " + num + r" \[" + num + r", " + num + r"\]", re.M)
    rows = {m.group(1): [float(x) for x in m.groups()[1:]] for m in pat.finditer(res)}
    fl = re.search(r"F_L = max\(run [0-9.]+, \|L\(V2body\)\| [0-9.]+\) = ([0-9.]+); F_C = .*? = ([0-9.]+)", res)
    FL, FC = float(fl.group(1)), float(fl.group(2))
    rec("fig4-b1-recall-population", "rows", rows)
    rec("fig4-b1-recall-population", "F_L F_C", [FL, FC])
    order = [("V3s2", "KL-\ngroup"), ("V5a", "KL-\ntable A"), ("V5c", "KL-\ntable B"), ("V5bc", "KL-only\nwinner"),
             ("V5tc", "KL-\ntools"), ("U1", "uni-\nform"), ("H1", "HAWQ-\nstyle*"), ("V2body", "author's\nfits*")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.9, 1]})
    for j, (key, lab, c, m, dx) in enumerate((("L", "L: long items (117k + 245k)", OK["verm"], "o", -0.22),
                                             ("S", "S: shallow twins (~3.9k)", OK["blue"], "s", 0.0),
                                             ("C", "C = L - S (depth contrast)", OK["black"], "D", 0.22))):
        for i, (k, _) in enumerate(order):
            v = rows[k][3 * j:3 * j + 3]
            ax[0].errorbar(i + dx, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=m, ms=4.5, color=c,
                           mfc=c if key != "S" else "white", mew=1.2, capsize=2, lw=1,
                           label=lab if i == 0 else None)
    ax[0].axhline(-FL, color=OK["verm"], lw=0.9, ls="--")
    ax[0].axhline(-FC, color=OK["black"], lw=0.9, ls=":")
    ax[0].axhline(0, color=OK["grey"], lw=0.6)
    ax[0].text(2.5, -FL + 0.02, f"-F_L = -{FL:.3f}", ha="center", va="bottom", fontsize=6.5, color=OK["verm"])
    ax[0].text(2.5, -FC - 0.02, f"-F_C = -{FC:.3f}", ha="center", va="top", fontsize=6.5)
    ax[0].axvspan(5.5, 7.5, color="#EEEEEE", zorder=0)
    ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels([b for _, b in order], fontsize=6.8)
    ax[0].set_xlabel("* not counted for the line (higher KL; refit arm)", fontsize=6.8)
    ax[0].set_xlim(-0.5, 7.5)
    ax[0].set_ylabel("mean capped margin vs shipped (nats)\n99.72 % bootstrap over documents")
    ax[0].set_title("(a) Held-out recall population (B1): six lower-KL maps")
    ax[0].legend(frameon=False, fontsize=6.8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.27),
                 columnspacing=0.8, handletextpad=0.3)
    # (b) KL-table B (V5c) by depth and family
    box = os.path.join(ROOT, "data/b1/out")
    acc = {}
    for h in range(20):
        S = {(r["depth"], tuple(r["of"]) if r["of"] else None, r["family"], r["slot"]): r
             for r in jl(os.path.join(box, f"shipped-doc{h:02d}.jsonl")) if "min" in r}
        X = {(r["depth"], tuple(r["of"]) if r["of"] else None, r["family"], r["slot"]): r
             for r in jl(os.path.join(box, f"V5c-doc{h:02d}.jsonl")) if "min" in r}
        assert set(S) == set(X)
        for k in S:
            g = (k[0] if k[0] != "twin" else "twin", k[2])
            acc.setdefault(g, []).append(min(X[k]["min"], CAP) - min(S[k]["min"], CAP))
    groups = ["64000", "117000", "245000", "twin"]
    rec("fig4-b1-recall-population", "V5c by depth", {f"{g} {fam}": float(np.mean(acc[(g, fam)]))
                                                     for g in groups for fam in ("needle", "copy")})
    names = ["64k", "117k", "245k", "shallow\ntwins"]
    w = 0.36
    for j, (fam, c, hatch) in enumerate((("needle", OK["verm"], ""), ("copy", OK["blue"], "//"))):
        vals = [float(np.mean(acc[(g, fam)])) for g in groups]
        ax[1].bar(np.arange(4) + (j - 0.5) * w, vals, w, color=c if not hatch else "white", edgecolor=c, hatch=hatch, lw=1.2,
                  label="needles" if fam == "needle" else "copies")
        for i, v in enumerate(vals if fam == "needle" else []):
            ax[1].annotate(f"{v:+.2f}", (i + (j - 0.5) * w, v), xytext=(0, -9 if v < 0 else 2), textcoords="offset points",
                           ha="center", fontsize=6.3)
    ax[1].axhline(0, color=OK["grey"], lw=0.6)
    ax[1].set_xticks(np.arange(4)); ax[1].set_xticklabels(names, fontsize=7)
    ax[1].set_ylim(-3.9, 0.6)
    ax[1].set_ylabel("mean capped margin vs shipped (nats)")
    ax[1].set_title("(b) KL-table B by depth and family")
    ax[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig4-b1-recall-population")


# ------------------------------------------------------------------ BF16 per seed (test_challenge)
def fig_bf16():
    seeds = [106, 107, 108, 109]
    ship = [aw_score(("t3-pv3ac" if s < 108 else "w2-pv3ac") + f"-s{s}")[0] for s in seeds]
    bf = [aw_score(f"w2-pbf16-s{s}")[0] for s in seeds]
    ws = [aw_score(f"w2-pv3acB-s{s}")[0] for s in (106, 107)]
    rec("fig2-bf16-per-seed", "shipped BF16 W2-S", [ship, bf, ws])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    x, w = np.arange(4), 0.27
    ax[0].bar(x - w, ship, w, color=OK["black"], edgecolor=OK["black"], lw=1.2, label="shipped 2.47-bit file, 12 GB setup")
    ax[0].bar(x, bf, w, color="white", edgecolor=OK["blue"], hatch="//", lw=1.2, label="BF16")
    ax[0].bar(x[:2] + w, ws, w, color="white", edgecolor=OK["orange"], hatch="xx", lw=1.2, label="shipped file in BF16's setup")
    for xs, vs in ((x - w, ship), (x, bf), (x[:2] + w, ws)):
        for a_, v in zip(xs, vs):
            ax[0].annotate(str(v), (a_, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels([str(s) for s in seeds]); ax[0].set_xlabel("seed")
    ax[0].set_ylim(270, 362); ax[0].set_ylabel("AppWorld test_challenge\ntask-runs (of 417)")
    ax[0].set_title("(a) Score per seed")
    ax[0].legend(frameon=False, fontsize=7, loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.2))
    rows = [("shipped, 12 GB setup\n4 seeds, of 1,668", "shipped vs BF16 (W2-A + W2-A2)", OK["black"], "o"),
            ("shipped in BF16's setup\n2 seeds, of 834", "W2-S vs BF16", OK["orange"], "s"),
            ("shipped, two-stage head off\n2 seeds, of 834", "noH2 vs BF16", OK["green"], "D")]
    for i, (n, key, c, m) in enumerate(rows):
        r = seed_level(key)
        tot, (lo, hi) = r["total"], r["ci"]
        rec("fig2-bf16-per-seed", key, [tot, lo, hi, r["p_design"]])
        ax[1].errorbar(tot, len(rows) - 1 - i, xerr=[[tot - lo], [hi - tot]], fmt=m, ms=7, color=c, mfc=c, capsize=4)
        ax[1].annotate(f"{tot:+d}  [{lo:+.0f}, {hi:+.0f}]\nseed-level p = {pfmt(r['p_design'])}", (tot, len(rows) - 1 - i),
                       xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7)
    ax[1].axvline(0, color=OK["grey"], lw=0.8, ls=":")
    ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([n for n, *_ in rows][::-1], fontsize=7)
    ax[1].set_ylim(-0.6, len(rows) - 0.3); ax[1].set_xlim(-20, 200)
    ax[1].set_xlabel("difference to BF16 (task-runs)\ncluster-robust 95 % interval")
    ax[1].set_title("(b) Lead over BF16")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig2-bf16-per-seed")


# ------------------------------------------------------------------ the return turn under both rules (paper v1.3)
def fig_return_turn():
    cells = {}
    for r in hab("return-turn-units.csv"):
        c = cells.setdefault(r["cell"], [0, 0, 0])
        c[0] += 1; c[1] += int(r["no_call"]); c[2] += int(r["held_not_called"])

    def tot(names, k):
        return sum(cells[n][k] for n in names), sum(cells[n][0] for n in names)

    rec("fig8-return-turn", "cells (units, rule 1, rule 2)", {k: v for k, v in sorted(cells.items())})

    ship = (OK["black"], "", "shipped 2.47-bit file")
    kt3 = (OK["orange"], "xx", "KL-tools-3 (candidate map)")
    bf = (OK["blue"], "//", "BF16")
    strip = (OK["green"], "..", "shipped, earlier thinking stripped")
    pairs = [("HS*\n12 GB\ncards", ["s0-shipped-HS"], ship, ["s0-V5tf-HS"], kt3),
             ("HT*\n12 GB\ncards", ["s0-shipped-HT"], ship, ["s0-V5tf-HT"], kt3),
             ("HS*\none 80 GB\ncard", ["b-shipped-HS"], ship, ["b-BF16-HS"], bf),
             ("HS* + HT*\nthinking\nstripped", ["s0-shipped-HS", "s0-shipped-HT"], ship,
              ["a6-shipped-nothink-HS", "a6-shipped-nothink-HT"], strip),
             ("HS* + HT*\nwording\n(c)", ["a3-shipped-vc-HS", "a3-shipped-vc-HT"], ship,
              ["a3-V5tf-vc-HS", "a3-V5tf-vc-HT"], kt3)]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    w = 0.38
    for k, a in ((1, ax[0]), (2, ax[1])):
        seen = set()
        for i, (_, xa, sa, xb, sb) in enumerate(pairs):
            for j, (names, (c, hatch, lab)) in enumerate(((xa, sa), (xb, sb))):
                m, n = tot(names, k)
                a.bar(i + (j - 0.5) * w, 100 * m / n, w, color=c if not hatch else "white", edgecolor=c, hatch=hatch, lw=1.2,
                      label=lab if lab not in seen else None)
                seen.add(lab)
                a.annotate(str(m), (i + (j - 0.5) * w, 100 * m / n), xytext=(0, 2), textcoords="offset points", ha="center",
                           fontsize=6.5)
        a.set_xticks(range(len(pairs))); a.set_xticklabels([p[0] for p in pairs], fontsize=6.8)
        a.set_ylim(0, 50)
        a.set_title("(a) Rule 1: the reply has no tool call" if k == 1 else "(b) Rule 2: the returned function is not called")
    ax[0].set_ylabel("misses at the return turn (% of units)\nnumbers on the bars: misses")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), columnspacing=1.0,
               handletextpad=0.4)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig8-return-turn")


# ------------------------------------------------------------------ Inkling 2 Mini, the first call of a task (paper v1.3)
def fig_first_call():
    acc = {}
    for r in hab("inkling-firstcall-units.csv"):
        if r["dataset"] != "test_challenge":
            continue
        c = acc.setdefault((r["arm"], int(r["seed"])), [0, 0])
        c[0] += 1; c[1] += int(r["no_code"])
    arms = [("FP", OK["blue"], "//", "official weights (run as UD-Q8_K_XL), 48 GB card"),
            ("P2", OK["grey"], "xx", "public 2-bit file (UD-Q2_K_XL), our engine, 12 GB card"),
            ("P1", OK["black"], "", "M2 (ours), 12 GB card")]
    seeds = sorted({s for (a, s) in acc if all((x[0], s) in acc for x in arms)})
    rec("fig9-inkling-first-call", "arm seed (calls, no code)", {f"{a} {s}": v for (a, s), v in sorted(acc.items()) if s in seeds})
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    w = 0.26
    for j, (arm, c, hatch, lab) in enumerate(arms):
        vals = [acc[(arm, s)] for s in seeds]
        vals.append([sum(v[0] for v in vals), sum(v[1] for v in vals)])
        for i, (n, m) in enumerate(vals):
            ax.bar(i + (j - 1) * w, 100 * m / n, w, color=c if not hatch else "white", edgecolor=c, hatch=hatch, lw=1.2,
                   label=lab if i == 0 else None)
            ax.annotate(str(m), (i + (j - 1) * w, 100 * m / n), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(seeds) + 1))
    ax.set_xticklabels([f"seed {s}\n(417 tasks)" for s in seeds] + [f"all seeds\n({417 * len(seeds):,} calls)"], fontsize=7.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("first replies with no code block (%)\nnumbers on the bars: replies")
    ax.set_title("Inkling 2 Mini: the first call of an AppWorld task (harder split)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    save(fig, "fig9-inkling-first-call")


FIGS = {"fig1-workflow": "fig5", "fig2-bf16-per-seed": "fig_bf16", "fig3-kl-vs-task": "fig1",
        "fig4-b1-recall-population": "fig6", "fig5-item-margins": "fig3", "fig6-seed-pairs": "fig2",
        "fig7-inkling-appworld": "fig4", "fig8-return-turn": "fig_return_turn", "fig9-inkling-first-call": "fig_first_call"}

if __name__ == "__main__":
    import sys
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(FIGS)
    for name in only:
        globals()[FIGS[name]]()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "figvalues.json" if only == list(FIGS) else "figvalues-partial.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(VAL, f, indent=1, sort_keys=True)
        f.write("\n")
    print("figures written to", os.path.abspath(OUT), "; plotted numbers in", os.path.basename(path))
