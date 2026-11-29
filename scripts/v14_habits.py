# Public copy for the Kintsugi-method paper repository (paths point into this repository).
"""Paper v1.4, Section 4.10: the counts added after v1.3 that the per-unit outcome files hold. CPU only.

    python -X utf8 scripts/v14_habits.py   -> results/v14-habits.txt

Input: data/habits/inkling-firstcall-units.csv, inkling-serving-units.csv, inkling-serving-runs.csv, inkling-tools-units.csv and
inkling-bfcl-entries.csv (outcomes only: the raw
rows hold benchmark content and are not published).

Part 1: the first call of an AppWorld task, Inkling 2 Mini, on 4 seeds (evidence row E8.1).
Part 2: the serving-side test of that decision: the dropped block returned by a test proxy (evidence row E8.3).
Part 3: the first call with one code tool declared in the request (evidence row E8.9).
Part 4: native tool calls with tools declared, BFCL v3 non-live AST (evidence row E8.10).
"""
import collections
import csv
import math
import os
import random
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA13 = os.path.join(ROOT, "data", "habits")
DATA14 = os.path.join(ROOT, "data", "habits")
OUT = os.path.join(ROOT, "results")

L = []


def w(s=""):
    L.append(s)


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def fp(p):
    return f"{p:.2g}" if p < 0.001 else (f"{p:.4f}" if p < 0.1 else f"{p:.2f}")


def t_test(ds):
    """paired t-test over the seeds: mean, SD, t, two-sided p (numeric integral of the t density)"""
    n = len(ds)
    m = sum(ds) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in ds) / (n - 1))
    t0, df = abs(m / (sd / math.sqrt(n))), n - 1
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    k, h = 20000, t0 / 20000
    area = sum(c * (1 + ((i + 0.5) * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(k)) * h
    return m, sd, t0, max(0.0, 1 - 2 * area)


# ---------------------------------------------------------------- part 1: first call, 4 seeds
w("PART 1. Inkling 2 Mini, the first call of an AppWorld task, test_challenge (417 tasks per seed), seeds 102 to 105")
w("Arms: FP = the official weights (run as UD-Q8_K_XL, an exact copy of the release), 48 GB card; P2 = the public 2-bit file")
w("(UD-Q2_K_XL) in our engine, 12 GB card; P1 = our map M2, 12 GB card. Seeds 102 and 103 are the confirm; 104 and 105 ran later.")
FC = collections.defaultdict(dict)
with open(os.path.join(DATA13, "inkling-firstcall-units.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["dataset"] == "test_challenge":
            FC[(r["arm"], int(r["seed"]))][r["task"]] = (int(r["no_code"]), int(r["cut"]))
SEEDS = [102, 103, 104, 105]
plain = lambda v: v[0]
ag1 = lambda v: int(v[0] or v[1])        # M2: a reply cut at the cap counts as no code
ag2 = lambda v: int(v[0] and not v[1])   # public 2-bit file: a reply cut at the cap counts as code
NAME = {"P1": "M2", "P2": "public 2-bit file", "FP": "official weights"}
w()
w("(1a) First replies with no code block, per seed (a cut reply is scored by its content)")
for a in ("FP", "P2", "P1"):
    cells = []
    for s in SEEDS:
        u = FC[(a, s)]
        if len(u) != 417:
            raise SystemExit(f"{a} seed {s}: {len(u)} tasks")
        n = sum(plain(v) for v in u.values())
        cells.append(f"{s}: {n} ({100 * n / 417:.1f} %), cut {sum(v[1] for v in u.values())}")
    tot = sum(plain(v) for s in SEEDS for v in FC[(a, s)].values())
    new = sum(plain(v) for s in (104, 105) for v in FC[(a, s)].values())
    cut = sum(v[1] for s in SEEDS for v in FC[(a, s)].values())
    w(f"    {a} ({NAME[a]}): " + "; ".join(cells) + f"; all 4 seeds {tot} of 1668 ({100 * tot / 1668:.1f} %), cut {cut}; "
      f"seeds 104 + 105: {new} of 834 ({100 * new / 834:.1f} %)")


def by_task(A, B, fa, fb, seeds):
    x = collections.Counter()
    for s in seeds:
        for t in FC[(A, s)]:
            x[t] += fb(FC[(B, s)][t]) - fa(FC[(A, s)][t])
    up, dn = sum(v > 0 for v in x.values()), sum(v < 0 for v in x.values())
    sc = collections.Counter()
    for t, v in x.items():
        sc[t.split("_")[0]] += v
    return up, dn, sign_p(up, dn), sum(v > 0 for v in sc.values()), sum(v < 0 for v in sc.values()), len(sc)


w()
w("(1b) The lines of the confirm, read again (L1: the public 2-bit file's rate is 20 % or more; L2: M2 is at half of it or less,")
w("     with a sign test by task p < 0.001; a cut reply counts against the claim in both)")
for label, seeds in (("seeds 104 + 105 (the fresh pair: no row of it existed when the amendment was written)", (104, 105)),
                     ("all 4 seeds (half of these rows were known)", tuple(SEEDS))):
    n = 417 * len(seeds)
    p2 = sum(ag2(v) for s in seeds for v in FC[("P2", s)].values())
    p1 = sum(ag1(v) for s in seeds for v in FC[("P1", s)].values())
    up, dn, p, su, sd, ns = by_task("P1", "P2", ag1, ag2, seeds)
    w(f"    L1 on {label}: {p2} of {n} = {100 * p2 / n:.1f} % -> {'PASS' if p2 / n >= 0.2 else 'FAIL'}")
    w(f"    L2 on {label}: M2 {p1} of {n} = {100 * p1 / n:.1f} %; ratio {p1 / p2:.3f}; by task {up} / {dn}, p {fp(p)}; "
      f"by scenario {su} / {sd} of {ns} -> {'PASS' if p1 / p2 <= 0.5 and p < 0.001 else 'FAIL'}")
w()
w("(1c) The seed as the unit (rate of B - rate of A on each seed, in points; paired t-test over the 4 seeds, 3 degrees of freedom)")
for A, B, fa, fb, lab in (("P1", "P2", ag1, ag2, "M2 against the public 2-bit file (a cut reply counts against the claim)"),
                          ("P1", "FP", plain, plain, "M2 against the official weights (plain rule)"),
                          ("FP", "P2", plain, plain, "the official weights against the public 2-bit file (plain rule)")):
    ds = [100 * (sum(fb(v) for v in FC[(B, s)].values()) - sum(fa(v) for v in FC[(A, s)].values())) / 417 for s in SEEDS]
    m, sd, t0, p = t_test(ds)
    up, dn, pt, su, sdn, ns = by_task(A, B, fa, fb, SEEDS)
    w(f"    {lab}: " + " ".join(f"{d:+.1f}" for d in ds) + f"; B above A on {sum(d > 0 for d in ds)} of 4 seeds; mean {m:+.1f}, SD {sd:.1f}, "
      f"t {t0:.2f}, p {fp(p)}; by task {up} / {dn}, p {fp(pt)}; by scenario {su} / {sdn} of {ns}")
    if (A, B) == ("P1", "P2"):
        w(f"    Line S (M2 below the public 2-bit file on each of the 4 seeds AND the t-test p < 0.05): "
          f"{'PASS' if all(d > 0 for d in ds) and p < 0.05 else 'FAIL'}")
for a in ("FP", "P2", "P1"):
    rs = [100 * sum(plain(v) for v in FC[(a, s)].values()) / 417 for s in SEEDS]
    w(f"    seed-to-seed range of {a}: {min(rs):.1f} % to {max(rs):.1f} % ({max(rs) - min(rs):.1f} points)")

# ---------------------------------------------------------------- part 2: the serving-side test
w()
w("PART 2. The serving-side test: a test proxy in front of the release server gives the dropped block back as a fenced code block")
w("Seed 102, test_challenge. drop = what the server returns today; return = the change. Both parses read one sampled stream.")
U = collections.defaultdict(list)
with open(os.path.join(DATA14, "inkling-serving-units.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        U[r["arm"]].append(r)
w()
w("(2a) The first call, 417 tasks per file")
for arm, name in (("SA-U", "public 2-bit file"), ("SA-M", "M2")):
    u = U[arm]
    n = len(u)
    dn = sum(int(r["drop_no_code"]) for r in u)
    rn = sum(int(r["return_no_code"]) for r in u)
    conv = [r for r in u if int(r["drop_no_code"]) and not int(r["return_no_code"])]
    tried = [r for r in u if r["returned_code_runs"] != ""]
    if {r["task"] for r in tried} != {r["task"] for r in conv}:
        raise SystemExit(f"{arm}: the executed replies are not the replies that became code")
    ok = sum(int(r["returned_code_runs"]) for r in tried)
    shows = sum(int(r["returned_code_shows_output"]) for r in tried)
    w(f"    {arm} ({name}): no code as served {dn} of {n} ({100 * dn / n:.1f} %); with the block returned {rn} of {n} ({100 * rn / n:.1f} %); "
      f"no-code replies that become a code block {len(conv)} of {dn} ({100 * len(conv) / dn:.1f} %); "
      f"the returned code runs with no exception in a fresh world of its task {ok} of {len(tried)} ({100 * ok / len(tried):.1f} %); "
      f"it runs and shows output (more than the runner's 'Execution successful.' line) {shows} of {len(tried)} ({100 * shows / len(tried):.1f} %)")
R = collections.defaultdict(dict)
with open(os.path.join(DATA14, "inkling-serving-runs.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        R[r["mode"]][r["task"]] = {k: int(v) for k, v in r.items() if k not in ("mode", "task")}
A, B = R["drop"], R["return"]
if set(A) != set(B) or len(A) != 40:
    raise SystemExit("the two modes do not have the same 40 tasks")
w()
w("(2b) Full AppWorld runs of the public 2-bit file, 40 tasks, paired by task (a dead turn = a reply that the client receives with no code)")
for tag, X in (("drop (as served)", A), ("return (the change)", B)):
    w(f"    {tag}: pass {sum(r['pass'] for r in X.values())} of {len(X)}; dead turns {sum(r['dead_turns'] for r in X.values())} in "
      f"{sum(r['dead_turns'] > 0 for r in X.values())} runs; first reply dead in {sum(r['first_reply_dead'] for r in X.values())} runs; "
      f"runs dead on every call {sum(r['dead_turns'] == r['calls'] for r in X.values())}; mean calls {statistics.mean(r['calls'] for r in X.values()):.1f}; "
      f"mean completion tokens {statistics.mean(r['completion_tokens'] for r in X.values()):.0f}")
ro, do = sum(B[t]["pass"] and not A[t]["pass"] for t in A), sum(A[t]["pass"] and not B[t]["pass"] for t in A)
w(f"    pass, paired: return only {ro} / drop only {do}, exact sign test p {sign_p(ro, do):.3f}")
fd = [t for t in A if A[t]["first_reply_dead"]]
w(f"    the {len(fd)} tasks whose first reply is dead as served: pass {sum(A[t]['pass'] for t in fd)} (drop), {sum(B[t]['pass'] for t in fd)} (return); "
  f"the other {40 - len(fd)}: {sum(A[t]['pass'] for t in A if t not in fd)}, {sum(B[t]['pass'] for t in A if t not in fd)}")
d1, d2 = sum(r["dead_turns"] for r in A.values()), sum(r["dead_turns"] for r in B.values())
f1, f2 = sum(r["first_reply_dead"] for r in A.values()), sum(r["first_reply_dead"] for r in B.values())
pa, pb = sum(r["pass"] for r in A.values()), sum(r["pass"] for r in B.values())
w(f"    the reading words written before the run: first-reply dead turns down by 80 % or more: {'yes' if f2 <= 0.2 * f1 else 'no'} ({f1} -> {f2}); "
  f"pass not lower by more than 2 tasks: {'yes' if pb >= pa - 2 else 'no'} ({pa} -> {pb})")

# ---------------------------------------------------------------- part 3: one code tool declared
w()
w("PART 3. The first call with ONE code tool declared in the request (seed 102, test_challenge; the server's own chat endpoint)")
T = collections.defaultdict(list)
with open(os.path.join(DATA14, "inkling-tools-units.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        T[r["arm"]].append(r)
NOTOOL = {"TD-F": "FP", "TD-M": "P1", "TD-U": "P2"}     # the same requests with no tool declared: the arms of part 1, seed 102
for arm, name in (("TD-F", "official weights"), ("TD-M", "M2"), ("TD-U", "public 2-bit file")):
    u = T.get(arm)
    if not u:
        w(f"    {arm} ({name}): no rows in this version")
        continue
    n = len(u)
    fe = sum(int(r["fenced_block"]) for r in u)
    tc = sum(int(r["tool_call"]) for r in u)
    dead = sum(not int(r["fenced_block"]) and not int(r["tool_call"]) for r in u)
    tried = [r for r in u if r["tool_code_runs"] != ""]
    ref = sum(plain(v) for v in FC[(NOTOOL[arm], 102)].values())
    line = (f"    {arm} ({name}): with no tool declared {ref} of 417 first replies have no code ({100 * ref / 417:.1f} %); with the tool: {n} first replies; "
            f"a well-formed tool call {tc} ({100 * tc / n:.1f} %); a fenced code block {fe} ({100 * fe / n:.1f} %); dead (neither) {dead}; ")
    if tried:
        ok = sum(int(r["tool_code_runs"]) for r in tried)
        line += (f"the tool-call code runs with no exception {ok} of {len(tried)} ({100 * ok / len(tried):.1f} %); "
                 f"it runs and shows output {sum(int(r['tool_code_shows_output']) for r in tried)}")
    else:
        line += "the code check of the tool calls is not in this version"
    w(line)
tf, tm = T.get("TD-F"), T.get("TD-M")
if tf and tm:
    ok = True
    for u in (tf, tm):
        tried = [r for r in u if r["tool_code_runs"] != ""]
        dead = sum(not int(r["fenced_block"]) and not int(r["tool_call"]) for r in u)
        ok = ok and dead <= 0.05 * len(u) and bool(tried) and sum(int(r["tool_code_runs"]) for r in tried) >= 0.8 * len(tried)
    w(f"    the reading words written before the rows (dead share 5 % or less AND 80 % or more of the code runs, for the official weights AND for M2): "
      f"{'declaring a code tool recovers the action on the client side' if ok else 'not met'}")

# ---------------------------------------------------------------- part 4: native tool calls with tools declared (BFCL)
w()
w("PART 4. Native tool calls with tools declared: BFCL v3 non-live AST, 1,000 entries, the official checker (temperature 0.001)")
BC = ("simple_python", "multiple", "parallel", "parallel_multiple")
BU = collections.defaultdict(dict)
bp = os.path.join(DATA14, "inkling-bfcl-entries.csv")
if os.path.exists(bp):
    with open(bp, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            BU[r["arm"]][(r["category"], r["entry"])] = r
for arm, name in (("FP", "official weights"), ("OURS", "M2"), ("UQ2", "public 2-bit file")):
    u = BU.get(arm)
    if not u:
        w(f"    {arm} ({name}): no rows in this version")
        continue
    per = [f"{c} {sum(int(r['pass']) for k, r in u.items() if k[0] == c)} / {sum(k[0] == c for k in u)}" for c in BC]
    k = sum(int(r["pass"]) for r in u.values())
    nc = sum(r["reply"] == "calls" for r in u.values())
    w(f"    {arm} ({name}): " + "; ".join(per) + f"; all {k} / {len(u)} ({100 * k / len(u):.1f} %); replies with tool calls {nc}, with none {len(u) - nc}")
for arm, name in (("OURS", "M2"), ("UQ2", "public 2-bit file")):
    if not BU.get("FP") or not BU.get(arm):
        continue
    F, X = BU["FP"], BU[arm]
    if set(F) != set(X):
        raise SystemExit(f"BFCL: the entries of FP and {arm} differ")
    cells, B, C, diffs = [], 0, 0, []
    for c in BC:
        ks = sorted(k for k in F if k[0] == c)
        b = sum(bool(int(F[k]["pass"]) and not int(X[k]["pass"])) for k in ks)
        cc = sum(bool(int(X[k]["pass"]) and not int(F[k]["pass"])) for k in ks)
        cells.append(f"{c}: FP only {b}, {arm} only {cc}, p {fp(sign_p(b, cc))}")
        B += b
        C += cc
        diffs += [int(X[k]["pass"]) - int(F[k]["pass"]) for k in ks]
    n = len(diffs)
    d = sum(diffs) / n
    rnd = random.Random(20261127)          # the study's bootstrap: 10,000 draws over entries, seed 20261127
    boots = sorted(sum(rnd.choices(diffs, k=n)) / n for _ in range(10000))
    lo, hi = boots[249], boots[9749]
    w(f"    {name} against the official weights, paired by entry: " + "; ".join(cells))
    w(f"      pooled: FP only {B}, {arm} only {C}, p {fp(sign_p(B, C))}; {arm} - FP {100 * d:+.1f} points, 95 % bootstrap interval [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    if arm == "OURS":
        below = d <= -0.03 and sign_p(B, C) < 0.01
        w("      the reading words written before any row ('M2 is clearly below the official weights on this channel' iff 3 points or more below AND "
          "pooled p < 0.01): " + ("M2 is clearly below the official weights on this channel" if below else "no loss on the native tool channel shown"))

txt = "\n".join(L) + "\n"
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "v14-habits.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(txt)
print(txt)
