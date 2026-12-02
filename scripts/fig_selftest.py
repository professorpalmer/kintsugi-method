"""Mutation self-test of the figure check (CPU only, about a minute).

    python -X utf8 scripts/fig_selftest.py

The figure check of scripts/reproduce.py compares the numbers that every figure plots (paper/figs/figvalues.json,
written by scripts/make_figs.py from the data) with the committed file. This test shows that the check catches a data
change, and that it does not raise a false alarm:

1. Control: a copy of data/appworld and of the two scripts that feed Figure 6 (gg_seed_tn.py, make_figs.py). The seed
   statistics and Figure 6 are recomputed on the copy. Its plotted numbers must EQUAL the committed ones.
2. Mutation: in the copy, one task of the shipped file on seed 100 (the first passed task of data/appworld/v3ac.csv) is
   set to failed. The same steps run again. The plotted numbers must DIFFER from the committed ones (the seed-pair
   score and the shipped - BF16 gap move), so the check of reproduce.py would fail on that data.

Exit code 0 only if both parts give the expected result. The copy is made in a temporary folder and removed.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PY = sys.executable
FIG = "fig6-seed-pairs"


def values_on(copy):
    env = dict(os.environ, FIGS_ROOT=copy)
    for args in (["scripts/gg_seed_tn.py"], ["scripts/make_figs.py", "--only", FIG]):
        r = subprocess.run([PY, "-X", "utf8"] + args, cwd=copy, env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            print(r.stdout[-1500:], r.stderr[-1500:])
            raise SystemExit(f"self-test: {' '.join(args)} failed on the copy")
    with open(os.path.join(copy, "paper", "figs", "figvalues-partial.json"), encoding="utf-8") as f:
        return json.load(f)[FIG]


def make_copy(tmp):
    for sub in ("data/appworld", "scripts"):
        shutil.copytree(os.path.join(ROOT, *sub.split("/")), os.path.join(tmp, *sub.split("/")))
    os.makedirs(os.path.join(tmp, "results"))
    os.makedirs(os.path.join(tmp, "paper", "figs"))


def main():
    with open(os.path.join(ROOT, "paper", "figs", "figvalues.json"), encoding="utf-8") as f:
        committed = json.load(f)[FIG]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        make_copy(tmp)
        control = values_on(tmp)
        same = control == committed
        print(f"{'ok  ' if same else 'FAIL'} control: the unchanged copy gives the committed numbers of {FIG}")
        ok &= same
        csvp = os.path.join(tmp, "data", "appworld", "v3ac.csv")
        lines = open(csvp, encoding="utf-8").read().splitlines()
        i = next(k for k in range(1, len(lines)) if lines[k].endswith(",1"))
        task = lines[i].split(",")[0]
        lines[i] = task + ",0"
        with open(csvp, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        mutated = values_on(tmp)
        moved = {k: (committed.get(k), mutated.get(k)) for k in committed if committed.get(k) != mutated.get(k)}
        print(f"{'ok  ' if moved else 'FAIL'} mutation: task {task} of the shipped file, seed 100, set to failed -> "
              f"{len(moved)} plotted number(s) of {FIG} move, so the figure check fails on that data")
        for k, (a, b) in sorted(moved.items()):
            print(f"       {k}: {a} -> {b}")
        ok &= bool(moved)
    print("self-test PASS" if ok else "self-test FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
