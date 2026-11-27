#script 15 of the layout benchmark suite: runs the whole heuristic comparison
#of the paper (section 7) from start to finish

#what it does in plain words:
#  1. makes sure the inputs exist (embeddings from 04, clusters from 05) and
#     runs 04 if the embeddings are missing (they are not in git)
#  2. checks that 08 to 12 really share one setup - same rooms, same minimum
#     per room, same time budget, same seeds, same inputs - and stops if not
#  3. runs 08 (GRASP), 09 (Tabu), 10 (Matheuristic), 11 (VNS), 12 (Memetic)
#  4. runs 13, which compares them, runs the statistical tests and writes the
#     latex table for the paper (13 Heuristics Method Comparison/13_table_heuristics.tex)

#the five methods run at the same time, one process each. every process is
#held to a single thread (numpy and cp-sat), so each gets one core and the
#60 second budgets stay comparable. pass --sequential to run them one after
#the other instead (5x slower). to only rebuild the table from existing
#results, run 13 on its own

#how to run it (from anywhere):
#  python 15_run_heuristic_benchmark.py
#the console output of every script lands in
#15 Heuristic Benchmark/logs/

#libraries used in this script and where each one comes from:
#argparse, os, re, subprocess, sys and pathlib are python standard library,
#docs.python.org

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

#anchor everything to this scripts own location instead of wherever the
#terminal happens to be standing
BASE_DIR = Path(__file__).resolve().parent                   #...\Conference Layout
EXP_DIR = BASE_DIR.parent                                    #...\Experimentation & Model Choice
EMBEDDINGS_FILE = EXP_DIR / "Similarity Metrics" / "04 MiniLM Results" / "embeddings.npy"
CLUSTERS_FILE = EXP_DIR / "Hierarchical Clustering" / "05 Clustering Results" / "05_paper_clusters.csv"
LOG_DIR = BASE_DIR / "15 Heuristic Benchmark" / "logs"

#id -> (name, script)
METHODS = {
    "08": ("GRASP",        "08_room_layout_GRASP.py"),
    "09": ("Tabu",         "09_room_layout_tabu.py"),
    "10": ("Matheuristic", "10_room_layout_matheuristic.py"),
    "11": ("VNS",          "11_room_layout_VNP.py"),
    "12": ("Memetic",      "12_room_layout_memetic.py"),
}

#the settings every method must share for the comparison to be fair
SHARED = ["ROOM_CAPACITIES", "MIN_PAPERS_PER_ROOM", "TIME_BUDGET", "SEEDS",
          "EMBEDDINGS_FILE", "CLUSTERS_FILE"]

#one thread per process: numpy/blas would otherwise grab every core and the
#five parallel runs would steal time from each other
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


def read_setting(text, name):
    """the source text of a top-level setting, e.g. 'TIME_BUDGET = 60.0' -> '60.0',
    comments and extra spaces removed. multi-line dicts are read up to their
    closing brace."""
    m = re.search(rf"^{name}\s*=\s*", text, flags=re.M)
    if m is None:
        return None
    rest = text[m.end():]
    value = rest[:rest.index("}") + 1] if rest.startswith("{") else rest.split("\n", 1)[0]
    value = "\n".join(line.split("#", 1)[0] for line in value.splitlines())
    return " ".join(value.split())


def check_shared_setup():
    """stops with a message if 08 to 12 do not share one setup.
    returns the shared settings as source text."""
    settings = {key: {s: read_setting((BASE_DIR / script).read_text(encoding="utf-8"), s)
                      for s in SHARED}
                for key, (_, script) in METHODS.items()}
    ok = True
    for s in SHARED:
        values = {key: settings[key][s] for key in METHODS}
        if len(set(values.values())) != 1 or None in values.values():
            ok = False
            print(f"setting {s} differs between the scripts:")
            for key, v in values.items():
                print(f"  {key} {METHODS[key][0]:13s} {v}")
    if not ok:
        raise SystemExit("the methods do not share one setup, fix the scripts first")
    return settings["08"]


def run(script, cwd, log_name, env):
    """starts one script, its console output goes into the log folder."""
    log = open(LOG_DIR / log_name, "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, script], cwd=cwd, stdout=log,
                            stderr=subprocess.STDOUT, env=env), log


def main():
    ap = argparse.ArgumentParser(description="run the heuristic benchmark of section 7")
    ap.add_argument("--sequential", action="store_true",
                    help="run the methods one after the other instead of in parallel")
    args = ap.parse_args()

    setup = check_shared_setup()
    print("shared setup of 08 to 12:")
    for s in SHARED:
        print(f"  {s} = {setup[s]}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **SINGLE_THREAD}

    if not CLUSTERS_FILE.exists():
        raise SystemExit(f"missing {CLUSTERS_FILE}, run 05 first")
    if not EMBEDDINGS_FILE.exists():
        print("embeddings missing, running 04 ...")
        p, log = run("04_miniLM_similarity_model.py", EMBEDDINGS_FILE.parent.parent,
                     "04.log", os.environ.copy())
        if p.wait() != 0:
            raise SystemExit(f"04 failed, see {LOG_DIR / '04.log'}")
        log.close()

    minutes = float(setup["TIME_BUDGET"]) * len(eval(setup["SEEDS"])) / 60
    if args.sequential:
        minutes *= len(METHODS)
    print(f"\nrunning {', '.join(m[0] for m in METHODS.values())} "
          f"({'one after the other' if args.sequential else 'in parallel'}), "
          f"about {minutes:.0f} minutes ...")

    running = []
    for key, (name, script) in METHODS.items():
        p, log = run(script, BASE_DIR, f"{key}.log", env)
        running.append((key, name, p, log))
        if args.sequential:
            p.wait()
    failed = []
    for key, name, p, log in running:
        if p.wait() != 0:
            failed.append(f"{key} {name}")
        log.close()
        print(f"  {key} {name}: {'done' if p.returncode == 0 else 'FAILED'}")
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)} - see the logs in {LOG_DIR}")

    #the comparison, the statistical tests and the latex table
    p, log = run("13_layout_method_comparison.py", BASE_DIR, "13.log", env)
    p.wait()
    log.close()
    print((LOG_DIR / "13.log").read_text(encoding="utf-8"))
    return p.returncode


if __name__ == "__main__":
    raise SystemExit(main())
