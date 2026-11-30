#script 14 of the layout benchmark suite: scores finished layouts with
#measures the pipeline never sees, next to the embedding similarity

#what it does in plain words:
#takes the papers csv and one or more layout csvs (ours from main.py, later the
#real neurips layout) and reports for each layout
#  - within-room minilm similarity S(a), the number the pipeline aims at
#  - pair agreement A(a) for every label column, e.g. the neurips primary area:
#    the share of within-room paper pairs that share the label
#  - keyword concentration: per author keyword, the share of its papers in its
#    most common room, averaged weighted by keyword size
#every number comes with the mean and spread of random layouts that use the
#same room sizes, since the raw values mean little on their own

#all layouts are scored on the papers they have in common, and the keyword
#size filter is the same for all of them, so the rows can be compared

#how to run it (from this folder, layouts from main.py):
#  python 14_label_metrics.py --papers "../Neurips Dataset/Dataset/neurips_accepted_submissions.csv"
#         --layout ours="../../Full Application/Production 3/layout.csv"
#--layout can be given several times, as name=path
#a layout csv needs a paper id column (its first column) and a room column.
#by default the ids are row numbers 1, 2, 3... of the papers file after
#dropping empty abstracts, exactly like main.py writes them. if the ids are
#real paper ids (e.g. the neurips Number), pass --papers-id-col Number

#outputs land in their own folder next to this script:
#14 Label Metrics/14_label_metrics.csv (another name with --out, e.g. for a
#second dataset, so the first file is not overwritten)

#libraries used in this script and where each one comes from:
#argparse, sys and pathlib are python standard library, docs.python.org
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#pandas reads and writes the csvs, mckinney 2010, github.com/pandas-dev/pandas

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#anchor everything to this scripts own location instead of wherever the
#terminal happens to be standing
BASE_DIR = Path(__file__).resolve().parent  #...\Conference Layout
OUT_DIR = BASE_DIR / "14 Label Metrics"

#the measures and the embedding step live in the finished tool, so the paper
#and the tool compute exactly the same numbers
APP_DIR = BASE_DIR.parent.parent / "Full Application"
for sub in ("Embeddings", "Layout Evaluation"):
    sys.path.insert(0, str(APP_DIR / sub))
from layout_evaluation import (within_room_similarity, pair_agreement,
                               normalise_keywords, keyword_concentration,
                               random_baseline)

N_TRIALS = 100          #random layouts per baseline, cheap enough to use many
SEED = 42               #fixed so the baseline is the same every run
MIN_KEYWORD_PAPERS = 5  #rarer keywords are trivially concentrated


def load_layout(path, papers, id_col):
    """layout csv -> one room name per row of papers (nan where the layout
    has no room for that paper)."""
    lay = pd.read_csv(path)
    if "room" not in lay.columns:
        raise SystemExit(f"{path} has no 'room' column, it has {list(lay.columns)}")
    lay_ids = lay[lay.columns[0]]
    if id_col is None:
        #row numbers 1, 2, 3... as main.py writes them
        paper_ids = pd.Series(range(1, len(papers) + 1))
    else:
        paper_ids = papers[id_col]
    room_of = dict(zip(lay_ids.astype(str), lay["room"].astype(str)))
    return np.array([room_of.get(str(i), np.nan) for i in paper_ids], dtype=object)


def main():
    ap = argparse.ArgumentParser(description="score layouts with label measures")
    ap.add_argument("--papers", required=True, help="the papers csv")
    ap.add_argument("--layout", action="append", required=True,
                    help="name=path of a layout csv, can be given several times")
    ap.add_argument("--abstract-col", default="Abstract")
    ap.add_argument("--papers-id-col", default=None,
                    help="column of the papers file the layout ids refer to "
                         "(default: row numbers, like main.py)")
    ap.add_argument("--label-col", action="append", default=None,
                    help="label column for pair agreement, can be given several "
                         "times (default: Primary Area if present)")
    ap.add_argument("--keyword-col", default="Keywords",
                    help="'; '-separated keyword column, skipped if missing")
    ap.add_argument("--out", default="14_label_metrics.csv",
                    help="file name inside the 14 Label Metrics folder")
    args = ap.parse_args()

    #same cleaning as main.py, so row numbers line up with its layouts
    papers = pd.read_csv(args.papers)
    papers = papers.dropna(subset=[args.abstract_col])
    papers = papers[papers[args.abstract_col].astype(str).str.strip().astype(bool)]
    papers = papers.reset_index(drop=True)

    label_cols = args.label_col or [c for c in ["Primary Area"] if c in papers.columns]
    for c in label_cols:
        if c not in papers.columns:
            raise SystemExit(f"no label column '{c}', the file has {list(papers.columns)}")

    #every layout as one room name per paper
    layouts = {}
    for spec in args.layout:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--layout needs name=path, got '{spec}'")
        layouts[name] = load_layout(path, papers, args.papers_id_col)

    #score all layouts on the papers they have in common
    common = np.ones(len(papers), dtype=bool)
    for name, rooms in layouts.items():
        placed = np.array([r == r for r in rooms])   #r == r is false for nan
        print(f"{name}: {placed.sum()} of {len(papers)} papers placed")
        common &= placed
    papers = papers[common].reset_index(drop=True)
    layouts = {name: rooms[common] for name, rooms in layouts.items()}
    print(f"scoring on the {len(papers)} papers all layouts share")

    #room names -> 0..R-1 per layout
    room_idx, room_count = {}, {}
    for name, rooms in layouts.items():
        codes, uniques = pd.factorize(rooms)
        room_idx[name], room_count[name] = codes, len(uniques)

    from embeddings_miniLM import embed
    emb = embed(papers[args.abstract_col].astype(str).tolist())

    #keyword filter: the upper bound is the smallest "largest room" over all
    #layouts, so every kept keyword fits into one room in every layout
    keywords = None
    if args.keyword_col in papers.columns:
        raw = papers[args.keyword_col].fillna("").astype(str)
        keywords = normalise_keywords([s.split(";") for s in raw])
        max_kw = min(int(np.bincount(a).max()) for a in room_idx.values())
        n_with = sum(1 for k in keywords if k)
        print(f"keywords: {n_with} of {len(papers)} papers have any; "
              f"kept keywords with {MIN_KEYWORD_PAPERS}-{max_kw} papers")
    else:
        print(f"no '{args.keyword_col}' column, keyword concentration skipped")

    rows = []
    for name in layouts:
        a, R = room_idx[name], room_count[name]
        sizes = np.bincount(a, minlength=R).tolist()

        metrics = {"similarity S(a)": lambda x: within_room_similarity(x, emb, R)[1]}
        for c in label_cols:
            labels = papers[c].values
            metrics[f"pair agreement A(a): {c}"] = (
                lambda x, labels=labels: pair_agreement(x, labels, R))
        detail = {}
        if keywords is not None:
            metrics["keyword concentration"] = lambda x: keyword_concentration(
                x, keywords, R, MIN_KEYWORD_PAPERS, max_kw)[0]
            detail["keyword concentration"] = (
                f"{keyword_concentration(a, keywords, R, MIN_KEYWORD_PAPERS, max_kw)[1]}"
                f" keywords with {MIN_KEYWORD_PAPERS}-{max_kw} papers")

        for metric, fn in metrics.items():
            value = fn(a)
            rnd_mean, rnd_std = random_baseline(sizes, fn, N_TRIALS, SEED)
            rows.append({
                "layout": name, "metric": metric,
                "value": round(value, 4),
                "random_mean": round(rnd_mean, 4),
                "random_std": round(rnd_std, 4),
                "lift": round(value - rnd_mean, 4),
                "ratio": round(value / rnd_mean, 3) if rnd_mean else float("nan"),
                "papers": len(a), "rooms": R,
                "detail": detail.get(metric, ""),
            })

    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(exist_ok=True)
    out.to_csv(OUT_DIR / args.out, index=False)
    print()
    print(out.drop(columns=["papers", "rooms"]).to_string(index=False))
    print(f"\nsaved to {OUT_DIR / args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
