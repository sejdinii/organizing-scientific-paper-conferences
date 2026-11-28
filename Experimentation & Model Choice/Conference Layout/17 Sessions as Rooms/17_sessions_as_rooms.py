#script 17 - sessions as rooms: the real neurips 2025 poster sessions against my pipeline

#the question: neurips split its san diego posters over six poster sessions.
#if every session is one room, with a capacity equal to the number of papers
#neurips put in it, how topically coherent are the real sessions, and how
#coherent would they be if my pipeline decided which paper goes to which one?

#one thing to read every result of this script with: neurips spread the
#topics over the sessions on purpose, so every topic shows up every day.
#their sessions are expected to score close to random. that reflects a
#different goal, not a failed grouping, and has to be reported that way

#how it works (one run over all papers):
#  1. every main track paper that stood on a san diego board, with its session
#  2. every session becomes a room whose capacity is its number of papers
#  3. my pipeline (minilm, ward, matheuristic) fills the same six rooms exactly
#  4. both layouts get scored on the same three measures as script 16
#     (similarity, primary area agreement, keyword concentration), next to
#     random layouts with the same room sizes

#outputs land in Results next to this script:
#17_results.csv        one line per layout and measure
#17_room_summary.csv   per session: papers, similarity and the three most
#                      common primary areas, under the real and under my layout
#17_layout.csv         every paper with its real session and the session i gave it

#libraries used in this script and where each one comes from:
#sys and pathlib are python standard library, docs.python.org
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#pandas builds and writes the tables, mckinney 2010, github.com/pandas-dev/pandas

import sys
from pathlib import Path

import numpy as np
import pandas as pd

#the shared engine sits one folder up, next to the other layout scripts
HERE = Path(__file__).resolve().parent                  #...\Conference Layout\17 Sessions as Rooms
sys.path.insert(0, str(HERE.parent))
import neurips_comparison as nc                         #noqa: E402

OUT_DIR = HERE / "Results"


def top_areas(areas, k=3):
    #the k most common primary areas with their counts, e.g. "deep_learning (412); ..."
    counts = pd.Series(areas).value_counts().head(k)
    return "; ".join(f"{a} ({c})" for a, c in counts.items())


def main():
    df = nc.load_san_diego()
    print(f"{len(df)} main track papers on a san diego board, "
          f"{df['session'].nunique()} sessions")

    emb = nc.embed_papers(df)
    rows, ours, neurips, sessions, info = nc.compare(df, emb, df["session"].values)

    results = pd.DataFrame(rows)[["layout", "measure", "value",
                                  "random_mean", "random_std", "lift"]]

    #per session: what is inside it under the real and under my layout
    R = len(sessions)
    areas = df["Primary Area"].values
    sim_neurips, _ = nc.within_room_similarity(neurips, emb, R)
    sim_ours, _ = nc.within_room_similarity(ours, emb, R)
    room_summary = pd.DataFrame([{
        "session": int(sessions[r]),
        "papers": int((neurips == r).sum()),
        "NeurIPS_similarity": round(float(sim_neurips[r]), 4),
        "ours_similarity": round(float(sim_ours[r]), 4),
        "NeurIPS_top_areas": top_areas(areas[neurips == r]),
        "ours_top_areas": top_areas(areas[ours == r]),
    } for r in range(R)])

    OUT_DIR.mkdir(exist_ok=True)
    results.to_csv(OUT_DIR / "17_results.csv", index=False)
    room_summary.to_csv(OUT_DIR / "17_room_summary.csv", index=False)
    pd.DataFrame({"Number": df["Number"], "Title": df["Title"],
                  "neurips_session": sessions[neurips], "our_session": sessions[ours],
                  "Primary Area": df["Primary Area"]}).to_csv(OUT_DIR / "17_layout.csv", index=False)
    pd.DataFrame([info]).to_csv(OUT_DIR / "17_run_info.csv", index=False)

    print("\n=== sessions as rooms ===")
    print(results.to_string(index=False))
    print("\n=== what each session holds ===")
    print(room_summary.to_string(index=False))
    print(f"\nsaved to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
