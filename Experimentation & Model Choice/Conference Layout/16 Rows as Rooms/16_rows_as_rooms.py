#script 16 - rows as rooms: the real neurips 2025 poster rows against my pipeline

#the question: inside one poster session, neurips lined its posters up in rows
#of up to 20 boards, sorted by the topic label each author picked. if i hand
#my pipeline the very same papers and rows of the very same sizes, do its rows
#hold papers that belong together better than the real ones?

#how it works, once per san diego poster session (six sessions, six runs):
#  1. the papers of that session and the real row each one stood in
#  2. every row becomes a room whose capacity is the number of papers in it
#  3. my pipeline (minilm, ward, matheuristic) fills the same rooms exactly
#  4. both layouts get scored on three measures, next to random layouts with
#     the same room sizes:
#     - similarity: average minilm similarity of papers sharing a row
#     - primary area agreement: share of paper pairs in a row with the same
#       openreview primary area
#     - keyword concentration: per author keyword, the share of its papers
#       that sit in its most common row
#the last two use information the pipeline never sees, so they are a fair
#check on a pipeline that optimises minilm similarity itself

#only main track papers are used, since only they have a primary area and
#keywords in the papers csv. the real rows also held datasets & benchmarks,
#position and journal posters, so the rooms here are those rows without them

#outputs land in Results next to this script:
#16_results_per_session.csv  one line per session, layout and measure
#16_summary.csv              the six sessions summed up per layout and measure
#16_layouts.csv              every paper with its real row and the row i gave it

#libraries used in this script and where each one comes from:
#sys and pathlib are python standard library, docs.python.org
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#pandas builds and writes the tables, mckinney 2010, github.com/pandas-dev/pandas
#scipy gives the wilcoxon signed-rank test, virtanen et al. 2020, github.com/scipy/scipy

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#the shared engine sits one folder up, next to the other layout scripts
HERE = Path(__file__).resolve().parent                  #...\Conference Layout\16 Rows as Rooms
sys.path.insert(0, str(HERE.parent))
import neurips_comparison as nc                         #noqa: E402

OUT_DIR = HERE / "Results"


def main():
    df = nc.load_san_diego()
    print(f"{len(df)} main track papers on a san diego board")

    #embedding once for all papers, then each session takes its own rows of it
    emb = nc.embed_papers(df)

    all_rows, layouts, infos = [], [], []
    for session in sorted(df["session"].unique()):
        mask = (df["session"] == session).to_numpy()
        sub = df[mask].reset_index(drop=True)
        print(f"\nsession {session}: {len(sub)} papers in {sub['row'].nunique()} rows")

        rows, ours, neurips, room_labels, info = nc.compare(sub, emb[mask], sub["row"].values)
        for r in rows:
            r["session"] = int(session)
        all_rows += rows
        infos.append({"session": int(session), **info})

        #which real row and which of my rows every paper got, for checking by eye
        layouts.append(pd.DataFrame({
            "Number": sub["Number"], "Title": sub["Title"], "session": int(session),
            "neurips_row": room_labels[neurips], "our_row": room_labels[ours],
            "Primary Area": sub["Primary Area"]}))

        for r in rows:
            print(f"    {r['layout']:8s} {r['measure']:24s} {r['value']:.4f}  "
                  f"(random {r['random_mean']:.4f}, lift {r['lift']:+.4f})")

    results = pd.DataFrame(all_rows)[["session", "layout", "measure", "value",
                                      "random_mean", "random_std", "lift"]]

    #SUMMARY OVER THE SIX SESSIONS
    #per measure: the average of each layout, how many sessions my layout
    #beats the real one, and a wilcoxon signed-rank test on the six paired
    #differences (paired, since both layouts use the same papers and rows).
    #with six pairs the smallest possible two-sided p is 2/64 = 0.031
    summary = []
    for measure, part in results.groupby("measure", sort=False):
        wide = part.pivot(index="session", columns="layout", values="value")
        rnd = part.groupby("session")["random_mean"].first()
        diff = wide["ours"] - wide["NeurIPS"]
        p = stats.wilcoxon(wide["ours"], wide["NeurIPS"]).pvalue if (diff != 0).any() else 1.0
        summary.append({"measure": measure,
                        "NeurIPS_mean": round(wide["NeurIPS"].mean(), 4),
                        "ours_mean": round(wide["ours"].mean(), 4),
                        "random_mean": round(rnd.mean(), 4),
                        "ours_minus_NeurIPS": round(diff.mean(), 4),
                        "sessions_ours_better": int((diff > 0).sum()),
                        "sessions": len(diff),
                        "wilcoxon_p": round(float(p), 4)})
    summary = pd.DataFrame(summary)

    OUT_DIR.mkdir(exist_ok=True)
    results.to_csv(OUT_DIR / "16_results_per_session.csv", index=False)
    summary.to_csv(OUT_DIR / "16_summary.csv", index=False)
    pd.concat(layouts).to_csv(OUT_DIR / "16_layouts.csv", index=False)
    pd.DataFrame(infos).to_csv(OUT_DIR / "16_run_info.csv", index=False)

    print("\n=== summary over the six sessions ===")
    print(summary.to_string(index=False))
    print(f"\nsaved to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
