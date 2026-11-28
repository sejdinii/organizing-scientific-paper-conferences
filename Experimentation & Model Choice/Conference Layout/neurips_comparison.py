#neurips_comparison.py - the shared engine of experiments 16 and 17

#both experiments ask the same question: take a group of papers that neurips
#really arranged into rooms, rearrange the same papers with my pipeline into
#rooms of exactly the same sizes, and score both layouts plus random layouts
#of the same sizes. they only differ in what a "room" is:
#16 = one row of poster boards inside one session (six separate runs)
#17 = one whole poster session (one run over all papers)
#so the shared work lives here once, and each experiment script stays short

#nothing in this file is a new method. the embedding, clustering, heuristic
#and every score are imported from the finished tool in Full Application, so
#the experiments compute exactly what the tool computes

#libraries used in this file and where each one comes from:
#random, sys, time and pathlib are python standard library, docs.python.org
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#pandas reads the csvs and builds the tables, mckinney 2010, github.com/pandas-dev/pandas

import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

#PATHS
#anchored to this files own location, so it works from any terminal folder
BASE_DIR = Path(__file__).resolve().parent                      #...\Conference Layout
DATA_DIR = BASE_DIR.parent / "Neurips Dataset" / "Dataset"
PAPERS_CSV = DATA_DIR / "neurips_accepted_submissions.csv"     #made by dataset_API.py
LAYOUT_CSV = DATA_DIR / "neurips_official_layout.csv"          #made by layout_API.py
APP_DIR = BASE_DIR.parent.parent / "Full Application"

#the finished tool. main.py itself adds its worker folders to the search path
#when it is imported, and running nothing at import time is guarded by its
#if __name__ == "__main__" line
sys.path.insert(0, str(APP_DIR))
import main as tool                                             #noqa: E402
from embeddings_miniLM import embed                             #noqa: E402
from hierarchical_clustering import (build_tree, cut_tree,      #noqa: E402
                                     cluster_info, similarity_table)
from Matheuristic import matheuristic, construct                #noqa: E402
from layout_evaluation import (within_room_similarity, pair_agreement,  #noqa: E402
                               normalise_keywords, keyword_concentration,
                               random_baseline)

#SETTINGS
#the same values script 14 uses for its label measures
N_TRIALS = 100            #random layouts per comparison
SEED = 42                 #fixed so the random layouts are the same every run
MIN_KEYWORD_PAPERS = 5    #rarer keywords are trivially concentrated

#how often the start-layout builder may try before i call a clustering too
#coarse for the rooms and cut the tree finer
FEASIBILITY_TRIES = 200


def load_san_diego():
    """the main track papers that stood on a board in san diego, with their
    session, row and slot. one line per paper, in the order of the papers csv."""

    for f in (PAPERS_CSV, LAYOUT_CSV):
        if not f.exists():
            raise SystemExit(f"could not find {f} - run dataset_API.py and layout_API.py first")

    papers = pd.read_csv(PAPERS_CSV)
    layout = pd.read_csv(LAYOUT_CSV)
    layout = layout[layout["venue"] == "San Diego"]

    #an inner merge keeps only papers that have a board, in papers csv order
    df = papers.merge(layout, on="Number", how="inner").reset_index(drop=True)

    #keywords become one cleaned set per paper, computed once on all papers so
    #the plural merging is the same in every room and every experiment
    df["keyword_set"] = normalise_keywords(
        [str(s).split(";") if s == s else [] for s in df["Keywords"]])
    return df


def embed_papers(df):
    #one embedding per paper, same model and settings as the tool
    return embed(df["Abstract"].astype(str).tolist())


def room_index(room_labels):
    """turns neurips room labels (row numbers or session numbers) into room
    numbers 0..R-1 in sorted order, and the seat count of every room."""
    labels = np.asarray(room_labels)
    rooms = np.sort(np.unique(labels))
    idx = np.searchsorted(rooms, labels)
    caps = np.bincount(idx, minlength=len(rooms))
    return idx, caps, rooms


def our_layout(emb, caps, verbose=True):
    """runs the tool's pipeline on these papers into rooms of exactly these
    sizes. returns (paper -> room array, info dict)."""

    n = len(emb)
    R = len(caps)
    t0 = time.perf_counter()

    #same cluster count rule as the tool: about ten papers per cluster, never
    #fewer clusters than rooms
    n_clusters = max(R, min(n, round(n / tool.PAPERS_PER_CLUSTER)))
    tree = build_tree(emb)

    #the tool re-cuts the tree finer when a cluster is bigger than the largest
    #room. small rooms that must end up exactly full add a second reason: the
    #clusters may be too chunky to add up to every room size. so i also check
    #that a legal start layout can be built, and cut finer until it can.
    #with one paper per cluster it always can, so this loop always ends.
    #the start builder is random, so it is seeded here - otherwise the
    #number of clusters could change from one run to the next
    random.seed(SEED)
    while True:
        labels = cut_tree(tree, n_clusters)
        cluster_ids, sizes, sums, clusters_pos = cluster_info(emb, labels)
        W = similarity_table(sums)
        fits = sizes.max() <= caps.max()
        buildable = fits and any(
            construct(sizes, caps, W, tool.MIN_PER_ROOM) is not None
            for _ in range(FEASIBILITY_TRIES))
        if buildable or n_clusters >= n:
            break
        n_clusters = min(n, n_clusters + max(1, n_clusters // 5))
        if verbose:
            print(f"    clusters do not pack into these rooms - re-cutting into {n_clusters}")

    #the heuristic with the tools own settings: 5 tries, time scaled to the
    #number of papers, best try kept
    budget = tool.auto_time_budget(n)
    if verbose:
        print(f"    {len(cluster_ids)} clusters (sizes {sizes.min()}-{sizes.max()}) "
              f"-> {R} rooms, matheuristic {tool.N_SEEDS} x {budget:.0f}s")
    best, _ = matheuristic(sizes, caps, W, tool.MIN_PER_ROOM, budget,
                           list(range(tool.N_SEEDS)), verbose=False)
    if best is None:
        raise SystemExit("the matheuristic found no legal layout for these rooms")

    info = {"clusters": len(cluster_ids), "cluster_min": int(sizes.min()),
            "cluster_max": int(sizes.max()), "seconds": round(time.perf_counter() - t0, 1)}
    return best[clusters_pos], info


def score_table(layouts, emb, areas, keyword_sets, caps):
    """scores every layout on the three measures, each next to the mean and
    spread of random layouts with the same room sizes. layouts is a dict
    name -> paper->room array. returns one row per layout and measure."""

    R = len(caps)
    #keywords bigger than the largest room can never sit in one room, so they
    #are left out, the same rule script 14 uses
    max_kw = int(caps.max())

    measures = {
        "similarity": lambda a: within_room_similarity(a, emb, R)[1],
        "primary area agreement": lambda a: pair_agreement(a, areas, R),
        "keyword concentration": lambda a: keyword_concentration(
            a, keyword_sets, R, MIN_KEYWORD_PAPERS, max_kw)[0],
    }

    rows = []
    for measure, fn in measures.items():
        #the random layouts only depend on the room sizes, which are the same
        #for every layout here, so one baseline per measure serves all of them
        rnd_mean, rnd_std = random_baseline(caps.tolist(), fn, N_TRIALS, SEED)
        for name, a in layouts.items():
            value = fn(a)
            rows.append({"layout": name, "measure": measure,
                         "value": round(value, 4),
                         "random_mean": round(rnd_mean, 4),
                         "random_std": round(rnd_std, 4),
                         "lift": round(value - rnd_mean, 4)})
    return rows


def compare(df, emb, room_labels, verbose=True):
    """the whole comparison for one group of papers: the neurips layout given
    by room_labels against my pipeline in the same rooms, both against random.
    returns (score rows, our paper->room array, neurips paper->room array,
    room labels in room order, info)."""

    neurips, caps, rooms = room_index(room_labels)
    ours, info = our_layout(emb, caps, verbose)

    #a safety check: my layout must use exactly the same seats as neurips
    assert (np.bincount(ours, minlength=len(caps)) == caps).all(), "room sizes differ"

    rows = score_table({"NeurIPS": neurips, "ours": ours}, emb,
                       df["Primary Area"].values, list(df["keyword_set"]), caps)
    info.update({"papers": len(df), "rooms": len(caps),
                 "room_min": int(caps.min()), "room_max": int(caps.max())})
    return rows, ours, neurips, rooms, info
