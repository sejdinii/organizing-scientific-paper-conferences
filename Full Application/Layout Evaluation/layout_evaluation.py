#layout_evaluation.py - step 5 of the pipeline: judges how good a layout really is

#the assignment heuristic optimizes a score built on whole clusters. with every room exactly
#full that score is equivalent to the paper-level similarity, otherwise it is
#close to it. this file measures the real thing: how similar are the ACTUAL
#papers that ended up sharing a room. it also answers "compared to what?" by scoring a
#random shuffle of the same papers into the same rooms - without that
#comparison point, a similarity number on its own means nothing.

#strict rule: this file knows nothing about csvs, users, rooms or paths.
#main.py hands it layouts and vectors, it hands back numbers and a table.

#the two measures here, average within-room paper similarity and the
#random-assignment baseline, are my own evaluation design, no external source

#the label measures (pair agreement on a category, keyword concentration)
#judge a layout with information the pipeline never sees, so they are not
#circular like the embedding similarity. main.py does not use them, the
#evaluation scripts in Experimentation & Model Choice do

#libraries used in this file and where each one comes from:
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#pandas builds the room summary table, mckinney 2010, github.com/pandas-dev/pandas

import numpy as np
import pandas as pd


def within_room_similarity(paper_room_idx, emb, R):
    """for each room: the average similarity between every pair of papers
    inside it. returns (one number per room, one overall number)."""

    per_room = np.full(R, np.nan)
    total_sim = 0.0
    total_pairs = 0.0

    for r in range(R):
        # which papers sit in room r
        idx = np.where(paper_room_idx == r)[0]
        nr = len(idx)

        # a room with 0 or 1 papers has no pairs to measure
        if nr < 2:
            continue

        # comparing every pair one by one would be millions of operations for
        # a big room. theres a shortcut: the sum of all pairwise dot products
        # can be computed from just the sum of the vectors -
        #   sum over pairs = (length of the summed vector squared
        #                     - sum of each vectors squared length) / 2
        # this only equals cosine similarity because our vectors are length 1,
        # so dont feed this anything unnormalized
        E = emb[idx]
        S = E.sum(axis=0)
        sim_sum = (float(S @ S) - float((E * E).sum())) / 2.0

        # number of pairs in a room of nr papers
        pairs = nr * (nr - 1) / 2.0

        per_room[r] = sim_sum / pairs
        total_sim += sim_sum
        total_pairs += pairs

    # the overall number weighs big rooms more, since they hold more pairs
    overall = total_sim / total_pairs if total_pairs > 0 else float("nan")
    return per_room, overall


def pair_agreement(paper_room_idx, labels, R):
    """fraction of within-room paper pairs whose two papers share a label,
    e.g. the neurips primary area. same pair-weighted form as the overall
    similarity above: the chance that two papers in the same room agree.
    papers with an empty label are left out of both counts."""

    labels = np.array([str(l).strip() if l is not None and l == l else ""
                       for l in labels], dtype=object)   # l == l drops nan
    has_label = labels != ""
    same = 0.0
    pairs = 0.0

    for r in range(R):
        lab = labels[(paper_room_idx == r) & has_label]
        nr = len(lab)
        if nr < 2:
            continue
        # pairs that agree = for every label, (papers with it choose 2)
        _, counts = np.unique(lab, return_counts=True)
        same += float((counts * (counts - 1) / 2.0).sum())
        pairs += nr * (nr - 1) / 2.0

    return same / pairs if pairs > 0 else float("nan")


def normalise_keywords(keyword_lists):
    """light cleaning of author keywords: lowercase, hyphens as spaces, single
    spaces, and a plural merged into its singular when both occur
    ("graph neural networks" -> "graph neural network"). nothing fancier -
    the noise left over hits every layout equally. returns one set per paper."""

    cleaned = [{" ".join(str(k).lower().replace("-", " ").split()) for k in kws} - {""}
               for kws in keyword_lists]
    vocab = set().union(*cleaned)

    def merge(k):
        if k.endswith("s") and not k.endswith("ss") and k[:-1] in vocab:
            return k[:-1]
        return k

    return [{merge(k) for k in kws} for kws in cleaned]


def keyword_concentration(paper_room_idx, keyword_sets, R, min_papers, max_papers):
    """for every keyword: the share of its papers that sit in its most common
    room. averaged over keywords, weighted by how many papers carry each one -
    "if i care about topic x, which share of the x posters is in one room".
    only keywords with min_papers..max_papers papers count: rarer ones are
    trivially concentrated, and ones bigger than a room can never be.
    returns (concentration, number of keywords that passed the filter)."""

    # keyword -> the rooms of all its papers
    rooms_of = {}
    for p, kws in enumerate(keyword_sets):
        for k in kws:
            rooms_of.setdefault(k, []).append(paper_room_idx[p])

    # weighting each keyword by its paper count m turns the average of
    # (papers in modal room / m) into (sum of modal-room papers / sum of m)
    in_modal = 0
    total = 0
    kept = 0
    for rooms in rooms_of.values():
        m = len(rooms)
        if m < min_papers or m > max_papers:
            continue
        in_modal += int(np.bincount(rooms, minlength=R).max())
        total += m
        kept += 1

    return (in_modal / total if total > 0 else float("nan")), kept


def random_assignment(room_sizes, rng):
    """deal papers randomly into rooms of exactly the given sizes."""
    N = int(sum(room_sizes))
    perm = rng.permutation(N)
    assign = np.empty(N, dtype=int)
    start = 0
    for r, size in enumerate(room_sizes):
        assign[perm[start:start + size]] = r
        start += size
    return assign


def random_baseline(room_sizes, metric_fn, n_trials=5, seed=42):
    """what a random shuffle of the same papers into the same room sizes
    scores on any measure. metric_fn takes a paper->room array and returns
    one number. returns (mean, standard deviation) over the shuffles."""

    # fixed seed so the baseline is the same every run - repeatable reports
    rng = np.random.default_rng(seed)
    vals = [metric_fn(random_assignment(room_sizes, rng)) for _ in range(n_trials)]
    return float(np.mean(vals)), float(np.std(vals))


def random_baseline_similarity(room_sizes, emb, R, n_trials=5, seed=42):
    """what a random shuffle of the same papers into the same room sizes
    scores. this is the comparison point that makes the real number readable:
    0.38 alone says little, 0.38 vs 0.11 random says the grouping works."""

    # average over a few shuffles so one lucky/unlucky deal doesnt mislead
    mean, _ = random_baseline(room_sizes,
                              lambda a: within_room_similarity(a, emb, R)[1],
                              n_trials, seed)
    return mean


def paper_similarity_of(assign, clusters_pos, embeddings, R):
    """convenience: takes a cluster->room layout, translates it to paper->room
    using clusters_pos, and returns the overall paper similarity. this is the
    small function main hands to the heuristic for per-try reporting."""
    paper_room_idx = assign[clusters_pos]
    _, overall = within_room_similarity(paper_room_idx, embeddings, R)
    return overall


def _room_loads(assign, sizes, R):
    # tiny local seat counter. the heuristics have their own copies - kept separate
    # on purpose so the step files never depend on each other
    loads = np.zeros(R, dtype=int)
    for i in range(len(assign)):
        loads[assign[i]] += int(sizes[i])
    return loads


def room_summary(assign, cluster_ids, sizes, caps, room_names, per_room_sim):
    """the human-readable table: one row per room with capacity, papers placed,
    fill percent, how many clusters, that rooms similarity, and which clusters."""

    R = len(caps)
    loads = _room_loads(assign, sizes, R)
    rows = []

    for r_i, r in enumerate(room_names):
        # which clusters ended up in this room
        placed = [cluster_ids[i] for i in range(len(cluster_ids)) if assign[i] == r_i]
        rows.append({
            "room": r,
            "capacity": int(caps[r_i]),
            "papers": int(loads[r_i]),
            "fill_pct": round(100 * loads[r_i] / caps[r_i], 1),
            "n_clusters": len(placed),
            "avg_paper_similarity": round(float(per_room_sim[r_i]), 4),
            "clusters": ", ".join(map(str, placed)),
        })

    return pd.DataFrame(rows)