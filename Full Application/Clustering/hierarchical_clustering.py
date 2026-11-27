#clustering.py - step 3 of the pipeline: vectors go in, clusters come out

#ward clustering builds a family tree of all papers, bottom up: the two most
#similar groups merge first, then the next, until everything is one big group.
#the tree then gets cut at a chosen height and gives n_clusters small topic boxes.

#this file also computes what the assignment heuristic needs to know about the clusters:
#how many papers each one holds, the sum of its paper vectors, and the
#cluster-vs-cluster similarity table W. that way the heuristic only
#has to decide which cluster goes into which room, nothing else.

#strict rule: this file knows nothing about csvs, users, rooms or paths.
#main.py hands it the vectors, it hands back clusters. data in, data out.

#the method, wards hierarchical clustering (ward 1963)
#the fast tree-building algorithms scipy runs underneath are mullner 2011
#the heuristics this file feeds are cited in full inside Matheuristic.py and GRASP.py

#libraries used in this file and where each one comes from:
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#scipy builds and cuts the ward tree, virtanen et al. 2020,
#github.com/scipy/scipy, docs at docs.scipy.org (scipy.cluster.hierarchy)

import numpy as np


def build_tree(embeddings):
    """builds the ward merge tree once. cutting it later is nearly free."""

    # scipy is heavy and slow to load, so we import it only when this function
    # is actually called. never called = never loaded. the slow loading only
    # happens on the first call - after that its already in memory
    from scipy.cluster.hierarchy import linkage

    # ward wants the raw vectors, not a similarity matrix. and because our
    # vectors are length 1, euclidean distance and cosine similarity agree -
    # so this really is grouping by topic. dont feed it anything unnormalized
    return linkage(embeddings, method="ward")


def cut_tree(tree, n_clusters):
    """cuts the finished tree into n_clusters groups."""
    from scipy.cluster.hierarchy import fcluster

    # returns one label per paper, in the same order as the papers went in
    # (row 7 of the embeddings = label 7 here). labels start at 1, not 0
    return fcluster(tree, t=n_clusters, criterion="maxclust")


def cluster(embeddings, n_clusters):
    """convenience: build the tree and cut it in one call."""
    return cut_tree(build_tree(embeddings), n_clusters)


def cluster_info(embeddings, labels):
    """describes the clusters for the heuristic: sizes, the sum of each clusters paper
    vectors, and which cluster each paper sits in.
    returns (cluster_ids, sizes, sums, clusters_pos)."""

    labels = np.asarray(labels)

    # the distinct cluster labels, sorted (1, 2, 3, ...)
    cluster_ids = np.unique(labels)
    C = len(cluster_ids)

    sizes = np.zeros(C, dtype=int)
    sums = np.zeros((C, embeddings.shape[1]), dtype=np.float64)

    for i, c in enumerate(cluster_ids):
        mask = labels == c

        # size = simply how many papers carry this label
        sizes[i] = mask.sum()

        # the plain sum of the clusters vectors - not the mean, and not
        # scaled to length 1. similarity_table explains why the sum is exact
        sums[i] = embeddings[mask].sum(axis=0)

    # clusters_pos: for every paper, the row number of its cluster in
    # sizes/sums. this is the link that lets us translate a cluster->room
    # answer back into a paper->room answer at the end
    id_to_pos = {c: i for i, c in enumerate(cluster_ids)}
    clusters_pos = np.array([id_to_pos[c] for c in labels])

    return cluster_ids, sizes, sums, clusters_pos


def similarity_table(sums):
    """the table W that the heuristic optimizes on: W[a][b] = how alike clusters a and b are."""

    # W[a][b] = sum_a . sum_b, which is exactly the total cosine similarity
    # over every paper pair with one paper in a and one in b (the vectors are
    # length 1). so the score of a layout, the sum of W over cluster pairs
    # sharing a room, is the total similarity of all paper pairs sharing a
    # room, minus the pairs inside a cluster, which no layout can change.
    # with every room exactly full that total has a fixed number of pairs, so
    # maximizing the score maximizes the average within-room paper
    # similarity itself. no clipping: a negative entry is a real penalty
    W = sums @ sums.T

    # zero the diagonal so a cluster cant score points for being with itself
    np.fill_diagonal(W, 0.0)
    return W