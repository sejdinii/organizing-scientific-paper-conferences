#matheuristic.py - step 4 of the pipeline: clusters go in, a room layout comes out

#the job: put whole clusters into rooms so that similar clusters end up
#together, without ever going over a rooms seat limit. this is the method
#that won the benchmark against four other heuristics (script 13 in
#Experimentation & Model Choice), so its the one the tool uses by default.

#how it works in one breath: build a legal layout with a bit of randomness,
#then over and over LOCK most clusters where they are and let the exact
#solver cp-sat re-place a small FREE set of them perfectly, keeping the
#answer only when it improves. restart when it stalls, keep the best layout.
#cp-sat cannot handle all clusters at once, but solves a dozen in a blink -
#many small perfect decisions add up to one strong layout.

#strict rule: this file knows nothing about csvs, users or paths. it receives
#cluster sizes, room capacities and the similarity table W, and returns which
#cluster goes into which room. data in, data out. it does not depend on the
#other heuristic files either, so they can be removed without touching this one.

#the method: matheuristics, heuristics with a maths solver inside them, are
#collected in maniezzo, stutzle & voss 2010. fix-and-optimize was first used
#for lot sizing by helber & sahling 2010 and belongs to large neighborhood
#search (shaw 1998, pisinger & ropke 2010). applying it to capacitated
#clustering, the problem family of this tool, is gnagi & baumann 2021
#the start layout is the randomized greedy of grasp (feo & resende 1995),
#placing big clusters first, the classic decreasing-order idea from bin
#packing (johnson et al. 1974)

#libraries used in this file and where each one comes from:
#time and random are python standard library, docs.python.org
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#or-tools provides the cp-sat solver, perron & didier, google,
#github.com/google/or-tools, docs at developers.google.com/optimization

import time
import random

import numpy as np


# the dials of the method, the same values as the benchmark (script 10)

# how many clusters are freed for the exact solver in each step. bigger means
# better steps but far slower solves - the main dial of fix-and-optimize
FREE_SIZE = 12

# restart from a fresh layout after this many steps without any gain
STALL_ITERS = 30

# safety cap in seconds for each small exact solve
SUBSOLVE_TIME = 2.0

# cp-sat only works with whole numbers, so W is scaled by this and rounded
W_SCALE = 1000


# ---------------------------------------------------------------
# piece 1: the two small helpers
# ---------------------------------------------------------------

def cluster_objective(assign, W):
    """the score of a layout: total similarity of all cluster pairs that share a room."""
    R = int(assign.max()) + 1 if len(assign) else 0
    total = 0.0
    for r in range(R):
        members = np.where(assign == r)[0]
        # the /2 is there because W counts each pair twice (a-b and b-a)
        if len(members) > 1:
            total += W[np.ix_(members, members)].sum() / 2.0
    return total


def room_loads(assign, sizes, R):
    """counts how many papers currently sit in each room."""
    loads = np.zeros(R, dtype=int)
    for i in range(len(assign)):
        loads[assign[i]] += int(sizes[i])
    return loads


# ---------------------------------------------------------------
# piece 2: construct - build one complete legal layout from scratch
# ---------------------------------------------------------------

def construct(sizes, caps, W, min_per_room, rcl_size=3):
    """builds one full layout, greedy but with a little randomness.
    returns the layout, or None if it painted itself into a corner
    (the caller just tries again - thats normal, not an error)."""

    C = len(sizes)
    R = len(caps)
    assign = np.full(C, -1, dtype=int)   # -1 means "not placed yet"
    loads = np.zeros(R, dtype=int)

    # big clusters first - they are the hardest to fit
    order = sorted(range(C), key=lambda k: -sizes[k])

    # phase 1: bring every room up to min_per_room papers (no empty rooms)
    for r in range(R):
        while loads[r] < min_per_room:
            fitting = [i for i in order if assign[i] == -1 and loads[r] + sizes[i] <= caps[r]]
            if not fitting:
                return None
            # random pick among the top few, so every start is different
            i = random.choice(fitting[:rcl_size])
            assign[i] = r
            loads[r] += int(sizes[i])

    # phase 2: every remaining cluster, biggest first, goes to one of the
    # few rooms where it adds the most similarity
    for i in order:
        if assign[i] != -1:
            continue
        feasible = [r for r in range(R) if loads[r] + sizes[i] <= caps[r]]
        if not feasible:
            return None
        scored = []
        for r in feasible:
            members = np.where(assign == r)[0]
            gain = W[i, members].sum() if len(members) > 0 else 0.0
            scored.append((gain, r))
        scored.sort(reverse=True)
        _, chosen = random.choice(scored[:rcl_size])
        assign[i] = chosen
        loads[chosen] += int(sizes[i])

    return assign


# ---------------------------------------------------------------
# piece 3: fix-and-optimize - re-place a few clusters exactly
# ---------------------------------------------------------------

def fix_and_optimize(assign, F, sizes, caps, W_int, min_per_room, deadline):
    """locks every cluster except the ones in F, and lets cp-sat put the F
    clusters into the best rooms given the seats the locked ones take up.
    returns a new layout (unchanged if the solver found nothing)."""

    from ortools.sat.python import cp_model

    C = len(sizes)
    R = len(caps)
    Fset = set(F)

    # what the locked clusters already use: seats per room, and who sits where
    locked_load = np.zeros(R, dtype=int)
    fixed_in_room = [[] for _ in range(R)]
    for d in range(C):
        if d in Fset:
            continue
        locked_load[assign[d]] += int(sizes[d])
        fixed_in_room[assign[d]].append(d)

    # the small model: y[c][r] says free cluster c goes to room r,
    # room_f[c] holds the same choice as one number for the pair rules
    m = cp_model.CpModel()
    y = {c: [m.NewBoolVar(f"y_{c}_{r}") for r in range(R)] for c in F}
    room_f = {c: m.NewIntVar(0, R - 1, f"rf_{c}") for c in F}
    for c in F:
        m.Add(sum(y[c][r] for r in range(R)) == 1)
        m.Add(room_f[c] == sum(r * y[c][r] for r in range(R)))
        # start the solver from where the cluster sits now
        for r in range(R):
            m.AddHint(y[c][r], 1 if assign[c] == r else 0)

    # locked seats plus free seats must stay within every rooms limits,
    # so the answer is always legal in the full layout
    for r in range(R):
        load_r = locked_load[r] + sum(int(sizes[c]) * y[c][r] for c in F)
        m.Add(load_r <= int(caps[r]))
        m.Add(load_r >= min_per_room)

    # the score has two halves. first: a free cluster joining a room earns its
    # similarity to the locked clusters there, a number known up front
    obj = []
    for c in F:
        for r in range(R):
            if fixed_in_room[r]:
                coef = int(W_int[c, fixed_in_room[r]].sum())
                if coef:
                    obj.append(coef * y[c][r])

    # second: two free clusters landing together. s is true exactly when they
    # share a room - both directions are enforced, so negative weights work too
    for a in range(len(F)):
        for b in range(a + 1, len(F)):
            c, d = F[a], F[b]
            if W_int[c, d] == 0:
                continue
            s = m.NewBoolVar(f"s_{c}_{d}")
            m.Add(room_f[c] == room_f[d]).OnlyEnforceIf(s)
            m.Add(room_f[c] != room_f[d]).OnlyEnforceIf(s.Not())
            obj.append(int(W_int[c, d]) * s)
    m.Maximize(sum(obj))

    # one thread keeps each small solve cheap. the time cap is SUBSOLVE_TIME or
    # whats left of the budget, never below 0.05s so it never gets zero time
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = max(
        0.05, min(SUBSOLVE_TIME, deadline - time.perf_counter()))
    status = solver.Solve(m)

    new = assign.copy()
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for c in F:
            for r in range(R):
                if solver.Value(y[c][r]) == 1:
                    new[c] = r
                    break
    return new


# ---------------------------------------------------------------
# piece 4: the main loop - construct, fix-and-optimize, restart, keep the best
# ---------------------------------------------------------------

def matheuristic(sizes, caps, W, min_per_room, time_budget, seeds,
                 rcl_size=3, verbose=True, similarity_fn=None):
    """runs the whole method. for every seed: build a start, improve it with
    fix-and-optimize steps, restart when it stalls, until time_budget seconds
    are up. keeps the best layout over all seeds.
    returns (best_layout, seed_rows) where seed_rows is one result dict per seed.

    similarity_fn is optional: a function that scores a layout by paper-level
    similarity, used only for reporting - the search never looks at it."""

    # fail early with a clear message if or-tools is missing
    try:
        from ortools.sat.python import cp_model  # noqa: F401
    except ImportError:
        raise SystemExit("the matheuristic needs or-tools:  pip install ortools")

    C = len(sizes)
    W_int = np.rint(W * W_SCALE).astype(np.int64)

    seed_rows = []
    global_best_obj = -np.inf
    global_best = None

    for seed in seeds:
        # same seed = same random choices. the stop is a wall clock, so a
        # faster machine can still get further within the same budget
        random.seed(seed)
        np.random.seed(seed)

        seed_best_obj = -np.inf
        seed_best = None
        restarts = 0
        steps = 0
        t_seed = time.perf_counter()
        deadline = t_seed + time_budget

        while time.perf_counter() < deadline:
            # the random build can dead end, so it keeps trying until it
            # succeeds or the time is up. with small rooms that must be
            # exactly full, most attempts fail - giving up after a fixed
            # number would end the seed early and waste its budget
            cur = None
            while cur is None and time.perf_counter() < deadline:
                cur = construct(sizes, caps, W, min_per_room, rcl_size)
            if cur is None:
                break
            cur_obj = cluster_objective(cur, W)
            restarts += 1
            if cur_obj > seed_best_obj:
                seed_best_obj = cur_obj
                seed_best = cur.copy()

            # improve: free a random handful, re-place them exactly, keep
            # the result only if it is strictly better
            stall = 0
            while time.perf_counter() < deadline and stall < STALL_ITERS:
                F = random.sample(range(C), min(FREE_SIZE, C))
                new = fix_and_optimize(cur, F, sizes, caps, W_int,
                                       min_per_room, deadline)
                steps += 1
                new_obj = cluster_objective(new, W)
                # the 1e-9 ignores float noise pretending to be an improvement
                if new_obj > cur_obj + 1e-9:
                    cur, cur_obj = new, new_obj
                    stall = 0
                    if cur_obj > seed_best_obj:
                        seed_best_obj = cur_obj
                        seed_best = cur.copy()
                else:
                    stall += 1

        # one result row per seed, for the report at the end
        row = {"seed": seed, "objective": round(seed_best_obj, 4),
               "restarts": restarts, "steps": steps,
               "seconds": round(time.perf_counter() - t_seed, 2)}
        if similarity_fn is not None and seed_best is not None:
            row["similarity"] = round(float(similarity_fn(seed_best)), 4)
        seed_rows.append(row)

        if verbose:
            sim_txt = f"  similarity {row['similarity']:.4f}" if "similarity" in row else ""
            print(f"  seed {seed:>2}: objective {seed_best_obj:12.2f}{sim_txt}  "
                  f"({restarts} restarts, {steps} steps)")

        if seed_best is not None and seed_best_obj > global_best_obj:
            global_best_obj = seed_best_obj
            global_best = seed_best.copy()

    return global_best, seed_rows
