#final analysis, script 13 of the layout benchmark suite
#compares the optimisation methods (07 exact + 08 to 12 heuristics) on the
#seed results each one wrote, and runs the statistical tests

#what it does in plain words:
#reads <id>_seed_results.csv for every method thats been run (any subset works), then
#builds one summary table (objective + similarity best/mean/std, time),
#computes each heuristics GAP to 07s proven optimum,
#runs a kruskal-wallis omnibus test across the heuristics on the objective,
#and pairwise mann-whitney u tests with holm correction,
#and writes the latex table for the paper
#every method must have been run with the SAME TIME_BUDGET and SEEDS, so all
#of them get the same number of equally long runs

#the runs of different methods are independent: seed 3 of one method and
#seed 3 of another share only the number, since each method draws its random
#numbers in its own order. so the tests are UNPAIRED - each method is a sample
#of independent runs, and the samples are compared as wholes
#the testing protocol, one rank-based omnibus test first and corrected pairwise
#tests after, follows demsar 2006 and garcia & herrera 2008
#the three tests themselves: kruskal & wallis 1952, mann & whitney 1947, holm 1979
#rank-based tests are used since nothing guarantees the objectives are normally
#distributed, and ranks dont care about that

#install once:  pip install scipy

#outputs land in their own folder next to this script:
#13 Heuristics Method Comparison/13_comparison_table.csv
#13 Heuristics Method Comparison/13_pairwise_mannwhitney.csv
#13 Heuristics Method Comparison/13_table_heuristics.tex   the table for the paper

#libraries used in this script and where each one comes from:
#pathlib is python standard library, docs.python.org
#numpy does the array math, harris et al. 2020, github.com/numpy/numpy
#pandas reads and writes the csvs, mckinney 2010, github.com/pandas-dev/pandas
#scipy provides the kruskal-wallis and mann-whitney tests, virtanen et al. 2020,
#github.com/scipy/scipy, stats docs at docs.scipy.org

from pathlib import Path
import numpy as np
import pandas as pd

#scipy is the one non-standard dependency here, so a failed import gets its own
#clear message instead of a confusing bare traceback
try:
    from scipy import stats
except ImportError:
    print("this script needs scipy:  pip install scipy")
    raise SystemExit(1)

#anchor everything to this scripts own location instead of wherever the
#terminal happens to be standing
BASE_DIR = Path(__file__).resolve().parent  #...\Conference Layout

#all outputs go into this sub-folder, created automatically if its missing
OUT_DIR = BASE_DIR / "13 Heuristics Method Comparison"
OUT_DIR.mkdir(exist_ok=True)

#each method wrote its csvs into its own result sub-folder, this maps the
#method id to a display name and to where its seed results file lives
METHODS = {                                          #id -> (display name, results file)
    "07": ("CP-SAT (exact)", "07 ILP Room Layout/07_seed_results.csv"),
    "08": ("GRASP",          "08 GRASP Room Layout/08_seed_results.csv"),
    "09": ("Tabu Search",    "09 Tabu Search Room Layout/09_seed_results.csv"),
    "10": ("Matheuristic",   "10 Matheuristic Room Layout/10_seed_results.csv"),
    "11": ("VNS",            "11 VNS Room Layout/11_seed_results.csv"),
    "12": ("Memetic",        "12 Memetic Room Layout/12_seed_results.csv"),
}
HEURISTICS = ["08", "09", "10", "11", "12"]          #the stochastic methods the tests compare, 07 is exact so it stays out
METRIC = "objective"                                 #the quantity the methods optimise, the tests run on this column
ALPHA = 0.05                                         #significance level, the usual 5 percent

#LOADING
#load whatever result files are present, a method that hasnt been run is
#simply skipped, so this works on any subset of 07 to 12
#set_index("seed") is what lets rows line up seed against seed across methods
data = {}
for key, (name, fname) in METHODS.items():
    p = BASE_DIR / fname
    if p.exists():
        df = pd.read_csv(p)
        if "seed" in df.columns:
            data[key] = df.set_index("seed").sort_index()

#nothing found at all means none of 07 to 12 have been run yet
if not data:
    print("no seed_results.csv files found in the method result folders. run 07-12 first.")
    raise SystemExit(1)

present = list(data.keys())
print("found results for:", ", ".join(f"{k} ({METHODS[k][0]})" for k in present))
missing = [k for k in METHODS if k not in data]
if missing:
    print("not run / skipped:", ", ".join(f"{k} ({METHODS[k][0]})" for k in missing))

#ALIGNING ON SHARED SEEDS
#the tests below are unpaired, but every method should still have the same
#runs - the same seeds and as many of them - so everything gets restricted to
#the seeds all methods have. set.intersection finds them
common = sorted(set.intersection(*[set(df.index) for df in data.values()]))
if not common:
    print("\nthe result files share no common seeds; cannot pair them.")
    print("re-run the methods with the SAME SEEDS, then try again.")
    raise SystemExit(1)
for k in present:
    if set(data[k].index) != set(common):
        print(f"note: {k} used a different seed set; restricting to the {len(common)} shared seeds.")
    data[k] = data[k].loc[common]
print(f"comparing on {len(common)} shared seeds: {common}")

#THE REFERENCE VALUE
#gaps need something to be gaps from
#if 07 proved optimality at least once, that proven value is the true optimum
#if 07 ran but never proved it, its best value is only an approximate reference
#and the note printed below says so, the gaps are then lower bounds not true gaps
#if 07 is missing entirely, the best heuristic value stands in (weakest case)
optimum = None
opt_note = ""
if "07" in data:
    df7 = data["07"]
    #the optimal column can arrive as booleans or as text depending on how
    #pandas read the csv, lowercasing and matching both forms covers it
    if "optimal" in df7.columns:
        is_opt = df7["optimal"].astype(str).str.lower().isin(["true", "1"])
    else:
        is_opt = pd.Series(False, index=df7.index)
    if is_opt.any():
        optimum = float(df7.loc[is_opt, METRIC].max())
        opt_note = f"proven optimum from 07 ({int(is_opt.sum())}/{len(df7)} runs proved optimal)"
    else:
        optimum = float(np.nanmax(df7[METRIC].to_numpy(float)))
        opt_note = ("07 did NOT prove optimality within the budget - using its best value as an "
                    "APPROXIMATE reference (gaps below are lower bounds, not true optimality gaps)")
else:
    optimum = max(float(np.nanmax(data[k][METRIC].to_numpy(float))) for k in present)
    opt_note = "no 07 results - using the best heuristic value as reference (NOT a proven optimum)"

print(f"\nreference: {optimum:.4f}")
print(f"  ({opt_note})")

#SUMMARY TABLE
#one row per method, best/mean/std of the objective, the gap to the reference
#in percent, mean similarity and mean seconds
#the nans are stripped first so a failed run doesnt poison the averages
#gap = how far below the reference in percent, 0 means the reference was matched
def stats_for(key):
    df = data[key]
    obj = df[METRIC].to_numpy(float)
    obj = obj[~np.isnan(obj)]
    sim = df["similarity"].to_numpy(float) if "similarity" in df.columns else np.array([np.nan])
    sim = sim[~np.isnan(sim)] if sim.size else np.array([np.nan])
    sec = df["seconds"].to_numpy(float) if "seconds" in df.columns else np.array([np.nan])
    gap_best = (optimum - obj.max()) / optimum * 100 if optimum > 0 and obj.size else np.nan
    gap_mean = (optimum - obj.mean()) / optimum * 100 if optimum > 0 and obj.size else np.nan
    return {
        "id": key, "method": METHODS[key][0],
        "obj_best": round(float(obj.max()), 2) if obj.size else np.nan,
        "obj_mean": round(float(obj.mean()), 2) if obj.size else np.nan,
        "obj_std": round(float(obj.std()), 3) if obj.size else np.nan,
        "gap_best_%": round(float(gap_best), 3),
        "gap_mean_%": round(float(gap_mean), 3),
        "sim_mean": round(float(np.nanmean(sim)), 4) if sim.size else np.nan,
        "mean_s": round(float(np.nanmean(sec)), 2) if sec.size else np.nan,
    }

table = pd.DataFrame([stats_for(k) for k in present])
table.to_csv(OUT_DIR / "13_comparison_table.csv", index=False)

print("\n================== SUMMARY ==================")
print(table.to_string(index=False))
print("(gap_%, = how far below the reference objective; 0 means it matched the optimum)")

#LATEX TABLE FOR THE PAPER
#the heuristics comparison table of the paper (section 7), ready to \input
#columns are the heuristics in the order of HEURISTICS, rows over the seeds:
#  best score        the highest objective of any seed
#  average score     the mean objective, the spread is its std (same as above)
#  paper similarity  the mean within-room paper similarity of the seeds
#  start layouts     layouts built from scratch per seed, the "starts" column
#                    08 to 12 write (grasp restarts, tabu trajectories,
#                    matheuristic restarts, 1 for vns, the population for memetic)
#the best value per row is bold, for the spread the smallest one
#the caption takes budget, clusters and rooms from the methods own metrics files
TABLE_NAMES = {"08": "GRASP", "09": "Tabu", "10": "Matheuristic", "11": "VNS", "12": "Memetic"}
tab_keys = [k for k in HEURISTICS if k in data]

def tex_int(x):
    #467788.4 -> 467\,788, a thin space as thousands separator
    return f"{int(round(x)):,}".replace(",", "\\,")

def tex_row(label, values, fmt, best=max):
    finite = [v for v in values if not np.isnan(v)]
    top = best(finite) if best and finite else None
    cells = ["--" if np.isnan(v) else
             (f"\\textbf{{{fmt(v)}}}" if top is not None and v == top else fmt(v))
             for v in values]
    return f"{label} & " + " & ".join(cells) + " \\\\"

if tab_keys:
    objs = {k: data[k][METRIC].dropna().to_numpy(float) for k in tab_keys}
    sims = {k: data[k]["similarity"].to_numpy(float) for k in tab_keys}
    starts = {k: data[k]["starts"].to_numpy(float) if "starts" in data[k].columns
              else np.array([np.nan]) for k in tab_keys}
    metrics = pd.read_csv(BASE_DIR / METHODS[tab_keys[0]][1].replace("seed_results", "optimization_metrics")).iloc[0]
    tex = "\n".join([
        "% written by 13_layout_method_comparison.py - do not edit by hand, rerun the script",
        "\\begin{table}",
        "\\centering",
        (f"\\caption{{Performance of the heuristics with a {metrics['time_budget_s']:g}\\,s time budget "
         f"per attempt ({int(metrics['n_clusters'])} clusters, {int(metrics['n_rooms'])} rooms, "
         f"{len(common)} attempts per method). Scores are $f(a)$ (Eq.~1); the spread is their "
         "standard deviation over the attempts. Paper similarity is the mean of $S$ (Eq.~2) over "
         "the attempts' layouts. Start layouts counts the layouts built from scratch per attempt. "
         "Best value per row in bold.}"),
        "\\label{tab:heuristics}",
        "\\begin{tabular}{l" + "r" * len(tab_keys) + "}",
        "\\hline",
        " & " + " & ".join(TABLE_NAMES[k] for k in tab_keys) + " \\\\",
        "\\hline",
        tex_row("Best score", [objs[k].max() for k in tab_keys], tex_int),
        tex_row("Average score", [objs[k].mean() for k in tab_keys], tex_int),
        tex_row("Spread (std)", [objs[k].std() for k in tab_keys], tex_int, best=min),
        tex_row("Paper similarity", [np.nanmean(sims[k]) for k in tab_keys], lambda v: f"{v:.4f}"),
        tex_row("Start layouts per attempt",
                [np.nan if np.isnan(starts[k]).all() else np.nanmean(starts[k]) for k in tab_keys],
                lambda v: f"{v:.1f}", best=None),
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    (OUT_DIR / "13_table_heuristics.tex").write_text(tex, encoding="utf-8")
    print("\nlatex table for the paper: 13 Heuristics Method Comparison/13_table_heuristics.tex")
    if any(np.isnan(starts[k]).all() for k in tab_keys):
        print("  note: some results have no 'starts' column (older runs), shown as --")

#STATISTICAL TESTS
#run on the objective, among the heuristics only, unpaired: each method is a
#sample of independent runs
#07 stays out since an exact solver isnt a random method, theres nothing to test
het = [k for k in HEURISTICS if k in data]
print("\n================== STATISTICAL TESTS (objective, unpaired) ==================")
if len(het) < 2:
    print("need at least two heuristics to compare; nothing to test.")
    raise SystemExit(0)

#one array of objectives per method, failed runs (nan) left out
obj_mat = {k: data[k][METRIC].dropna().to_numpy(float) for k in het}

#identical results everywhere are a legitimate outcome, not an error
#the tests would have nothing to work with, so the script says so plainly
#and still writes the pairwise file, so the output files always exist
all_values = np.concatenate([obj_mat[k] for k in het])
if np.allclose(all_values, all_values[0]):
    print("all heuristics produced the SAME objective on every run.")
    print("-> there is nothing to test: no method is better than another on this instance.")
    print("   (this is a legitimate result. to make the methods separate, shorten TIME_BUDGET")
    print("    or raise the cluster count in 05, then re-run everything and this script.)")
    pd.DataFrame([{"A": METHODS[a][0], "B": METHODS[b][0], "median_diff": 0.0,
                   "prob_A_beats_B": 0.5, "p_raw": None, "p_holm": None,
                   "note": "identical on all runs"}
                  for i, a in enumerate(het) for b in het[i + 1:]]
                 ).to_csv(OUT_DIR / "13_pairwise_mannwhitney.csv", index=False)
    print("\nsaved into: 13 Heuristics Method Comparison")
    raise SystemExit(0)

#KRUSKAL-WALLIS OMNIBUS TEST (kruskal & wallis 1952)
#one test across all the heuristics at once, run before any pairwise digging,
#which is the order the demsar 2006 protocol prescribes
#it ranks all runs of all methods together and asks whether the average rank
#of some method differs more than chance would allow. its the unpaired
#counterpart of the friedman test, and needs at least 3 methods to make sense
if len(het) >= 3:
    try:
        h, p_kw = stats.kruskal(*[obj_mat[k] for k in het])
        verdict = "a significant difference" if p_kw < ALPHA else "no significant difference"
        print(f"Kruskal-Wallis test across {len(het)} heuristics: H = {h:.3f}, p = {p_kw:.4g}")
        print(f"  -> {verdict} among the heuristics at alpha = {ALPHA}.")
    except Exception as e:
        p_kw = None
        print(f"Kruskal-Wallis test could not be computed: {e}")
else:
    p_kw = None
    print("(only two heuristics present - skipping Kruskal-Wallis, going straight to Mann-Whitney.)")

#PAIRWISE MANN-WHITNEY U TESTS (mann & whitney 1947)
#every pair of heuristics, two-sided, comparing the two sets of runs as wholes
#next to the p value two readable effect sizes:
#  median_diff     median of A minus median of B
#  prob_A_beats_B  U / (n_A * n_B), the chance that a random run of A scores
#                  higher than a random run of B (ties count half). 0.5 means
#                  no difference, 1.0 means every run of A beats every run of B
pairs = [(a, b) for i, a in enumerate(het) for b in het[i + 1:]]
raw = {}
rows = []
for a, b in pairs:
    da, db = obj_mat[a], obj_mat[b]
    median_diff = round(float(np.median(da) - np.median(db)), 4)
    if np.allclose(np.concatenate([da, db]), da[0]):
        rows.append({"A": METHODS[a][0], "B": METHODS[b][0], "median_diff": 0.0,
                     "prob_A_beats_B": 0.5, "p_raw": None, "note": "identical on all runs"})
        continue
    try:
        u, p = stats.mannwhitneyu(da, db, alternative="two-sided")
        raw[(a, b)] = p
        rows.append({"A": METHODS[a][0], "B": METHODS[b][0], "median_diff": median_diff,
                     "prob_A_beats_B": round(float(u) / (len(da) * len(db)), 3),
                     "p_raw": p, "note": ""})
    except Exception as e:
        rows.append({"A": METHODS[a][0], "B": METHODS[b][0], "median_diff": median_diff,
                     "prob_A_beats_B": None, "p_raw": None, "note": f"test failed: {e}"})

#HOLM-BONFERRONI CORRECTION (holm 1979)
#running ten tests at 5 percent each inflates the chance of a fluke finding,
#holm fixes that by sorting the p values smallest first and multiplying each
#by how many tests remain from its position, thats the (m - rank) factor
#the max(..., prev) keeps the adjusted values monotone, a later p is never
#allowed to end up smaller than an earlier one, which is part of holms procedure
#min(1.0, ...) caps everything at 1 since a probability cant go past it
holm = {}
if raw:
    ordered = sorted(raw.items(), key=lambda kv: kv[1])
    m = len(ordered)
    prev = 0.0
    for rank, (pairkey, p) in enumerate(ordered):
        adj = max(min(1.0, (m - rank) * p), prev)
        holm[pairkey] = adj
        prev = adj

#stitch the corrected p values back onto their rows, the method ids are looked
#up from the display names since the rows only carry the names
for row in rows:
    a = next(k for k in het if METHODS[k][0] == row["A"])
    b = next(k for k in het if METHODS[k][0] == row["B"])
    row["p_holm"] = holm[(a, b)] if (a, b) in holm else None

pair_table = pd.DataFrame(rows)[["A", "B", "median_diff", "prob_A_beats_B",
                                 "p_raw", "p_holm", "note"]]
pair_table.to_csv(OUT_DIR / "13_pairwise_mannwhitney.csv", index=False)

print("\npairwise Mann-Whitney U, two-sided (Holm-corrected):")
print(pair_table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(f"(median_diff = median of A minus median of B; prob_A_beats_B = chance a random run "
      f"of A beats one of B; p_holm < {ALPHA} means a real difference)")

#PLAIN VERDICT
#the highest mean objective gets named, and if no pairwise difference survived
#the correction the honest reading is a tie, and the tiebreak is simplicity or speed
best = max(het, key=lambda k: np.mean(obj_mat[k]))
print(f"\nhighest mean objective: {METHODS[best][0]} ({np.mean(obj_mat[best]):.2f})")
sig = [r for r in rows if r.get("p_holm") is not None and r["p_holm"] < ALPHA]
if not sig:
    print("but no pairwise difference is statistically significant after correction:")
    print("the heuristics are effectively tied on this instance - pick on simplicity or speed.")
print("\nsaved into: 13 Heuristics Method Comparison")
