# Organizing Scientific Paper Conferences

Code for my master thesis. The tool takes a list of papers and a set of rooms, groups papers with similar topics, and puts each group in the same room.

## How it works

1. Turns each abstract into a vector with MiniLM.
2. Groups similar papers with hierarchical clustering.
3. Assigns the groups to rooms with a matheuristic: CP-SAT repeatedly re-places a few groups optimally while the rest stay fixed.
4. Checks how good the final layout is.

## How to run it

Install the packages:

```
pip install numpy pandas scipy torch sentence-transformers openreview-py dotenv ortools
```

Then run:

```
cd "Full Application"
python main.py --papers my_papers.csv --rooms 700,600,550
```

`--rooms` is the number of papers each room can hold. Each run saves its results in a new `Production N` folder.

The papers file needs one column of abstracts, called `Abstract` (or name it with `--abstract-col`). `Title` and a category column such as `Primary Area` are used as labels if present.

### Getting the papers from OpenReview

```
python fetch_openreview.py --venue NeurIPS.cc/2025/Conference
```

writes the accepted papers of the venue to `NeurIPS.cc_2025_Conference.csv`, ready for `main.py`. The venue id is the one on the conference page on openreview.net. The script reads your login from a `.env` file:

```
OPENREVIEW_USERNAME=you@example.org
OPENREVIEW_PASSWORD=your-password
```

or asks for it. Only venues on OpenReview API 2 (roughly 2023 onwards) are supported.

`--method grasp` uses GRASP instead of the default matheuristic. It needs no `ortools`, but scored lower in the benchmark.

## Folders

- `Full Application` is the finished tool.
- `Experimentation & Model Choice` has the tests I ran for the thesis: comparing models, clustering and different room layout methods.
