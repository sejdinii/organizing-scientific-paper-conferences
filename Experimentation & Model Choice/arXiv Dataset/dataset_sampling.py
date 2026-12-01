#dataset_sampling.py - step 2 of 2 for the arxiv sample: papers_dataset.csv in,
#papers_dataset_random_10K.csv out
#step 1 is dataset_gathering.py, which builds papers_dataset.csv from the arxiv snapshot

#takes a random 10,000 paper sample from papers_dataset.csv, with the same
#random seed every time so the sample is reproducible. run on the
#papers_dataset.csv from the 10 april 2026 snapshot, this gives exactly the
#Dataset/papers_dataset_random_10K.csv that the experiments use

#libraries used in this script and where each one comes from:
#pathlib is python standard library, docs.python.org
#pandas reads, samples and writes the csvs, mckinney 2010, github.com/pandas-dev/pandas

from pathlib import Path
import pandas as pd

#anchored to this scripts own folder so it runs from any terminal location
BASE_DIR = Path(__file__).resolve().parent          #...\arXiv Dataset
INPUT = BASE_DIR / "Dataset" / "papers_dataset.csv"
OUTPUT = BASE_DIR / "Dataset" / "papers_dataset_random_10K.csv"
N = 10_000
SEED = 42                                           #fixed seed = same sample every run

if not INPUT.exists():
    print(f"cannot find {INPUT} - run dataset_gathering.py first")
    raise SystemExit(1)

df = pd.read_csv(INPUT)
print(f"loaded {len(df)} papers, {len(df.columns)} columns: {list(df.columns)}")

sample = df.sample(n=N, random_state=SEED)
sample.to_csv(OUTPUT, index=False)
print(f"wrote {len(sample)} random papers to {OUTPUT.name}")

#quick look at the mix, so i can see its really cross-field
cat_col = next((c for c in df.columns if c.lower().replace("_", " ").strip()
                in ("primary area", "category", "categories", "primary category", "group")), None)
if cat_col:
    print(f"\npapers per {cat_col} in the sample:")
    print(sample[cat_col].value_counts().to_string())
