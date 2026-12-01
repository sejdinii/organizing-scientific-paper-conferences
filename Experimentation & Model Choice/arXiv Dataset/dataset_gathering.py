#dataset_gathering.py - step 1 of 2 for the arxiv sample: the arxiv snapshot in,
#papers_dataset.csv out (about 11,000 papers per arxiv group)
#step 2 is dataset_sampling.py, which draws the 10,000 paper sample from it

#where the input comes from:
#the arxiv metadata snapshot published by cornell university on kaggle,
#kaggle.com/datasets/Cornell-University/arxiv, file arxiv-metadata-oai-snapshot.json
#(one paper per line, about 5.2 GB). the copy i used was downloaded on 10 april 2026.
#arxiv keeps adding papers and kaggle updates the snapshot, so a newer download
#gives a slightly different papers_dataset.csv. the sample used in the paper is
#kept in Dataset/papers_dataset_random_10K.csv, so nothing needs to be rebuilt
#to rerun the experiments
#download it with the kaggle command line tool (pip install kaggle):
#  kaggle datasets download -d Cornell-University/arxiv
#and put the unzipped json into the Dataset folder next to this script

#the json and papers_dataset.csv are too big for github and are gitignored

#libraries used in this script and where each one comes from:
#json, csv, collections and pathlib are python standard library, docs.python.org

import json
import csv
from collections import Counter
from pathlib import Path

#anchored to this scripts own folder so it runs from any terminal location
BASE_DIR = Path(__file__).resolve().parent          #...\arXiv Dataset
filepath = BASE_DIR / "Dataset" / "arxiv-metadata-oai-snapshot.json"
output_path = BASE_DIR / "Dataset" / "papers_dataset.csv"

if not filepath.exists():
    print(f"could not find {filepath} - download the snapshot first, see the top of this file")
    raise SystemExit(1)

#going through the arxiv json file (3 million papers) and pulling out
#only the papers that belong to our 9 main arxiv groups
#we want around 11,000 papers per group, distributed equally across subcategories
#so the model gets exposed to all types of content within each group

#the 9 groups are: Computer Science, Mathematics, Physics, Statistics,
#Electrical Engineering, Economics, Quantitative Biology,
#Quantitative Finance and Nonlinear Sciences

#within each group there are subcategories (e.g. cs.CV, cs.LG, cs.AI for CS)
#we split the 11,000 equally between all subcategories
#e.g. CS has 40 subcategories so each one gets about 275 papers
#this is done so the model doesnt end up learning one type of CS paper
#more then another, it should see equal amounts of everything

#the json file is read twice:
# -> count subcategories per group and how many papers each has
#     this is needed to calculate how many papers to take from each subcategory
# -> collect the actual papers using the caps calculated in previous step

#11,000 chosen because the smallest group (economics) has around 11k papers total
#so this is the maximum we can set without economics running out of papers
#every other group has way more then 11k so they wont have any issues
cap_per_group = 11000

#takes a category name like "cs.LG" or "hep-ph" and returns which
#of the 9 main groups it belongs to
#most groups are straightforward because their subcategories all share the same prefix
#e.g. everything starting with "cs." is Computer Science
#e.g. everything starting with "math." is Mathematics

#physics is the exception because its subcategories use multiple different prefixes
#high energy physics uses "hep-", astrophysics uses "astro-ph",
#condensed matter uses "cond-mat", nuclear physics uses "nucl-" etc
#quant-ph, gr-qc and math-ph are also physics but dont follow a prefix pattern
#so those are checked individually with ==

#if the category doesnt match any of the 9 groups it returns None
#which means its either a legacy category or something we dont recognise
#and we skip it later in the collection loop
def get_group(category):
    if category.startswith("cs."):
        return "Computer Science"
    elif category.startswith("math."):
        return "Mathematics"
    elif category.startswith("stat."):
        return "Statistics"
    elif category.startswith("eess."):
        return "Electrical Engineering"
    elif category.startswith("econ."):
        return "Economics"
    elif category.startswith("q-bio."):
        return "Quantitative Biology"
    elif category.startswith("q-fin."):
        return "Quantitative Finance"
    elif category.startswith("nlin."):
        return "Nonlinear Sciences"
    elif (category.startswith("hep-") or category.startswith("astro-ph") or
          category.startswith("cond-mat") or category.startswith("nucl-") or
          category.startswith("physics.") or category == "quant-ph" or
          category == "gr-qc" or category == "math-ph"):
        return "Physics"
    else:
        return None

# -> counting subcategories and their totals
#going through every paper in the json but not collecting anything yet
#just counting two things:
#1. which subcategories exist in each group
#2. how many papers each subcategory has in total

#this information is needed to calculate the equal share per subcategory
#e.g. if CS has 40 subcategories then each one should get 11000/40 = 275 papers
#but some subcategories might not have 275 papers available
#e. cs.GL only has 118 papers total on all of arxiv
#in that case we just take all 118 and accept that CS will be slightly under 11000
print("counting subcategories...")

#counter keeps track of how many papers each subcategory has across the whole json
subcat_totals = Counter()

with open(filepath, "r") as f:
    for line in f:
        paper = json.loads(line)
        #the categories field in the json looks like "cs.LG cs.AI stat.ML"
        #multiple categories separated by spaces
        #.split() breaks it into a list: ["cs.LG", "cs.AI", "stat.ML"]
        #[0] grabs the first one which is always the primary category
        #the primary category is the main one chosen by the author when submitting
        primary = paper["categories"].split()[0]
        group = get_group(primary)
        #if get_group returned something other then None
        #it means this paper belongs to one of our 9 groups
        if group is not None:
            subcat_totals[primary] += 1

# -> organizing the subcategories by their parent group
#so we end up with something like:
#{"Computer Science": ["cs.CV", "cs.LG", "cs.AI", ...],
# "Physics": ["hep-ph", "hep-th", "astro-ph", ...], etc}
group_subcats = {}
for subcat in subcat_totals:
    group = get_group(subcat)
    if group not in group_subcats:
        group_subcats[group] = []
    group_subcats[group].append(subcat)

#calculating how many papers to take from each subcategory
#divide 11000 by the number of subcategories in that group
#if a subcategory has fewer papers then the equal share we just take all of them
#e.g. CS has 40 subcategories -> equal share = 11000/40 = 275
#cs.CV has 145,000 papers so we take 275 (way more then enough)
#cs.GL has 118 papers so we take all 118 (not enough for the equal share)
#prints how many papers each subcategory will contribute
subcat_caps = {}
for group in group_subcats:
    num_subcats = len(group_subcats[group])
    equal_share = cap_per_group // num_subcats
    print(f"\n{group}: {num_subcats} subcategories, ~{equal_share} each")

    for subcat in group_subcats[group]:
        available = subcat_totals[subcat]
        if available < equal_share:
            subcat_caps[subcat] = available
            print(f"  {subcat}: {available} papers")
        else:
            subcat_caps[subcat] = equal_share
            print(f"  {subcat}: {equal_share} papers")

# ->collecting papers
#going through the json again, this time actually collecting papers
#for each paper we check two things:
#1. does it belong to one of our 9 groups (get_group returns something other then None)
#2. has that specific subcategory already hit its cap from pass 1
#if both checks pass we grab the group name, subcategory, title and abstract
print("collecting papers...")

collected = []
#this counter tracks how many papers weve collected per subcategory so far
#so we know when to stop collecting for each one
subcat_counts = Counter()

with open(filepath, "r") as f:
    for line in f:
        paper = json.loads(line)
        primary = paper["categories"].split()[0]
        group = get_group(primary)

        #None means its a legacy category or not in our 9 groups, skip it
        if group is None:
            continue

        #this subcategory already has enough papers collected, skip it
        if subcat_counts[primary] >= subcat_caps[primary]:
            continue

        #passed both checks, collect this paper
        #we store the group name (e.g. "Computer Science"),
        #the specific subcategory (e.g. "cs.LG"),
        #and the title and abstract which are what the model will use
        collected.append({
            "group": group,
            "primary_cat": primary,
            "title": paper["title"],
            "abstract": paper["abstract"]
        })

        subcat_counts[primary] += 1

# -> printing results to verify everything looks right
#we should see around 11,000 per group with some slightly under
#because of subcategories that didnt have enough papers
print(f"Total papers collected: {len(collected)}")

group_counts = Counter(p["group"] for p in collected)
print("Papers per group:")
for group, count in group_counts.most_common():
    print(f"  {group}: {count}")

# -> saving everything to a csv file with 4 columns:
#group - the main category like "Computer Science"
#primary_cat - the specific subcategory like "cs.LG"
#title - the paper title
#abstract - the paper abstract
#dataset_sampling.py draws the 10,000 paper sample from this csv
with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["group", "primary_cat", "title", "abstract"])
    writer.writeheader()
    for paper in collected:
        writer.writerow(paper)

print(f"\nSaved to {output_path}")
