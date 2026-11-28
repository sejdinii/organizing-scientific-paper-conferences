#layout_API.py - downloads WHERE every neurips 2025 poster stood, and matches it
#to the papers in neurips_accepted_submissions.csv

#dataset_API.py gets the papers themselves from openreview (title, abstract,
#primary area, keywords). openreview does not know where a poster stood. that
#information comes from the official conference website, which publishes the
#whole programme as one json file: every poster with its session, its hall
#and its board number

#a board number like #1205 means row 12, slot 5 (slots run 0 to 19, so the
#hundreds are the row). i keep both, plus the raw board text

#the 27 MB json is only read in memory and never saved, the output is one
#small csv with one line per matched paper:
#Number, venue, session, row, slot, board
#papers that were not shown as a poster with a board (or could not be
#matched) are simply not in the csv

#matching: the json has no openreview paper number, so i match on the title,
#and when the title changed slightly between openreview and the website, on
#the start of the abstract. both are compared lowercased with everything
#except letters and digits removed

#libraries used in this file and where each one comes from:
#re and pathlib are python standard library, docs.python.org
#requests downloads the json, github.com/psf/requests
#pandas reads and writes the csvs, mckinney 2010, github.com/pandas-dev/pandas

import re
from pathlib import Path

import pandas as pd
import requests

#CONFIG
BASE_DIR = Path(__file__).resolve().parent          #...\Neurips Dataset
CSV_DIR = BASE_DIR / "Dataset"
PAPERS_CSV = CSV_DIR / "neurips_accepted_submissions.csv"
OUT_CSV = CSV_DIR / "neurips_official_layout.csv"

#the official programme file of the conference website
LAYOUT_URL = "https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json"

#only the main track is in our papers csv. the same hall also held datasets &
#benchmarks, position and journal posters, those are left out on purpose
MAIN_TRACK = "NeurIPS.cc/2025/Conference"

#how many characters of the cleaned abstract the fallback match compares
ABSTRACT_PREFIX = 200


def clean(text):
    #lowercase and keep only letters and digits, so punctuation, spaces and
    #latex leftovers dont break a match
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def main():
    if not PAPERS_CSV.exists():
        print(f"could not find {PAPERS_CSV} - run dataset_API.py first")
        return 1
    papers = pd.read_csv(PAPERS_CSV)

    #DOWNLOAD
    #a browser-like user agent, some servers refuse the default python one
    print(f"downloading {LAYOUT_URL} ...")
    reply = requests.get(LAYOUT_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
    reply.raise_for_status()
    events = reply.json()["results"]

    #keep main track posters that have a session and a board number
    posters = [e for e in events
               if e.get("eventtype") == "Poster"
               and MAIN_TRACK in (e.get("sourceurl") or "")
               and (e.get("session") or "").strip()
               and (e.get("poster_position") or "").strip()]
    print(f"{len(events)} programme entries, {len(posters)} main track posters with a board")

    #MATCHING
    by_title = {clean(e["name"]): e for e in posters}
    by_abstract = {clean(e["abstract"])[:ABSTRACT_PREFIX]: e
                   for e in posters if (e.get("abstract") or "").strip()}

    rows = []
    for number, title, abstract in zip(papers["Number"], papers["Title"], papers["Abstract"]):
        e = by_title.get(clean(title)) or by_abstract.get(clean(abstract)[:ABSTRACT_PREFIX])
        if e is None:
            continue
        #"San Diego Poster Session 4" -> venue "San Diego", session 4
        venue, _, session = e["session"].partition(" Poster Session ")
        board = int(re.sub(r"\D", "", e["poster_position"]))
        rows.append({"Number": number, "venue": venue, "session": int(session),
                     "row": board // 100, "slot": board % 100,
                     "board": e["poster_position"]})

    layout = pd.DataFrame(rows)
    layout.to_csv(OUT_CSV, index=False)

    #a short overview so a strange download is noticed straight away
    print(f"matched {len(layout)} of {len(papers)} papers")
    overview = layout.groupby(["venue", "session"]).agg(
        papers=("Number", "size"), rows=("row", "nunique"))
    print(overview.to_string())
    print(f"saved to {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
