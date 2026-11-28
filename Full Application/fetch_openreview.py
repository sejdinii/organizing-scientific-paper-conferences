# fetch_openreview.py - step 0, optional: download the accepted papers of a
# conference from openreview into a csv that main.py reads as it is.
#
# how to run it:
#   python fetch_openreview.py --venue NeurIPS.cc/2025/Conference
#
# the login comes from, in this order:
#   1. --username / --password on the command line
#   2. a .env file (here, in the folder you run from, or any folder above) with
#        OPENREVIEW_USERNAME=you@example.org
#        OPENREVIEW_PASSWORD=your-password
#      (OPENREVIEW_KEY is accepted instead of OPENREVIEW_PASSWORD)
#   3. a question in the terminal, the password is not shown while typing
# a password given with --password ends up in the shell history, so the .env
# file or the question is the safer choice. never commit the .env file
#
# optional flags:
#   --out           csv to write (default: <venue>.csv in the current folder)
#   --limit N       only the first N papers, to check the login and venue id
#
# the venue id is the one in the address bar of the conference page on
# openreview.net, e.g. ICLR.cc/2025/Conference. a paper counts as accepted
# when its venueid equals it. only venues on openreview api 2 work (roughly
# 2023 onwards); for older venues the download comes back empty
#
# the columns are Number, Title, Abstract, Authors, Primary Area, Keywords.
# authors are in byline order, and empty for venues that keep them anonymous.
# main.py uses Abstract, labels the papers with Title and the rooms with
# Primary Area, all found without any flag
#
# this is the easy-to-run version of
# Experimentation & Model Choice/Neurips Dataset/dataset_API.py, which wrote the
# neurips 2025 file used in the paper. one difference: that script looked up
# every author profile (one request per paper, authors in alphabetical order),
# this one reads the names stored with the paper (byline order, no extra requests)
#
# libraries used in this file and where each one comes from:
# argparse, csv, getpass, os and pathlib are python standard library, docs.python.org
# openreview-py is the official openreview client, github.com/openreview/openreview-py,
# docs at docs.openreview.net
# python-dotenv reads the .env file, github.com/theskumar/python-dotenv

import argparse
import csv
import getpass
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(
        description="download the accepted papers of an openreview venue into a csv for main.py")
    ap.add_argument("--venue", required=True,
                    help="openreview venue id, e.g. NeurIPS.cc/2025/Conference")
    ap.add_argument("--username", default=None, help="openreview login (default: from .env)")
    ap.add_argument("--password", default=None,
                    help="openreview password (default: from .env, else asked for)")
    ap.add_argument("--out", default=None,
                    help="csv to write (default: <venue>.csv in the current folder)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only fetch the first N papers, for a quick check")
    args = ap.parse_args()

    # imported here so --help works even before the packages are installed
    try:
        import openreview
        from dotenv import load_dotenv, find_dotenv
    except ImportError:
        raise SystemExit("this script needs:  pip install openreview-py python-dotenv")

    # .env next to this script (or above it), then in the current folder
    # (or above it). values already set in the environment are kept
    load_dotenv(find_dotenv())
    load_dotenv(find_dotenv(usecwd=True))

    username = args.username or os.getenv("OPENREVIEW_USERNAME")
    password = args.password or os.getenv("OPENREVIEW_PASSWORD") or os.getenv("OPENREVIEW_KEY")
    if not username:
        username = input("openreview username (email): ").strip()
    if not password:
        password = getpass.getpass("openreview password: ")

    try:
        client = openreview.api.OpenReviewClient(
            baseurl="https://api2.openreview.net", username=username, password=password)
    except openreview.OpenReviewException as e:
        raise SystemExit(f"openreview login failed: {e}")

    # accepted papers are the notes whose venueid is the venue itself
    print(f"fetching the accepted papers of {args.venue} ...")
    if args.limit:
        notes = client.get_notes(content={"venueid": args.venue}, limit=args.limit)
    else:
        notes = client.get_all_notes(content={"venueid": args.venue})
    if not notes:
        raise SystemExit(f"no accepted papers found for '{args.venue}'. check the venue id "
                         "(copy it from the conference page on openreview.net); venues "
                         "before 2023 often use openreview api 1, which this script does not read")

    out = Path(args.out) if args.out else Path(args.venue.replace("/", "_") + ".csv")
    print(f"{len(notes)} papers, writing {out} ...")

    def field(note, name, default=None):
        return note.content.get(name, {}).get("value", default)

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Number", "Title", "Abstract", "Authors", "Primary Area", "Keywords"])
        for note in notes:
            authors = field(note, "authors", [])
            keywords = [k.strip() for k in field(note, "keywords", []) if k and k.strip()]
            writer.writerow([note.number, field(note, "title"), field(note, "abstract"),
                             "; ".join(authors), field(note, "primary_area"),
                             "; ".join(keywords)])

    print(f"done. next step:  python main.py --papers \"{out}\" --rooms 700,600,550")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
