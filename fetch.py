"""
Fetch the Avsnitt index from wpu.nu via the MediaWiki API and parse it
into a structured CSV with columns: code, title, description.
"""

import csv
import re
import sys

import mwparserfromhell
import requests

API_URL = "https://wpu.nu/api.php"
PAGE_TITLE = "Avsnitt"
OUTPUT_FILE = "avsnitt.csv"


def fetch_wikitext(title: str) -> str:
    resp = requests.get(
        API_URL,
        params={
            "action": "query",
            "titles": title,
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "format": "json",
            "formatversion": "2",
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    pages = data["query"]["pages"]
    if not pages or "missing" in pages[0]:
        sys.exit(f"Page '{title}' not found.")
    return pages[0]["revisions"][0]["slots"]["main"]["content"]


def parse_entries(wikitext: str) -> list[dict]:
    wikicode = mwparserfromhell.parse(wikitext)
    entries = []

    for section in wikicode.get_sections(levels=[2, 3, 4], include_headings=True):
        heading = section.filter_headings()
        if not heading:
            continue

        raw_heading = heading[0].title.strip_code().strip()

        # Expect format "CODE - Title" or just a heading
        match = re.match(r"^([A-ZÅÄÖ]{1,4})\s*[-–]\s*(.+)$", raw_heading)
        if match:
            code = match.group(1).strip()
            title = match.group(2).strip()
        else:
            code = ""
            title = raw_heading

        # Everything after the heading, stripped of markup
        body = section.strip_code().strip()
        # Remove the heading text itself from the body
        description = body.replace(raw_heading, "").strip()

        entries.append({"code": code, "title": title, "description": description})

    return entries


def save_csv(entries: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["code", "title", "description"])
        writer.writeheader()
        writer.writerows(entries)


if __name__ == "__main__":
    print(f"Fetching '{PAGE_TITLE}' from {API_URL} ...")
    wikitext = fetch_wikitext(PAGE_TITLE)

    print("Parsing entries ...")
    entries = parse_entries(wikitext)
    print(f"  Found {len(entries)} entries.")

    save_csv(entries, OUTPUT_FILE)
    print(f"Saved to {OUTPUT_FILE}")
