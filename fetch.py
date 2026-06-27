"""
Fetch all Avsnitt entries from wpu.nu via the Semantic MediaWiki API
and save them as a CSV with columns: code, title.
"""

import csv
import sys

import requests

API_URL = "https://wpu.nu/api.php"
OUTPUT_FILE = "avsnitt.csv"
PAGE_SIZE = 500


def fetch_all() -> list[dict]:
    entries = []
    offset = 0

    while True:
        resp = requests.get(
            API_URL,
            params={
                "action": "ask",
                "query": (
                    "[[Kategori:Avsnitt_utan_nummer]]"
                    "|?Har Rubrik"
                    "|?Har Avsnittsbokstav"
                    f"|limit={PAGE_SIZE}"
                    f"|offset={offset}"
                    "|sort=Har Avsnittsbokstav"
                    "|order=asc"
                ),
                "format": "json",
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        results = data.get("query", {}).get("results", {})
        if not results:
            break

        for _key, page in results.items():
            printouts = page.get("printouts", {})
            rubrik_list = printouts.get("Har Rubrik", [])
            bokstav_list = printouts.get("Har Avsnittsbokstav", [])

            code = bokstav_list[0] if bokstav_list else ""
            title = rubrik_list[0] if rubrik_list else ""

            # Strip HTML line breaks that SMW returns
            if isinstance(title, str):
                title = title.replace("<br>", " ").replace("<br />", " ").strip()

            entries.append({"code": code, "title": title, "url": page.get("fullurl", "")})

        next_offset = data.get("query-continue-offset")
        if next_offset is None or len(results) < PAGE_SIZE:
            break
        offset = next_offset

    return entries


def save_csv(entries: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["code", "title", "url"])
        writer.writeheader()
        writer.writerows(entries)


if __name__ == "__main__":
    print(f"Fetching entries from {API_URL} ...")
    entries = fetch_all()

    if not entries:
        sys.exit("No entries found.")

    print(f"Found {len(entries)} entries.")
    save_csv(entries, OUTPUT_FILE)
    print(f"Saved to {OUTPUT_FILE}")
