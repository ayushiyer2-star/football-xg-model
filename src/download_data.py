"""Download FIFA World Cup 2022 event data from StatsBomb Open Data.

Data: https://github.com/statsbomb/open-data (free for non-commercial use, attribution required).
Files are saved to data/raw/ and are not committed to the repo.
"""
import json
import time
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID, SEASON_ID = 43, 106  # FIFA World Cup 2022
RAW = Path("data/raw")


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        dest.write_bytes(r.read())


def main() -> None:
    matches_path = RAW / "matches.json"
    fetch(f"{BASE}/matches/{COMPETITION_ID}/{SEASON_ID}.json", matches_path)
    matches = json.loads(matches_path.read_text(encoding="utf-8"))
    print(f"{len(matches)} matches")
    for i, m in enumerate(matches, 1):
        mid = m["match_id"]
        fetch(f"{BASE}/events/{mid}.json", RAW / "events" / f"{mid}.json")
        if i % 10 == 0:
            print(f"  downloaded {i}/{len(matches)}")
        time.sleep(0.1)
    print("done")


if __name__ == "__main__":
    main()
