"""
Simple scraper for downloading historical Premier League data CSVs
from football-data.co.uk into the local `data/` directory.

This is optional because the repository already contains CSVs, but
can be used to refresh or extend the dataset.
"""

from pathlib import Path
from typing import List

import requests

BASE_URL = "https://www.football-data.co.uk/mmz4281"


def _season_codes() -> List[str]:
    """
    Return season codes used by football-data.co.uk for Premier League (E0).

    Example: '2324' -> 2023-2024 season.
    """
    # From 2000-01 (0001) up to 2024-25 (2425)
    codes = []
    for start in range(0, 25):
        codes.append(f"{start:02d}{(start + 1) % 100:02d}")
    return codes


def download_seasons(data_dir: str = "data", only_missing: bool = True) -> None:
    """
    Download Premier League CSVs for multiple seasons.

    Files will be saved as `E0_<code>.csv` to avoid clashing with
    manually curated naming already present in the repo.
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for code in _season_codes():
        filename = f"E0_{code}.csv"
        dest = out_dir / filename

        if only_missing and dest.exists():
            continue

        url = f"{BASE_URL}/{code}/E0.csv"
        print(f"Downloading {url} -> {dest}")
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        except Exception as exc:
            print(f"Failed to download {url}: {exc}")


if __name__ == "__main__":
    download_seasons()


