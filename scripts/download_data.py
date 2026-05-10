"""
Download Inside Airbnb NYC quarterly snapshot.

Targets 2023 archive snapshots — recent (2024-2026) snapshots have the price
column blanked out, but 2023 archive snapshots still contain full price data.

If a date 404s, falls through to the next candidate.
"""
import sys
from pathlib import Path
import requests
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

CITY_PATH = "united-states/ny/new-york-city"

# 2023 NYC archive snapshots — confirmed by academic references to contain prices.
# Listed newest first; falls through if any 404s.
CANDIDATE_DATES = [
    "2023-12-04",
    "2023-12-05",
    "2023-09-05",
    "2023-09-06",
    "2023-09-04",
    "2023-06-05",
    "2023-06-06",
    "2023-06-04",
    "2023-03-06",
    "2023-03-05",
    "2022-12-04",
    "2022-12-03",
]

FILES = ["listings.csv.gz", "calendar.csv.gz", "reviews.csv.gz"]
URL_TEMPLATE = "https://data.insideairbnb.com/" + CITY_PATH + "/{date}/data/{file}"


def url_exists(url: str) -> bool:
    try:
        r = requests.head(url, timeout=15, allow_redirects=True)
        return r.status_code == 200
    except requests.RequestException:
        return False


def download(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def find_working_date() -> str:
    print("Probing Inside Airbnb (NYC, 2023 archive) for available snapshot...")
    for date in CANDIDATE_DATES:
        test_url = URL_TEMPLATE.format(date=date, file="listings.csv.gz")
        if url_exists(test_url):
            print(f"  ✓ Using snapshot {date}")
            return date
        print(f"  ✗ {date} — file not found")
    print("\nERROR: None of the 2023 candidate dates were found.")
    print("Visit https://insideairbnb.com/get-the-data/ → click 'show archived data' under NYC")
    print("to see what dates are available, then update CANDIDATE_DATES.")
    sys.exit(1)


def main() -> None:
    # Wipe stale data first (we previously downloaded the price-blank 2026 snapshot)
    for f in FILES:
        p = DATA_DIR / f
        if p.exists():
            print(f"Removing stale {p.name}")
            p.unlink()
    snap_file = DATA_DIR / "snapshot_date.txt"
    if snap_file.exists():
        snap_file.unlink()
    city_file = DATA_DIR / "city.txt"
    city_file.write_text("New York City")

    snapshot_date = find_working_date()
    snap_file.write_text(snapshot_date)

    for file in FILES:
        dest = DATA_DIR / file
        url = URL_TEMPLATE.format(date=snapshot_date, file=file)
        print(f"Downloading {url}")
        download(url, dest)

    print(f"\nDone. City: New York City. Snapshot: {snapshot_date}")


if __name__ == "__main__":
    main()
