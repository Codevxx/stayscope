"""
Load the Kaggle NYC Airbnb 2023 dataset into DuckDB.

Single CSV in data/NYC-Airbnb-2023.csv with columns:
  id, name, host_id, host_name, neighbourhood_group, neighbourhood,
  latitude, longitude, room_type, price, minimum_nights,
  number_of_reviews, last_review, reviews_per_month,
  calculated_host_listings_count, availability_365,
  number_of_reviews_ltm, license

Creates one DuckDB file (stayscope.duckdb) with one table (listings).
Computes a derived occupancy_365 = (365 - availability_365) / 365 for use
in elasticity tools.
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CSV_PATH = DATA / "NYC-Airbnb-2023.csv"
DB_PATH = ROOT / "stayscope.duckdb"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Expected CSV at {CSV_PATH}. Did you run download_data.py "
            f"or move the Kaggle file into data/?"
        )

    if DB_PATH.exists():
        print(f"Removing existing {DB_PATH}")
        DB_PATH.unlink()

    con = duckdb.connect(str(DB_PATH))

    print("Loading listings from Kaggle CSV...")
    con.execute(f"""
        CREATE TABLE listings AS
        SELECT * FROM read_csv_auto('{CSV_PATH}', sample_size=-1, header=True);
    """)

    # Coerce price to numeric (in this dataset it's already numeric, but be safe)
    print("Normalizing types...")
    con.execute("""
        ALTER TABLE listings ADD COLUMN price_numeric DOUBLE;
        UPDATE listings
           SET price_numeric = TRY_CAST(price AS DOUBLE);
    """)

    # Derived occupancy proxy: 1 - (availability_365 / 365)
    # availability_365 is the number of days the listing is available in the
    # next 365, so a low number means it's heavily booked OR blocked. We use
    # this as the dependent variable in the price-elasticity regression.
    con.execute("""
        ALTER TABLE listings ADD COLUMN occupancy_365 DOUBLE;
        UPDATE listings
           SET occupancy_365 = (365.0 - availability_365) / 365.0
         WHERE availability_365 IS NOT NULL;
    """)

    # Indexes for common queries
    print("Creating indexes...")
    con.execute("CREATE INDEX idx_listings_id ON listings(id);")
    con.execute("CREATE INDEX idx_listings_nbhd ON listings(neighbourhood);")

    n = con.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
    n_with_price = con.execute(
        "SELECT COUNT(*) FROM listings WHERE price_numeric IS NOT NULL"
    ).fetchone()[0]
    print(f"  listings: {n:,} rows")
    print(f"  listings with parsed price: {n_with_price:,}")

    con.close()
    print(f"\nDone. DuckDB at {DB_PATH}")


if __name__ == "__main__":
    main()
