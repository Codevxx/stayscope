"""
Sanity checks on the loaded Kaggle NYC Airbnb 2023 dataset.
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "stayscope.duckdb"


def fmt_money(x):
    return f"${x:.0f}" if x is not None else "N/A"


def main() -> None:
    con = duckdb.connect(str(DB), read_only=True)

    print("=== Row count ===")
    n = con.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
    print(f"  listings: {n:,}")

    print("\n=== Price health ===")
    row = con.execute("""
        SELECT 
            COUNT(*) AS n_total,
            SUM(CASE WHEN price_numeric IS NOT NULL AND price_numeric > 0 THEN 1 ELSE 0 END) AS n_real,
            MIN(NULLIF(price_numeric, 0)),
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0),
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0),
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0),
            MAX(price_numeric)
          FROM listings
    """).fetchone()
    n_total, n_real, p_min, p25, p50, p75, p_max = row
    print(f"  rows: {n_total:,}, with positive price: {n_real:,} ({100*n_real/n_total:.1f}%)")
    print(f"  min: {fmt_money(p_min)}  p25: {fmt_money(p25)}  median: {fmt_money(p50)}  p75: {fmt_money(p75)}  max: {fmt_money(p_max)}")

    print("\n=== Occupancy health ===")
    row = con.execute("""
        SELECT 
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY occupancy_365),
            AVG(occupancy_365)
          FROM listings WHERE occupancy_365 IS NOT NULL
    """).fetchone()
    print(f"  median occupancy_365: {row[0]:.2f}, mean: {row[1]:.2f}")

    print("\n=== Borough breakdown ===")
    rows = con.execute("""
        SELECT neighbourhood_group, COUNT(*) AS n, 
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0) AS median_price
          FROM listings GROUP BY 1 ORDER BY n DESC
    """).fetchall()
    for borough, count, med in rows:
        print(f"  {borough or 'NULL':18s} {count:>6}  median ${med:.0f}" if med else f"  {borough or 'NULL':18s} {count:>6}")

    print("\n=== Room types ===")
    rows = con.execute("""
        SELECT room_type, COUNT(*) AS n
          FROM listings GROUP BY 1 ORDER BY n DESC
    """).fetchall()
    for rt, count in rows:
        print(f"  {rt:25s} {count:>6}")

    print("\n=== Bed-Stuy listings (for seed #1) ===")
    bedstuy = con.execute("""
        SELECT COUNT(*), 
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0)
          FROM listings 
         WHERE neighbourhood ILIKE '%bedford%stuyvesant%'
    """).fetchone()
    print(f"  Count: {bedstuy[0]}, median price: {fmt_money(bedstuy[1])}")

    print("\n=== Top 10 neighborhoods by listing count ===")
    top = con.execute("""
        SELECT neighbourhood, COUNT(*) AS n
          FROM listings GROUP BY 1 ORDER BY n DESC LIMIT 10
    """).fetchall()
    for nbhd, count in top:
        print(f"  {nbhd:30s} {count:>6}")

    con.close()
    print("\n✓ Sanity checks complete.")


if __name__ == "__main__":
    main()
