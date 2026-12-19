"""Download monthly trip zips for each city from the operators' public S3 buckets.

Usage:
  python 01_data_acquisition/download_trips.py --months 202401            # probe: one month, all cities
  python 01_data_acquisition/download_trips.py                            # everything in the window
  python 01_data_acquisition/download_trips.py --cities nyc,chicago --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import s3  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    ap.add_argument("--months")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cities, months = cfg.select_cities(args.cities), cfg.select_months(args.months)
    failures = 0
    summary = []
    for city in cities:
        c = cfg.CITIES[city]
        listing: list[tuple[str, int]] = []
        for year in sorted({m[:4] for m in months}):
            listing += s3.list_keys(c["base_url"], prefix=year)
        if not listing:  # fall back to an unprefixed listing once
            listing = s3.list_keys(c["base_url"])
        found = s3.select_month_keys(listing, c["key_regex"], months)
        missing = [m for m in months if m not in found]
        print(f"[{city}] listed {len(listing)} keys; matched {len(found)}/{len(months)} months; missing: {missing or 'none'}")
        done = 0
        for ym, (key, size) in sorted(found.items()):
            dest = cfg.RAW_TRIPS / city / Path(key).name
            if args.dry_run:
                print(f"  would fetch {key} ({size / 1e6:.1f} MB)")
                continue
            try:
                status = s3.download_file(f"{c['base_url']}/{key}", dest, expected_size=size)
                done += 1
                print(f"  {ym}: {status} {dest.name} ({size / 1e6:.1f} MB)")
            except Exception as e:  # keep going; report at the end
                failures += 1
                print(f"  {ym}: FAILED {e}")
        summary.append((city, len(found), done, len(missing)))
    print("\ncity, matched, ok, missing_in_bucket")
    for row in summary:
        print(*row, sep=", ")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
