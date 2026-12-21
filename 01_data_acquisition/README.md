# Stage 1: Data acquisition

Downloads public trip data for four bikeshare systems, standardises it to one schema, builds station tables, and fetches weather and a holiday calendar. Geographic covariates (OSM, elevation, population) are added in Stage 1b after the trip data is verified.

## Run order

Probe one month first. This confirms the bucket listing, file names and column schema for every city before the full download.

```
pip install -r requirements.txt
python 01_data_acquisition/download_trips.py --months 202401
python 01_data_acquisition/build_trips_parquet.py --months 202401
```

Read the printed "raw columns" line for each city. If a schema error is raised, the message lists the columns found; send it and the alias map in `common/trips.py` is extended.

Then the full run:

```
python3 01_data_acquisition/download_trips.py
python3 01_data_acquisition/build_trips_parquet.py
python3 01_data_acquisition/build_stations.py
python3 01_data_acquisition/download_weather.py
python3 01_data_acquisition/build_calendar.py
python3 01_data_acquisition/inventory.py
python3 -m pytest tests -q
```

Downloads are resumable (finished, intact files are skipped). Expect several GB of zips for NYC.

## Outputs (all under data/, git-ignored)

- data/raw/trips/<city>/*.zip: untouched downloads.
- data/interim/trips/<city>/<YYYYMM>.parquet: standard schema, rows with start time inside the study window.
- data/interim/qc_trips.csv: per city-month row counts, null counts, parse failures.
- data/interim/stations/<city>.parquet and stations_summary.csv.
- data/external/weather/<city>.parquet, data/external/calendar.parquet.
- docs/DATA_INVENTORY.md: generated summary (tracked in git).

## Notes

- Timestamps are local wall-clock time. Weather is fetched in UTC and converted to local time so both join directly.
- Station IDs are kept as strings. A trailing ".0" (spreadsheet artefact) is stripped and counted in the QC table.
- Station coordinates are means over observations inside a generous city bounding box; flagged stations (test-like names, spread over 100 m) are reviewed in Stage 2, not silently dropped here.
