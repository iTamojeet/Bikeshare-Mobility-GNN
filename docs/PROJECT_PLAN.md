# Project plan: Bikeshare-Mobility-GNN

## Question

Does a graph help forecast station-level bikeshare demand, which geography-derived graph works best, and does the model transfer zero-shot to unseen cities?

## Hypotheses (fixed before any model is trained)

- H1. A spatiotemporal GNN beats strong non-graph baselines (LightGBM with lags and weather; a shared GRU without a graph). A null or small gain is reported as such.
- H2. The graph definition matters: distance, kNN, empirical flow (training-period OD only), POI/land-use similarity, learned adaptive, composite.
- H3. Static geographic features (OSM, elevation, population) help unseen stations and unseen cities more than seen stations in the same city.
- H4. The zero-shot gap NYC to another city decomposes into demand-scale shift, temporal-profile shift and spatial-structure shift. Per-city normalization and few-shot fine-tuning recover part of it.

## Data

- Source city: New York City (Citi Bike). Target cities: Chicago (Divvy), Washington DC region (Capital Bikeshare), Boston region (Blue Bikes). Stretch: San Francisco Bay Area.
- Window: 2024-01-01 to 2025-12-31. Hourly station inflow and outflow.
- Weather: Open-Meteo archive (same source for all cities). Calendar: US federal holidays.
- Geographic covariates (Stage 1b): OpenStreetMap (POIs, road and bike-lane length, distance to rail), elevation, WorldPop population.

## Splits

- Temporal: train 2024-01 to 2025-06, validation 2025-07 to 2025-08, test 2025-09 to 2025-12.
- Spatial: geographic blocks of stations held out (enumerated and shuffled deterministically) to test cold-start stations.
- Normalization statistics and the empirical flow graph use the training period only.

## Design rules

- Inductive models: no per-station ID embeddings. Node identity comes from geographic features only, so one set of weights runs on any city.
- Metrics: MAE, WAPE and MASE against seasonal-naive (counts are sparse; RMSE alone hides this). Slices: peak/off-peak, weekday/weekend, rain/dry, demand tercile. Three seeds per configuration.
- Hours that are ambiguous because of daylight saving time are masked in evaluation.

## Stages

1. 01_data_acquisition: trips, station tables, weather, calendar, then geographic covariates (1b). Output: data inventory.
2. 02_preprocessing_and_graphs: hourly tensors, active-station masks, features, six graphs, splits, leakage tests.
3. 03_baselines: historical average, seasonal naive, LightGBM, shared GRU.
4. 04_training: GCN-GRU, Graph WaveNet-style adaptive graph, geo-aware model. Graph x feature ablation, horizons 1, 3, 6, 24 h.
5. 05_evaluation: in-city results, slices, spatial holdout, learned adjacency versus geography, maps.
6. 06_domain_gap_transfer: zero-shot NYC to targets, gap decomposition, few-shot curve, leave-one-city-out multi-source training.

## Deliverables

Public repo with stage READMEs and glossary, results figures with captions, an interactive map in docs/map, and a short write-up of the transfer findings. Raw trip data is not committed; operator data licences are checked before releasing any aggregates.
