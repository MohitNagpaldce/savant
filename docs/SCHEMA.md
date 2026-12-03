# External aggregate schema

No populated files are supplied. The directory passed to the loader must contain `corpus/` with the following UTF-8, comma-delimited, single-header CSVs. Header order is checked. Values must be finite; times, sizes and throughputs are positive; recall is in [0,1]. Missing metric cells are omitted, never filled with zero or invented results.

| File | Exact columns |
|---|---|
| datasets.csv | dataset,vectors,dim,metric,machine,vcpus,usd_per_hour |
| ef_sweep.csv | dataset,engine,ef_search,recall_at_10,p50_ms,p99_ms,qps |
| build_times.csv | dataset,engine,build_seconds |
| peak_memory.csv | dataset,engine,peak_rss_mb |
| concurrency.csv | dataset,engine,qps_1_client,qps_10_clients,qps_50_clients |
| qps_at_recall.csv | dataset,engine,recall_floor,best_qps |
| filtered_search.csv | dataset,engine,recall_at_10,p50_ms |
| disk_size.csv | engine,dataset,size_mb |

The study-specific dataset identifiers are `sift1m`, `glove`, `bigann10m`, and `deep10m`; engine identifiers are `qdrant`, `weaviate`, `milvus`, `pgvector`, `chroma`, `lancedb`, and `faiss`. These are configuration keys, not bundled observations. Search-effort settings are 16, 32, 64, 128, and 256. Full study sweep/build coverage is required. Sparse memory, concurrency, filtering and disk cells are retained as missing. Optional metric files must still exist with a header even if empty; plotting requires the relevant cells.

`datasets.csv`: vectors/dim/vcpus are positive integers; metric is `L2` or `cosine`; machine is a label; `usd_per_hour` is the campaign assumption, not current pricing.

`qps_at_recall.csv`: `recall_floor` must be the string `0.90` or `0.95`; `best_qps` is positive or the literal `never_reached`. No inference is made for a missing operating point.

An optional `corpus/failure_modes.json` contains externally supplied failure descriptions; it is loaded as a JSON object and is not needed by the predictor.

An optional `predictions/prediction_cells.csv` contains:
`method,metric,pair,engine,predicted,observed,abs_log_error`.
It is used only to check an independently supplied original export. Reference keys must match recomputed original-method coverage one-to-one. Export rounding is tolerated; coverage or value disagreement raises an error. Absence is recorded as unverified/null, not as a successful replication.

Dataset-level geometry and hardware belong in externally supplied metadata; actual corpus sizes, prices, latencies and measurements are intentionally absent from this repository.
