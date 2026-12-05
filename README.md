# CausalTwin: AI That Discovers Why a System Is Failing

## Project overview and problem statement

Cloud reliability incidents can be difficult to localize because telemetry spans infrastructure, services, and distributed requests. CausalTwin is a college-project MVP for exploring that problem: it compares a controlled cloud-failure simulation with an exploratory analysis of the AIOps Challenge 2020 dataset. The simulator has an explicitly assumed causal graph; the real-data workflow reports anomaly rankings and trace correlations from observations. **Observational correlations do not prove causation**, and neither workflow demonstrates production effects.

## Features

- Four reproducible synthetic scenarios, infrastructure interventions, telemetry charts, and baseline comparisons.
- A simulator-defined ground-truth causal graph with heuristic root-cause explanations.
- NumPy logistic-regression failure prediction evaluated on held-out simulation seeds.
- A separate, date-selectable real AIOps mode with chunked ZIP ingestion, five-minute telemetry windows, trace features/dependencies, annotation alignment, anomaly ranking, and candidate lag correlations.
- Interactive Streamlit and Plotly dashboard. The sidebar switches between **Synthetic Simulation** and **Real AIOps Challenge 2020**.

## Technologies

Python 3.10+, NumPy, Pandas, NetworkX, Plotly, and Streamlit. Pytest is used for the automated test suite. The application has no Scikit-learn dependency.

## Architecture

- `simulator.py` defines the telemetry generator, scenario dynamics, and infrastructure structural equations.
- `causal_analysis.py` defines the NetworkX assumed ground-truth graph, evidence-based root-cause ranking, and a separate NumPy logistic regression prediction baseline.
- `app.py` is a Streamlit dashboard with Plotly telemetry and graph views, intervention comparison, and prediction metrics.
- `aiops_data.py` streams selected daily ZIP archives, aggregates telemetry, extracts trace features/dependencies, and aligns annotation-supported labels.
- `aiops_analysis.py` calculates prior-only temporal anomaly scores, fault-location hit rates, candidate lagged relationships, and evidence-backed rankings.
- `real_dashboard.py` renders the real-data workflow; it never invokes synthetic interventions.
- `tests/` checks the synthetic simulator and predictor plus real-data ZIP ingestion, time alignment, labels, anomaly scoring, and leakage-safe processing.

## Real AIOps 2020 dataset status

The local dataset is available under `data/aiops2020/`; it is intentionally excluded from Git by `.gitignore`. The real-data loader is implemented and has been verified on the selected 2020-04-11 archive day. A real-data supervised classifier is intentionally not trained because the annotations do not provide confirmed healthy examples.

The official [AIOps Challenge 2020 dataset repository](https://github.com/NetManAIOps/AIOps-Challenge-2020-Data) describes these required inputs:

- `data/aiops2020/故障整理（预赛）.csv` — failure time, type, and location records.
- Corresponding daily archives such as `2020_04_11.zip` under `data/aiops2020/AIOps挑战赛数据/`, containing business metrics (`业务指标`), infrastructure/platform metrics (`平台指标`), and distributed traces (`调用链指标`). Trace records include span `id` and parent span `pid`.

To use another copy, obtain the dataset from the official source and follow its terms. Place the fault CSV and daily ZIPs in the structure above; keep all archives and documentation under `data/aiops2020/`. The dashboard discovers available dates and streams selected CSV members directly from ZIPs without extracting every archive. The dataset repository states that use is limited to non-commercial scientific research or classroom teaching unless otherwise agreed with the organizers. Check the source terms before any redistribution or other use; do not commit the dataset, archives, or restricted files.

## Installation

Use Python 3.10 or newer. In Windows PowerShell, from this directory create and activate a virtual environment, then install:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks local script activation under your machine's policy, skip activation and use `.venv\Scripts\python.exe -m pip install -r requirements.txt`; launch and test with `.venv\Scripts\python.exe -m ...` as shown below. No security-policy change is needed.

## Run

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Choose a scenario and adjust CPU cores, database pool size, worker count, and traffic rate limit in the sidebar. The baseline comparison uses the default configuration and the same scenario and seed as the current configuration.

Choose **Real AIOps Challenge 2020** in the sidebar for observed data. Select one or more archive days, then click **Process selected real data**. The loader reads CSV members directly from ZIP files in chunks. Start with one day; a trace-inclusive day contains roughly 10 million rows and creates a temporary SQLite span index for cross-file caller/callee resolution. No archive is extracted. The cache is session-local and limited to two processed selections.

Run the validation suite with:

```bash
python -m pytest -q
```

## Real AIOps Challenge 2020 data

The dataset is published by [NetManAIOps](https://github.com/NetManAIOps/AIOps-Challenge-2020-Data). Its repository terms restrict use to non-commercial scientific research or classroom teaching unless otherwise agreed with the organizers; users are responsible for complying with the source terms. Do not redistribute without checking those terms.

The local `data/aiops2020/` tree contains 15 day archives, `故障整理（预赛）.csv` (81 records), and recursively stored Excel field, architecture, and metric documentation. The archives were inspected directly. Their platform CSVs use `itemid,name,bomc_id,timestamp,value,cmdb_id`; `esb.csv` uses `serviceName,startTime,avg_time,num,succee_num,succee_rate`; trace files use `callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id` plus service or data-source columns. The JDBC trace schema uses `dsName` in place of `serviceName`; the loader falls back from service name to data source name to `cmdb_id`. Daily archive headers are checked as read rather than assumed from a single day. Original CSV headers, metric names, source filename, domain, entity/resource identifiers, and call type are retained in the processed data.

Platform and business metric timestamps are epoch milliseconds. Trace `startTime` is also epoch milliseconds. They are converted to the archive's China-local wall clock to align with the fault CSV. Values aggregate into five-minute windows; business counts sum while rates/timings use weighted means where call counts are available. Missing values, invalid timestamps/numbers, missing entities, and schema-skipped rows are counted by file. Trace processing emits per-service call counts, errors, error rates, mean/maximum latency, and cross-file caller→callee edges resolved from `traceId/id/pid` using a temporary disk-backed SQLite index.

The annotation CSV has `object`, `fault_desrcibtion`, `kpi`, `name`, `container`, `log_time`, `start_time`, and `duration`. A non-empty `start_time` is used as the archive-aligned incident time; otherwise the loader uses `log_time`. The observed file has 70 non-empty `start_time` values and 11 fallback rows. Only entity/time windows matching an annotation receive failure label `1`. Other windows remain unlabeled; this dataset slice supplies no confirmed healthy labels, so the supervised failure classifier is withheld rather than treating unlabeled observations as negatives.

### Measured real-data subset

The real pipeline was run on **2020-04-11 only**, including all 12 CSV members, without extracting the archive:

| Source file | Rows read |
|---|---:|
| `os_linux.csv` | 302,464 |
| `db_oracle_11g.csv` | 172,246 |
| `mw_redis.csv` | 95,036 |
| `dcos_container.csv` | 712 |
| `dcos_docker.csv` | 25,587 |
| `esb.csv` | 381 |
| `trace_csf.csv` | 864,923 |
| `trace_osb.csv` | 174,923 |
| `trace_remote_process.csv` | 864,917 |
| `trace_fly_remote.csv` | 174,844 |
| `trace_jdbc.csv` | 4,462,258 |
| `trace_local.csv` | 3,437,422 |
| **Total** | **10,575,713** |

The audited 2020-04-11 run streamed 10,575,713 source rows and produced 205,701 provenance-preserving five-minute metric records, 25 trace service/resource identities, and 36 caller→callee edges. All 11 annotations for that selected day matched telemetry; they supported 161 labelled entity-windows. The slice also contained 5,528 unlabelled entity-windows and zero confirmed healthy windows. Across the full annotation CSV, all 81 rows have valid timestamps, positive durations, and target entities. A bounded all-date platform/business-only alignment matched 80 of 81; the remaining incident, ID 102 on 2020-05-22, matched when its trace sources were included because `docker_005` appears as a trace `related_entity_id` in both overlapping five-minute windows. Thus all 81 have a telemetry match when the trace evidence for that date is included. This does not classify any unlabelled period as healthy. No supervised accuracy, precision, recall, F1, ROC-AUC, or confusion matrix is therefore reported.

The unsupervised comparison used a univariate prior-only EWMA z-score baseline (12-window span, flag at `|z| ≥ 3`) and a multivariate root-sum-square of the same per-metric scores (flag at score `≥ 4`). Before scoring, provenance-distinct rows for the same entity/source/metric/call type and five-minute window are averaged to one service-level observation, preventing same-window records from entering one another's past or overweighting repeated metrics. The 2020-04-11 run yielded 151,955 unique scoring observations and 5,452 rankable entity-windows. Each incident is evaluated once using unique entities and their maximum score over the complete annotated interval; incidents without a rankable target remain misses in the shared denominator. Against the 11 matched recorded fault locations, baseline hit@1/hit@3 was **9.1% / 9.1%**; multivariate hit@1/hit@3 was **18.2% / 18.2%**. These are single-day fault-localization hit rates, not classification metrics or evidence of causal effects. They are exploratory and should not be generalized to other days.

Temporal metric scores compare each aggregated observation with prior windows from the same day/entity/source/metric/call type. The 11 matched incidents on 2020-04-11 were each present once in both baseline and multivariate evaluation (11 unique IDs per method); the target was not rankable for one incident because no prior-window anomaly score was available. Root-cause tables show the recorded fault location, candidate metric/entity, source, observed value, prior baseline, and anomaly score. Trace-edge lag correlations compare caller values at time *t* with callee values at *t + lag* (0–10 minutes); positive lags therefore mean caller-leading descriptive correlations, not forecasts. The correlations use the full selected day and are retrospective; they are not used as past-time predictions. All rankings and lag relationships are observational, not causal discovery or proof.

## Synthetic simulation methodology

Four deterministic-seed scenarios are provided: normal operation, sudden traffic spike, database bottleneck, and cascading failure. Minute-level telemetry includes incoming traffic, CPU utilization, database connections and latency, queue length, memory utilization, API latency, error rate, and a binary failure label. Noise and periodic workload changes make runs more realistic while remaining reproducible.

The directed graph is the **simulator's assumed ground truth**, hand-defined to mirror its structural relationships. Root-cause analysis uses elevated measurements during failure windows and the graph's upstream structure to rank evidence-backed contributors; it is not causal discovery. Interventions alter admitted traffic, CPU capacity, database connection ceiling, and worker service capacity in the equations. Same-seed comparisons pair much of the random variation.

The synthetic-mode NumPy logistic regression classifier is a predictive ML baseline. The dashboard generates eight independent seed groups, with one complete run for each of the four scenarios per seed. It holds out two complete seeds for evaluation; no row from either test seed enters training. The deterministic split is performed by seed group, and feature means and standard deviations are fit on training rows only. The reported synthetic metrics describe prediction only; they do not establish causes. The classifier and its evaluation use NumPy, with no Scikit-learn dependency.

### Measured prediction evaluation

For the dashboard defaults (240 minutes, base seed 42), the evaluation runs used seeds 142–149 across all four scenarios. Seeds 145 and 146 were held out completely; training used the other six seed groups. This produced 5,936 healthy and 1,744 failed intervals overall. On the 1,920 unseen synthetic intervals:

| Metric | Holdout result |
|---|---:|
| Accuracy | 0.9969 |
| Precision | 0.9931 |
| Recall | 0.9931 |
| F1-score | 0.9931 |
| ROC-AUC | 0.99996 |

Confusion matrix (rows: actual healthy/failure; columns: predicted healthy/failure): `[[1481, 3], [3, 433]]`. Metrics are computed from the run-generated synthetic holdout without resampling or score adjustment. These numbers are synthetic evaluation results, not real-world accuracy. ROC-AUC is reported as unavailable when the holdout contains only one class.

The dashboard compares the selected run with a default-configuration baseline using the same scenario, duration, and seed. Telemetry plots use separate panels and units. Comparison values are shown in a labelled table instead of a mixed-unit bar chart. Failure rate is the percentage of simulated intervals marked failed.

### Reproducible demonstration run

For **Cascading failure**, 240 minutes, seed 42, the current simulator produces the following synthetic comparison:

| Metric | Baseline (4 CPU / 80 DB pool / 8 workers) | Intervention (8 CPU / 120 DB pool / 12 workers) |
|---|---:|---:|
| Failure rate | 63.75% | 50.42% |
| Average API latency | 160.34 ms | 114.66 ms |
| Average CPU utilization | 49.44% | 29.34% |
| Average database latency | 97.79 ms | 80.73 ms |
| Average queue length | 272.38 requests | 104.10 requests |

These figures are synthetic outputs from the simulator, not real production measurements. The configured database pool also adds queueing latency when simulated connection demand exceeds pool capacity.

## Limitations

Synthetic-mode data and relationships are generated by the simulator. Its thresholds, units, and dynamics are illustrative and not calibrated to a particular cloud. Synthetic root-cause ranking is heuristic and inherits the graph assumptions. Synthetic holdout runs are unseen during training, but come from the same simulator, so they do not estimate real-world performance or incident prevalence. Real-data results are limited to selected archive days, annotation coverage, and the documented unsupervised ranking protocol; the dataset's fault labels do not provide confirmed healthy examples. Neither mode proves causal effects in production infrastructure.

## Future improvements

Calibrate the simulator against anonymized operational traces, add uncertainty intervals and sensitivity analysis, validate interventions across repeated seeds, and compare rankings against incident labels reviewed by domain experts. More detailed queueing, autoscaling, and workload models could improve realism while keeping assumptions auditable.
