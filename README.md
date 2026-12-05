# Industrial Predictive Maintenance Data Platform

**Databricks | PySpark | Spark SQL | Delta Lake | Unity Catalog | Lakeflow Jobs | AI/BI Dashboards | scikit-learn | MLflow**

An end-to-end Databricks Lakehouse pipeline that turns hourly sensor readings from 100 industrial machines into
validated, business-ready tables, a 4-page equipment-health dashboard, and a failure-prediction model tested on
months it never saw.

![Fleet overview](docs/dashboard_1_fleet_overview.png)

---

## 1. Business problem

Rotating equipment (pumps, compressors, motors) fails in ways that are expensive when unplanned. Maintenance teams
want to know, every morning: **which machines are likely to fail in the next 24 hours, and which part?**

Answering that needs more than a model. It needs a reliable data platform first: raw sensor, error, maintenance and
failure records that are ingested without loss, validated, joined on a consistent key, and summarised into
tables people can trust. This project builds that platform, then puts a small, honestly evaluated model on top.

## 2. Architecture

```mermaid
flowchart LR
    A[5 raw CSVs<br/>Kaggle] --> B[Unity Catalog<br/>Volume]
    B --> C[Bronze<br/>5 Delta tables<br/>raw + lineage]
    C --> D[Silver<br/>validated, renamed,<br/>quarantine tables,<br/>rolling features]
    D --> E[Gold<br/>health, anomalies,<br/>precursors, KPIs]
    D --> F[ML features<br/>Spark SQL]
    F --> G[Random forest<br/>scikit-learn + MLflow]
    G --> H[Gold predictions]
    E --> I[AI/BI Dashboard]
    H --> I
```

| Layer | Purpose | Tables |
|---|---|---|
| **Bronze** | Store the source exactly as received, with lineage (`_ingestion_timestamp`, `_source_file`, `_rescued_data`) | `bronze_telemetry`, `bronze_errors`, `bronze_maint`, `bronze_failures`, `bronze_machines` |
| **Silver** | Rename, validate, quarantine bad rows with reasons, join, and build reusable features | `silver_telemetry`, `silver_telemetry_rejected`, `silver_errors`, `silver_maint`, `silver_failures`, `silver_machines`, `silver_events_rejected`, `silver_telemetry_enriched`, `silver_quality_summary` |
| **Gold** | Answer business questions directly | `gold_sensor_anomalies`, `gold_equipment_health_daily`, `gold_failure_precursors`, `gold_maintenance_kpis`, `gold_failure_risk_predictions` |

A Databricks **Job** (`pm_silver_gold_refresh`) runs Silver -> enrichment -> Gold as three dependent tasks on
serverless compute. Every notebook ends in `assert` checks, so a failed quality check stops the chain before Gold
is rebuilt on bad data.

![Job run](docs/job_run.png)

## 3. Dataset

[Microsoft Azure Predictive Maintenance](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)
(Kaggle). **Simulated data**, not real plant historian data.

| File | Rows | One row = |
|---|---:|---|
| `PdM_telemetry.csv` (80.14 MB) | 876,100 | one hourly reading (volt, rotate, pressure, vibration) for one machine |
| `PdM_errors.csv` | 3,919 | one error event (error1 to error5) |
| `PdM_maint.csv` | 3,286 | one component replacement (comp1 to comp4) |
| `PdM_failures.csv` | 761 | one component failure |
| `PdM_machines.csv` | 100 | one machine (model1 to model4, age 0 to 20) |

Telemetry covers 2015-01-01 06:00 to 2016-01-01 06:00: 100 machines x 8,761 hourly readings, no gaps.
The dataset gives no units or engineering limits, so **none were invented**. See [docs/data_dictionary.md](docs/data_dictionary.md).

## 4. Pipeline

| Notebook | What it does |
|---|---|
| `01_setup_and_explore` | Creates schema and volume; profiles all 5 files (rows, nulls, duplicates, key uniqueness) |
| `02_bronze_ingestion` | Explicit schemas (no `inferSchema`), lineage columns, rescued-data column; writes 5 Delta tables; schema-enforcement demo |
| `03_silver_telemetry` | Renames columns, applies 6 validation rules, splits valid vs rejected, builds 24-hour rolling mean/std/deviation per machine with a **time-based** window |
| `04_silver_events_and_enrichment` | Cleans the 4 event tables, adds referential-integrity checks, computes **hours since each component was last replaced** for every reading, builds the project-wide quality summary |
| `05_gold_and_sql_analytics` | Builds 4 Gold tables in Spark SQL, reconciles them to Silver, answers 6 business questions ([sql/equipment_analytics.sql](sql/equipment_analytics.sql)) |
| `06_delta_incremental_and_time_travel` | Incremental load with `MERGE`, idempotency test, planted bad batch, time travel, `OPTIMIZE` |
| `07_failure_prediction_ml` | Leakage-safe feature table, time-based train/test split, rule vs logistic regression vs random forest, ablation, MLflow |

## 5. Data quality

**Rules (Silver).** Missing machine id, missing timestamp, duplicate business key (keep first arrival,
quarantine extra copies), missing sensor value, negative sensor value, unparsed source value, unknown machine
(referential integrity), invalid category (error/component/model codes). Every rejected row is kept in a
quarantine table with its reasons; nothing is silently deleted.

**Deliberately not a rule:** "value too high". Without documented limits, a high vibration could be a genuine
warning sign. Bad data is rejected; unusual data is kept and analysed.

**Proving the rules work.** The real data turned out to be fully clean (0 nulls, 0 duplicates), so the rules
were tested with planted rows:

- Self-test in notebook 03: 6 planted rows -> 1 valid, 5 rejected, each by its own rule
- Self-test in notebook 04: machine 999 caught as `unknown_machine`, `error9` caught as `invalid_error_id`
- End-to-end in notebook 06: an incremental batch with 3 bad rows -> Bronze kept them for audit, the Job's Silver
  layer quarantined exactly those 3 (`missing_machine_id`, `missing_sensor_value`, `negative_sensor_value`),
  traced back to their source file. Gold was unaffected.

**Reconciliation at every layer.** Source rows = Bronze rows for all 5 tables; Bronze = Valid + Rejected for every
Silver table (telemetry: 876,103 = 876,100 + 3 after the planted batch); every Gold count column sums back to Silver
(readings 876,100; errors 3,919; failures 761; replacements 2,886); every Gold table passes a unique-key check.

**A real anomaly, investigated.** A cross-table check found 743 of 761 failures had a matching same-hour replacement.
The other 18 all share one timestamp, 2015-01-02 03:00, while every other failure and all 3,286 maintenance records
are logged at 06:00; their previous replacement was 117 to 2,997 hours earlier, ruling out a mis-logged replacement.
They were retained and both counts (761 and 743) are reported.

## 6. Results

### What warns of a failure? (Spark SQL over Gold)

| Signal | 24 h before a failure | Ordinary day |
|---|---:|---:|
| At least one error | **98.0%** | 9.4% |
| At least one statistical anomaly (z >= 3 vs previous 24 h) | 51.0% | 54.0% |

- **Errors are the strongest warning.** error5 is followed by a failure within 24 h 57.0% of the time (error1: 21.4%).
- **Each component fails with its own sensor signature** (24 h before failure vs the machine's yearly average):
  comp1 volt +20.1, comp2 rotation -77.6, comp3 pressure +24.2, comp4 vibration +9.9; other sensors within about +-6.
- **The z-score anomaly flags had no warning value.** The drift is slow, so a "previous 24 hours" baseline drifts
  with it. The window you compare against decides what you can see.

### Health rule: tested, failed, replaced

| Rule | Ordinary days flagged | Failures flagged (day of or day before) |
|---|---:|---:|
| v1: anomalies + errors | 58.3% | 98.9% |
| v2: errors only | **9.4%** | 98.2% |

False alarms fell about 6x with almost no loss in failures flagged. Both rules are kept (`health_status_v1`,
`health_status`) so the comparison stays reproducible.

### Failure prediction (test period Sep to Dec 2015, never seen in training)

One row per machine per day at 06:00; label = any failure in the next 24 hours; 23 features using only past data
(24 h sensor drift vs the previous 7 days, 24 h error counts by type, hours since each component's last replacement,
model, age). Train Jan 9 to Aug 30 (23,400 rows), one-day gap, test Sep 1 to Dec 31 (12,200 rows, 1.84% failure days).

| Model | Precision | Recall | F1 | PR-AUC | Caught | False alarms | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule: error5 or 2+ errors | 0.624 | 0.671 | 0.647 | n/a | 151 | 91 | 74 |
| Logistic regression | 0.578 | 1.000 | 0.733 | 0.822 | 225 | 164 | 0 |
| **Random forest** | **0.978** | **1.000** | **0.989** | **0.999** | **225** | **5** | **0** |

**Is it too good to be true?** An ablation trained the same model on one feature group at a time:
errors only 0.671 PR-AUC, hours since replacement + model/age 0.374, sensor drift 0.288, and sensor variability
**0.019, the same as chance (base rate 0.018)**. No single group comes close to 0.999, which is evidence against
leakage: the power comes from combining "something is wrong" (errors), "which part" (drift) and "how worn"
(hours since replacement). The near-perfect score also reflects the simulator's clean precursor patterns;
**real plant data would score much lower.**

## 7. Delta Lake features demonstrated

![Time travel](docs/delta_time_travel.png)

| Step | Rows | Version |
|---|---:|---:|
| Initial load | 876,100 | 0 |
| `DELETE` December (deletion vectors, no files rewritten) | 801,000 | 1 |
| `MERGE` December batch (75,100 inserted) | 876,100 | 2 |
| Same `MERGE` re-run (**0 inserted: idempotent**) | 876,100 | 3 |
| `MERGE` planted test batch (3 inserted, re-sent row skipped) | 876,103 | 4 |
| `OPTIMIZE` (files 4 -> 1, rows unchanged) | 876,103 | 5 |

Also: schema enforcement (an extra-column append was refused with `DELTA_METADATA_MISMATCH`), null-safe merge keys
(`<=>`), and Parquet compression (80.14 MB CSV -> 26.3 MB Delta).

## 8. Dashboard

Built with Databricks AI/BI Dashboards on the Gold tables (datasets in [sql/dashboard_datasets.sql](sql/dashboard_datasets.sql)).
The live dashboard is published inside the Databricks workspace (account access only), so screenshots are shown here.

| Page | Screenshot |
|---|---|
| Fleet overview | [view](docs/dashboard_1_fleet_overview.png) |
| Machine drill-down (machine 99) | [part 1](docs/dashboard_2_machine_drilldown_1.png), [part 2](docs/dashboard_2_machine_drilldown_2.png) |
| Before a failure | [view](docs/dashboard_3_before_failure.png) |
| Failure prediction | [view](docs/dashboard_4_failure_prediction.png) |

![Failure prediction](docs/dashboard_4_failure_prediction.png)

## 9. Engineering decisions

- **Declared schemas, not `inferSchema`:** avoids an extra full read and silent type changes when a bad value arrives.
- **Bronze keeps everything:** rejection happens in Silver, with reasons, so every row is accounted for.
- **Deterministic deduplication:** keep the first-ingested copy, ordered by ingestion time and source file.
- **Time-based windows (`rangeBetween` in seconds), not row-based:** a missing hour cannot stretch a "24-hour" window.
- **A reading is never part of its own baseline** for anomaly detection.
- **Broadcast joins** for the 100-row machine table, so the large table is never shuffled for that lookup.
- **MERGE on the business key with null-safe equality** for idempotent incremental loads.
- **Full three-part table names** in jobs, after an idle serverless session lost its `USE SCHEMA` setting.
- **Time-based ML split with a one-day gap**, a baseline to beat, precision/recall instead of accuracy, and an ablation.

## 10. Known limitations

1. The dataset is **simulated**; patterns are cleaner than real equipment data, and results are educational, not for live maintenance decisions.
2. No units or engineering limits are provided, so range rules are limited to physical impossibilities (negative values).
3. 18 failures share one off-schedule timestamp and have no matching replacement record (retained, reported separately).
4. Silver and Gold are rebuilt in full each run; only Bronze ingestion is incremental. At larger scale, Silver would move to incremental processing.
5. The model was tested on one held-out period from the same 100 machines; it has not been tested on unseen machines.

## 11. How to run

1. Create a Databricks workspace (built on Free Edition, serverless) and link this repo as a Git folder.
2. Download the 5 CSVs from Kaggle and upload them to `/Volumes/workspace/predictive_maintenance/raw_files/azure_pdm/`
   (run the first code cell of notebook 01 to create the schema and volume).
3. Run notebooks `01` to `07` in order, or run `01`, `02`, then the Job (03 -> 04 -> 05), then `06` and `07`.
4. Create the dashboard from `sql/dashboard_datasets.sql`.

## 12. Repository structure

```
notebooks/   01 to 07, Databricks source notebooks
sql/         equipment_analytics.sql, dashboard_datasets.sql
docs/        data_dictionary.md, screenshots
```
