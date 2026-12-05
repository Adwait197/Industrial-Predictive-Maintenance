# Data Dictionary

## Document control

| Item | Value |
|---|---|
| Project | Industrial Equipment Predictive Maintenance Data Platform |
| Dataset | Microsoft Azure Predictive Maintenance |
| Source | https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance |
| Nature of data | Simulated (not real plant data) |
| Raw files | PdM_telemetry.csv, PdM_errors.csv, PdM_maint.csv, PdM_failures.csv, PdM_machines.csv |
| Raw format | CSV |
| Raw row counts | telemetry 876,100; errors 3,919; maint 3,286; failures 761; machines 100 |
| Telemetry period | 2015-01-01 06:00 to 2016-01-01 06:00 (8,761 hourly readings per machine) |
| Catalog / schema | `workspace.predictive_maintenance` |
| Prepared by | Adwait Gaur |

## Grain and keys

| Table | One row = | Business key |
|---|---|---|
| telemetry | one hourly sensor reading for one machine | `machine_id` + `event_timestamp` (verified unique) |
| errors | one error event on one machine | `machine_id` + `event_timestamp` + `error_id` |
| maint | one component replacement on one machine | `machine_id` + `event_timestamp` + `component` |
| failures | one component failure on one machine | `machine_id` + `event_timestamp` + `failed_component` |
| machines | one machine | `machine_id` |
| gold_equipment_health_daily | one machine on one day | `machine_id` + `event_date` |
| gold_sensor_anomalies | one unusual reading for one sensor | `machine_id` + `event_timestamp` + `sensor` |
| gold_failure_precursors | one failure | `machine_id` + `failure_time` + `failed_component` |
| gold_maintenance_kpis | one component on one machine | `machine_id` + `component` |
| ml_failure_features / gold_failure_risk_predictions | one machine at 06:00 on one day | `machine_id` + `decision_date` |

## Source-to-Silver mapping

| Source field | Bronze field | Silver field | Type | Notes |
|---|---|---|---|---|
| machineID | machineID | machine_id | int | Present in all 5 files; must exist in machines (referential integrity) |
| datetime | datetime | event_timestamp | timestamp | Format `yyyy-MM-dd HH:mm:ss`; no timezone given in source |
| volt | volt | volt | double | Unit not documented; observed 95.333 to 255.124 |
| rotate | rotate | rotate | double | Unit not documented; observed 138.432 to 695.020 |
| pressure | pressure | pressure | double | Unit not documented; observed 51.237 to 185.951 |
| vibration | vibration | vibration | double | Unit not documented; observed 14.877 to 76.791 |
| errorID | errorID | error_id | string | error1 to error5 |
| comp | comp | component | string | comp1 to comp4 |
| failure | failure | failed_component | string | comp1 to comp4 |
| model | model | model | string | model1 to model4 |
| age | age | age | int | 0 to 20; unit not documented |
| (added) | _ingestion_timestamp | _ingestion_timestamp | timestamp | When the row entered Bronze |
| (added) | _source_file | _source_file | string | Source file path (`_metadata.file_path`) |
| (added) | _rescued_data | (dropped after checks) | string | Values that did not fit the declared schema |
| (derived) | | _record_id | string | SHA-256 of machine_id and event_timestamp |

## Derived Silver features (telemetry)

| Field | Definition |
|---|---|
| `<sensor>_mean_24h` | Average over the current hour and previous 23 hours for the same machine (time-based window) |
| `<sensor>_std_24h` | Sample standard deviation over the same window |
| `<sensor>_dev_from_24h_mean` | Current value minus `<sensor>_mean_24h` |
| `readings_in_24h` | Readings in the window (1 to 24; below 24 only in each machine's first 23 hours) |
| `hours_since_compN_replacement` | Hours since component N was last replaced on that machine (maintenance records from 2014 included as starting points) |

## Data-quality rules

| Rule | Applies to | Condition | Action |
|---|---|---|---|
| missing_machine_id | all | machine id is null | Reject (quarantine) |
| missing_event_time | all event tables | timestamp is null | Reject |
| duplicate_extra_copy | all | business key seen before (keep earliest ingested) | Reject extra copies |
| missing_sensor_value | telemetry | any of the 4 sensors is null | Reject |
| negative_sensor_value | telemetry | any sensor below 0 | Reject |
| unparsed_source_value | all | `_rescued_data` is not null | Reject |
| unknown_machine | errors, maint, failures | machine id not in machines table | Reject |
| invalid_error_id / invalid_component / invalid_model | category columns | not in the observed code set | Reject |
| invalid_age | machines | age below 0 | Reject |

No upper limits are applied: the source documents none, and high readings may be genuine warning signs.

## Reconciliation controls (measured)

| Control | Expected | Actual | Status |
|---|---:|---:|---|
| Source rows = Bronze rows (telemetry) | 876,100 | 876,100 | PASS |
| Bronze = Silver valid + rejected (telemetry, after planted batch) | 876,103 | 876,100 + 3 | PASS |
| Bronze = Silver valid + rejected (errors / maint / failures / machines) | 3,919 / 3,286 / 761 / 100 | same, 0 rejected | PASS |
| Silver telemetry = enriched telemetry | 876,100 | 876,100 | PASS |
| Gold daily readings = Silver readings | 876,100 | 876,100 | PASS |
| Gold daily failures = Silver failures in period | 761 | 761 | PASS |
| Failures with same-hour replacement | n/a | 743 of 761 | Reported (18 share one off-schedule timestamp) |

## Assumptions and limitations

1. The data is simulated; results are for learning and demonstration, not live maintenance decisions.
2. Timestamps represent elapsed hourly time; the source does not state a timezone.
3. Sensor and age units are not documented.
4. 18 failures at 2015-01-02 03:00 have no matching replacement record; they are retained and reported separately.
5. Failure days are rare (about 2% of machine-days), so model evaluation uses precision, recall and PR-AUC.
