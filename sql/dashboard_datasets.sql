-- =====================================================================
-- Industrial Predictive Maintenance Data Platform
-- AI/BI Dashboard datasets (one query per dataset)
-- Paste each query into the dashboard's Data tab as its own dataset.
-- All names are full 3-part names, so they work in any session.
-- =====================================================================


-- ---------------------------------------------------------------------
-- PAGE 1: Fleet overview
-- ---------------------------------------------------------------------

-- Dataset: ds_daily_fleet
-- One row per day: fleet-wide failures, errors and machines on Alert
SELECT event_date,
       SUM(failure_count)                                       AS failures,
       SUM(error_count)                                         AS errors,
       SUM(CASE WHEN health_status = 'Alert' THEN 1 ELSE 0 END) AS machines_on_alert,
       COUNT(DISTINCT machine_id)                               AS machines
FROM workspace.predictive_maintenance.gold_equipment_health_daily
GROUP BY event_date;

-- Dataset: ds_component_model
-- Failures and fleet MTBF per machine model and component
SELECT model,
       component,
       COUNT(*)                                                 AS machines,
       SUM(failures)                                            AS failures,
       SUM(planned_replacements)                                AS planned_replacements,
       ROUND(8760.0 * COUNT(*) / NULLIF(SUM(failures), 0), 0)   AS fleet_mtbf_hours
FROM workspace.predictive_maintenance.gold_maintenance_kpis
GROUP BY model, component;


-- ---------------------------------------------------------------------
-- PAGE 2: Machine drill-down (used with a machine_id filter)
-- ---------------------------------------------------------------------

-- Dataset: ds_machine_daily
SELECT machine_id, event_date, model, age,
       avg_volt, avg_rotate, avg_pressure, avg_vibration,
       error_count, error5_count, failure_count, replacement_count,
       max_hours_since_any_replacement, health_status
FROM workspace.predictive_maintenance.gold_equipment_health_daily;


-- ---------------------------------------------------------------------
-- PAGE 3: Before a failure
-- ---------------------------------------------------------------------

-- Dataset: ds_precursor_shift
-- Average shift of each sensor in the 24 h before a failure, by failed component
SELECT failed_component, sensor, ROUND(AVG(shift), 2) AS avg_shift
FROM (
  SELECT failed_component,
         stack(4,
               'volt',      pre_avg_volt      - machine_avg_volt,
               'rotate',    pre_avg_rotate    - machine_avg_rotate,
               'pressure',  pre_avg_pressure  - machine_avg_pressure,
               'vibration', pre_avg_vibration - machine_avg_vibration) AS (sensor, shift)
  FROM workspace.predictive_maintenance.gold_failure_precursors
)
GROUP BY failed_component, sensor;

-- Dataset: ds_error_followups
-- Share of each error type that is followed by a failure within 24 h
WITH before AS (
  SELECT e.error_id, COUNT(*) AS errors_before_failure
  FROM workspace.predictive_maintenance.gold_failure_precursors f
  JOIN workspace.predictive_maintenance.silver_errors e
    ON  e.machine_id = f.machine_id
    AND e.event_timestamp >= f.failure_time - INTERVAL 24 HOURS
    AND e.event_timestamp <  f.failure_time
  GROUP BY e.error_id
),
total AS (
  SELECT error_id, COUNT(*) AS errors_total
  FROM workspace.predictive_maintenance.silver_errors
  GROUP BY error_id
)
SELECT t.error_id, t.errors_total,
       COALESCE(b.errors_before_failure, 0) AS errors_before_failure,
       ROUND(COALESCE(b.errors_before_failure, 0) * 100.0 / t.errors_total, 1) AS pct_followed_by_failure
FROM total t LEFT JOIN before b USING (error_id);


-- ---------------------------------------------------------------------
-- PAGE 4: Model output (test period Sep to Dec 2015)
-- ---------------------------------------------------------------------

-- Dataset: ds_model_confusion
SELECT SUM(CASE WHEN predicted_alert = 1 AND fails_next_24h = 1 THEN 1 ELSE 0 END) AS failures_caught,
       SUM(CASE WHEN predicted_alert = 1 AND fails_next_24h = 0 THEN 1 ELSE 0 END) AS false_alarms,
       SUM(CASE WHEN predicted_alert = 0 AND fails_next_24h = 1 THEN 1 ELSE 0 END) AS failures_missed,
       COUNT(*)                                                                   AS machine_days
FROM workspace.predictive_maintenance.gold_failure_risk_predictions;

-- Dataset: ds_daily_alerts
SELECT decision_date,
       SUM(predicted_alert) AS model_alerts,
       SUM(fails_next_24h)  AS actual_failures
FROM workspace.predictive_maintenance.gold_failure_risk_predictions
GROUP BY decision_date;

-- Dataset: ds_alert_list
SELECT decision_date, machine_id, risk_score, errors_24h, error5_24h,
       CASE WHEN fails_next_24h = 1 THEN 'Failed' ELSE 'No failure' END AS outcome
FROM workspace.predictive_maintenance.gold_failure_risk_predictions
WHERE predicted_alert = 1;
