-- =====================================================================
-- Industrial Predictive Maintenance Data Platform
-- Spark SQL analytics over the Gold layer
-- Source: notebooks/05_gold_and_sql_analytics.py (section 6)
-- Results quoted in README.md were measured on the full 2015 dataset.
-- =====================================================================

-- Q1. How many machine-days fall in each health status (v2 rule)?
SELECT health_status,
       COUNT(*) AS machine_days,
       ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_of_days
FROM workspace.predictive_maintenance.gold_equipment_health_daily
GROUP BY health_status
ORDER BY machine_days DESC;

-- Q1b. Rule v1 (anomalies + errors) vs v2 (errors only): false alarms vs failures warned about
WITH f AS (
  SELECT DISTINCT machine_id, to_date(failure_time) AS fail_date
  FROM workspace.predictive_maintenance.gold_failure_precursors
),
warned AS (
  SELECT f.machine_id, f.fail_date,
         MAX(CASE WHEN h.health_status_v1 = 'Alert'  THEN 1 ELSE 0 END) AS v1_alert,
         MAX(CASE WHEN h.health_status_v1 <> 'Normal' THEN 1 ELSE 0 END) AS v1_flag,
         MAX(CASE WHEN h.health_status = 'Alert'     THEN 1 ELSE 0 END) AS v2_alert,
         MAX(CASE WHEN h.health_status <> 'Normal'   THEN 1 ELSE 0 END) AS v2_flag
  FROM f
  JOIN workspace.predictive_maintenance.gold_equipment_health_daily h
    ON h.machine_id = f.machine_id
   AND h.event_date BETWEEN date_sub(f.fail_date, 1) AND f.fail_date
  GROUP BY f.machine_id, f.fail_date
),
ordinary AS (
  SELECT * FROM workspace.predictive_maintenance.gold_equipment_health_daily
  WHERE readings = 24 AND failure_count = 0
)
SELECT 'v1: anomalies + errors' AS rule,
       ROUND(AVG(CASE WHEN health_status_v1 = 'Alert'  THEN 1 ELSE 0 END) * 100, 1) AS pct_ordinary_days_alert,
       ROUND(AVG(CASE WHEN health_status_v1 <> 'Normal' THEN 1 ELSE 0 END) * 100, 1) AS pct_ordinary_days_flagged,
       (SELECT ROUND(AVG(v1_alert) * 100, 1) FROM warned) AS pct_failures_alerted,
       (SELECT ROUND(AVG(v1_flag)  * 100, 1) FROM warned) AS pct_failures_flagged
FROM ordinary
UNION ALL
SELECT 'v2: errors only',
       ROUND(AVG(CASE WHEN health_status = 'Alert'  THEN 1 ELSE 0 END) * 100, 1),
       ROUND(AVG(CASE WHEN health_status <> 'Normal' THEN 1 ELSE 0 END) * 100, 1),
       (SELECT ROUND(AVG(v2_alert) * 100, 1) FROM warned),
       (SELECT ROUND(AVG(v2_flag)  * 100, 1) FROM warned)
FROM ordinary;

-- Q2. Do warning signs come before failures? (24 h before a failure vs ordinary full days)
WITH before_failure AS (
  SELECT COUNT(*) AS n,
         SUM(CASE WHEN anomalies_24h_before > 0 THEN 1 ELSE 0 END) AS with_anomaly,
         SUM(CASE WHEN errors_24h_before > 0 THEN 1 ELSE 0 END)    AS with_error
  FROM workspace.predictive_maintenance.gold_failure_precursors
),
ordinary AS (
  SELECT COUNT(*) AS n,
         SUM(CASE WHEN anomaly_count > 0 THEN 1 ELSE 0 END) AS with_anomaly,
         SUM(CASE WHEN error_count > 0 THEN 1 ELSE 0 END)   AS with_error
  FROM workspace.predictive_maintenance.gold_equipment_health_daily
  WHERE readings = 24 AND failure_count = 0
)
SELECT '24 h before a failure' AS window, n,
       ROUND(with_anomaly * 100.0 / n, 1) AS pct_with_anomaly,
       ROUND(with_error * 100.0 / n, 1)   AS pct_with_error
FROM before_failure
UNION ALL
SELECT 'Ordinary day (no failure)', n,
       ROUND(with_anomaly * 100.0 / n, 1), ROUND(with_error * 100.0 / n, 1)
FROM ordinary;

-- Q3. Before each type of failure, which sensor moves, and which way?
SELECT failed_component,
       COUNT(*) AS failures,
       ROUND(AVG(pre_avg_volt - machine_avg_volt), 2)           AS volt_shift,
       ROUND(AVG(pre_avg_rotate - machine_avg_rotate), 2)       AS rotate_shift,
       ROUND(AVG(pre_avg_pressure - machine_avg_pressure), 2)   AS pressure_shift,
       ROUND(AVG(pre_avg_vibration - machine_avg_vibration), 2) AS vibration_shift
FROM workspace.predictive_maintenance.gold_failure_precursors
GROUP BY failed_component
ORDER BY failed_component;

-- Q4. Which error types are most often followed by a failure within 24 h?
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
  FROM workspace.predictive_maintenance.silver_errors GROUP BY error_id
)
SELECT t.error_id, t.errors_total, COALESCE(b.errors_before_failure, 0) AS errors_before_failure,
       ROUND(COALESCE(b.errors_before_failure, 0) * 100.0 / t.errors_total, 1) AS pct_followed_by_failure
FROM total t LEFT JOIN before b USING (error_id)
ORDER BY pct_followed_by_failure DESC;

-- Q5. Reliability by machine model and component (failures and fleet MTBF)
SELECT model, component,
       COUNT(*) AS machines,
       SUM(failures) AS failures,
       ROUND(8760.0 * COUNT(*) / NULLIF(SUM(failures), 0), 0) AS fleet_mtbf_hours
FROM workspace.predictive_maintenance.gold_maintenance_kpis
GROUP BY model, component
ORDER BY model, component;

-- Q6. Top 10 machines to inspect first: most Alert days, with their failures
SELECT machine_id, MAX(model) AS model, MAX(age) AS age,
       SUM(CASE WHEN health_status = 'Alert' THEN 1 ELSE 0 END) AS alert_days,
       SUM(anomaly_count) AS anomalies,
       SUM(error_count)   AS errors,
       SUM(failure_count) AS failures
FROM workspace.predictive_maintenance.gold_equipment_health_daily
GROUP BY machine_id
ORDER BY alert_days DESC, failures DESC
LIMIT 10;
