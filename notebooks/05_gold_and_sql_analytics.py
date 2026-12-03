# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 05 - Gold Layer and Spark SQL Analytics
# MAGIC
# MAGIC **Goal:** turn clean Silver data into tables that answer business questions directly.
# MAGIC
# MAGIC | Gold table | Grain (one row = ...) | Answers |
# MAGIC |---|---|---|
# MAGIC | `gold_sensor_anomalies` | one unusual reading (machine + hour + sensor) | Where and when did a sensor behave abnormally? |
# MAGIC | `gold_equipment_health_daily` | one machine on one day | How healthy was each machine each day? |
# MAGIC | `gold_failure_precursors` | one failure | What did the machine look like in the 24 hours before it failed? |
# MAGIC | `gold_maintenance_kpis` | one component on one machine | How often does each component fail or get replaced? |
# MAGIC
# MAGIC **Silver vs Gold in one sentence:** Silver is *clean data*, Gold is *answers*. Silver keeps every hourly
# MAGIC reading; Gold summarises, flags and compares so a manager or a dashboard can use it without any further work.
# MAGIC
# MAGIC Almost every cell here is **Spark SQL**. Same engine as PySpark, different language.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Point SQL at our schema
# MAGIC
# MAGIC `USE` sets the default catalog and schema for the rest of the notebook, so we can write
# MAGIC `silver_errors` instead of `workspace.predictive_maintenance.silver_errors` every time.

# COMMAND ----------

spark.sql("USE CATALOG workspace")
spark.sql("USE SCHEMA predictive_maintenance")

def assert_unique(table, keys):
    dupes = spark.sql(f"SELECT {keys}, COUNT(*) AS n FROM {table} GROUP BY {keys} HAVING n > 1").count()
    rows = spark.table(table).count()
    assert dupes == 0, f"{table}: {dupes} duplicate keys on ({keys})"
    print(f"PASS  {table}: {rows:,} rows, key ({keys}) is unique")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Gold table 1: sensor anomalies
# MAGIC
# MAGIC **The rule, in plain words:** a reading is an anomaly if it is **3 or more standard deviations** away from
# MAGIC that machine's average for that sensor over the **previous 24 hours**.
# MAGIC
# MAGIC - "Standard deviation" (std) = how much the sensor normally wobbles. A z-score of 3 means "3 normal wobbles
# MAGIC   away from usual". It is a common statistical convention, **not** an engineering limit, and we say so.
# MAGIC - **Previous** 24 hours, not "including this hour": a reading should not be part of its own baseline,
# MAGIC   or a big spike would drag its own average up and hide itself. That is why we recalculate here instead
# MAGIC   of reusing the Silver `_mean_24h` columns (which include the current hour).
# MAGIC - Only readings with a **full** 24-hour history are judged (the first 24 hours per machine are skipped).
# MAGIC
# MAGIC **New SQL ideas:**
# MAGIC - `LATERAL VIEW stack(4, ...)` turns 4 sensor columns into 4 rows (wide to long), so one rule covers all sensors.
# MAGIC - `WINDOW w AS (... RANGE BETWEEN 86400 PRECEDING AND 3600 PRECEDING)`: from 24 hours ago up to 1 hour ago,
# MAGIC   measured in seconds.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_sensor_anomalies AS
# MAGIC WITH long AS (
# MAGIC   SELECT machine_id, event_timestamp, event_date, model, sensor, value
# MAGIC   FROM silver_telemetry_enriched
# MAGIC   LATERAL VIEW stack(4,
# MAGIC       'volt', volt, 'rotate', rotate, 'pressure', pressure, 'vibration', vibration) s AS sensor, value
# MAGIC ),
# MAGIC baseline AS (
# MAGIC   SELECT *,
# MAGIC          AVG(value)         OVER w AS baseline_mean,
# MAGIC          STDDEV_SAMP(value) OVER w AS baseline_std,
# MAGIC          COUNT(value)       OVER w AS baseline_readings
# MAGIC   FROM long
# MAGIC   WINDOW w AS (PARTITION BY machine_id, sensor
# MAGIC                ORDER BY unix_timestamp(event_timestamp)
# MAGIC                RANGE BETWEEN 86400 PRECEDING AND 3600 PRECEDING)
# MAGIC )
# MAGIC SELECT machine_id, event_timestamp, event_date, model, sensor,
# MAGIC        ROUND(value, 3)                                   AS value,
# MAGIC        ROUND(baseline_mean, 3)                           AS baseline_mean,
# MAGIC        ROUND(baseline_std, 3)                            AS baseline_std,
# MAGIC        ROUND((value - baseline_mean) / baseline_std, 2)  AS z_score,
# MAGIC        CASE WHEN value > baseline_mean THEN 'HIGH' ELSE 'LOW' END AS direction
# MAGIC FROM baseline
# MAGIC WHERE baseline_readings = 24
# MAGIC   AND baseline_std > 0
# MAGIC   AND ABS(value - baseline_mean) / baseline_std >= 3

# COMMAND ----------

assert_unique("gold_sensor_anomalies", "machine_id, event_timestamp, sensor")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- How many anomalies per sensor, and which direction?
# MAGIC SELECT sensor, direction, COUNT(*) AS anomalies, ROUND(AVG(ABS(z_score)), 2) AS avg_abs_z
# MAGIC FROM gold_sensor_anomalies
# MAGIC GROUP BY sensor, direction
# MAGIC ORDER BY sensor, direction

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Gold table 2: daily equipment health
# MAGIC
# MAGIC One row per machine per day, with sensor averages and peaks, and counts of anomalies, errors,
# MAGIC failures and replacements. Each count is built in its own small CTE (`WITH ... AS`), then joined.
# MAGIC
# MAGIC **`health_status`** uses only **warning signs** (anomalies and errors), never the failure itself.
# MAGIC That way we can later test honestly whether "Alert" days really come before failures.
# MAGIC
# MAGIC | Status | v2 rule (evidence-based, see section 6 Q2 and Q4) |
# MAGIC |---|---|
# MAGIC | Alert | any error5, or 2+ errors that day |
# MAGIC | Watch | exactly 1 error |
# MAGIC | Normal | no errors |
# MAGIC
# MAGIC `health_status_v1` keeps the first rule (anomalies + errors) for comparison. Q2 showed anomalies had no warning value.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_equipment_health_daily AS
# MAGIC WITH tele AS (
# MAGIC   SELECT machine_id, event_date,
# MAGIC          MAX(model) AS model, MAX(age) AS age,
# MAGIC          COUNT(*) AS readings,
# MAGIC          ROUND(AVG(volt), 2) AS avg_volt,           ROUND(MAX(volt), 2) AS max_volt,
# MAGIC          ROUND(AVG(rotate), 2) AS avg_rotate,       ROUND(MIN(rotate), 2) AS min_rotate,
# MAGIC          ROUND(AVG(pressure), 2) AS avg_pressure,   ROUND(MAX(pressure), 2) AS max_pressure,
# MAGIC          ROUND(AVG(vibration), 2) AS avg_vibration, ROUND(MAX(vibration), 2) AS max_vibration,
# MAGIC          ROUND(MAX(GREATEST(hours_since_comp1_replacement, hours_since_comp2_replacement,
# MAGIC                             hours_since_comp3_replacement, hours_since_comp4_replacement)), 1)
# MAGIC              AS max_hours_since_any_replacement
# MAGIC   FROM silver_telemetry_enriched
# MAGIC   GROUP BY machine_id, event_date
# MAGIC ),
# MAGIC anom AS (SELECT machine_id, event_date, COUNT(*) AS anomaly_count
# MAGIC          FROM gold_sensor_anomalies GROUP BY machine_id, event_date),
# MAGIC err  AS (SELECT machine_id, to_date(event_timestamp) AS event_date,
# MAGIC                 COUNT(*) AS error_count,
# MAGIC                 SUM(CASE WHEN error_id = 'error5' THEN 1 ELSE 0 END) AS error5_count
# MAGIC          FROM silver_errors GROUP BY 1, 2),
# MAGIC fail AS (SELECT machine_id, to_date(event_timestamp) AS event_date, COUNT(*) AS failure_count
# MAGIC          FROM silver_failures GROUP BY 1, 2),
# MAGIC repl AS (SELECT machine_id, to_date(event_timestamp) AS event_date, COUNT(*) AS replacement_count
# MAGIC          FROM silver_maint GROUP BY 1, 2)
# MAGIC SELECT t.*,
# MAGIC        COALESCE(a.anomaly_count, 0)     AS anomaly_count,
# MAGIC        COALESCE(e.error_count, 0)       AS error_count,
# MAGIC        COALESCE(f.failure_count, 0)     AS failure_count,
# MAGIC        COALESCE(r.replacement_count, 0) AS replacement_count,
# MAGIC               COALESCE(e.error5_count, 0) AS error5_count,
# MAGIC        CASE WHEN COALESCE(a.anomaly_count, 0) >= 3 OR COALESCE(e.error_count, 0) >= 2 THEN 'Alert'
# MAGIC             WHEN COALESCE(a.anomaly_count, 0) >= 1 OR COALESCE(e.error_count, 0) >= 1 THEN 'Watch'
# MAGIC             ELSE 'Normal' END AS health_status_v1,
# MAGIC        CASE WHEN COALESCE(e.error5_count, 0) >= 1 OR COALESCE(e.error_count, 0) >= 2 THEN 'Alert'
# MAGIC             WHEN COALESCE(e.error_count, 0) = 1 THEN 'Watch'
# MAGIC             ELSE 'Normal' END AS health_status
# MAGIC FROM tele t
# MAGIC LEFT JOIN anom a USING (machine_id, event_date)
# MAGIC LEFT JOIN err  e USING (machine_id, event_date)
# MAGIC LEFT JOIN fail f USING (machine_id, event_date)
# MAGIC LEFT JOIN repl r USING (machine_id, event_date)

# COMMAND ----------

assert_unique("gold_equipment_health_daily", "machine_id, event_date")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Reconciliation: do the daily totals add back up to Silver?
# MAGIC
# MAGIC Summing a Gold column must give the Silver count for the same period. Maintenance before 2015 is outside
# MAGIC the telemetry period, so it is filtered the same way on both sides.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 'readings' AS measure,
# MAGIC        (SELECT SUM(readings) FROM gold_equipment_health_daily) AS gold_total,
# MAGIC        (SELECT COUNT(*) FROM silver_telemetry_enriched)        AS silver_total
# MAGIC UNION ALL
# MAGIC SELECT 'anomalies',
# MAGIC        (SELECT SUM(anomaly_count) FROM gold_equipment_health_daily),
# MAGIC        (SELECT COUNT(*) FROM gold_sensor_anomalies)
# MAGIC UNION ALL
# MAGIC SELECT 'errors',
# MAGIC        (SELECT SUM(error_count) FROM gold_equipment_health_daily),
# MAGIC        (SELECT COUNT(*) FROM silver_errors WHERE to_date(event_timestamp) BETWEEN '2015-01-01' AND '2016-01-01')
# MAGIC UNION ALL
# MAGIC SELECT 'failures',
# MAGIC        (SELECT SUM(failure_count) FROM gold_equipment_health_daily),
# MAGIC        (SELECT COUNT(*) FROM silver_failures WHERE to_date(event_timestamp) BETWEEN '2015-01-01' AND '2016-01-01')
# MAGIC UNION ALL
# MAGIC SELECT 'replacements',
# MAGIC        (SELECT SUM(replacement_count) FROM gold_equipment_health_daily),
# MAGIC        (SELECT COUNT(*) FROM silver_maint WHERE to_date(event_timestamp) BETWEEN '2015-01-01' AND '2016-01-01')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Gold table 3: what happened in the 24 hours before each failure
# MAGIC
# MAGIC For every failure: the machine's average sensor values over the 24 hours **before** it failed, compared
# MAGIC with that machine's average over the whole year. Plus how many anomalies and errors happened in that window,
# MAGIC and how long the failed component had been running since its last replacement.
# MAGIC
# MAGIC **New SQL ideas:**
# MAGIC - A **range join**: `JOIN ... ON t.event_timestamp >= failure_time - INTERVAL 24 HOURS AND t.event_timestamp < failure_time`
# MAGIC   matches each failure to *all* readings in its window, not just one.
# MAGIC - `MAX_BY(x, event_timestamp)`: "the value of x at the latest time", i.e. the last reading before the failure.
# MAGIC - `has_same_hour_replacement` carries the 743 vs 18 finding from Session 4 into Gold.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_failure_precursors AS
# MAGIC WITH f AS (
# MAGIC   SELECT f.machine_id, f.event_timestamp AS failure_time, f.failed_component,
# MAGIC          (m.machine_id IS NOT NULL) AS has_same_hour_replacement
# MAGIC   FROM silver_failures f
# MAGIC   LEFT JOIN silver_maint m
# MAGIC     ON  f.machine_id = m.machine_id
# MAGIC     AND f.event_timestamp = m.event_timestamp
# MAGIC     AND f.failed_component = m.component
# MAGIC ),
# MAGIC pre AS (
# MAGIC   SELECT f.machine_id, f.failure_time, f.failed_component, f.has_same_hour_replacement,
# MAGIC          MAX(t.model) AS model,
# MAGIC          COUNT(t.event_timestamp)  AS readings_before,
# MAGIC          AVG(t.volt)      AS pre_avg_volt,
# MAGIC          AVG(t.rotate)    AS pre_avg_rotate,
# MAGIC          AVG(t.pressure)  AS pre_avg_pressure,
# MAGIC          AVG(t.vibration) AS pre_avg_vibration,
# MAGIC          MAX_BY(CASE f.failed_component
# MAGIC                   WHEN 'comp1' THEN t.hours_since_comp1_replacement
# MAGIC                   WHEN 'comp2' THEN t.hours_since_comp2_replacement
# MAGIC                   WHEN 'comp3' THEN t.hours_since_comp3_replacement
# MAGIC                   WHEN 'comp4' THEN t.hours_since_comp4_replacement END,
# MAGIC                 t.event_timestamp) AS hours_since_failed_component_replacement
# MAGIC   FROM f
# MAGIC   JOIN silver_telemetry_enriched t
# MAGIC     ON  t.machine_id = f.machine_id
# MAGIC     AND t.event_timestamp >= f.failure_time - INTERVAL 24 HOURS
# MAGIC     AND t.event_timestamp <  f.failure_time
# MAGIC   GROUP BY f.machine_id, f.failure_time, f.failed_component, f.has_same_hour_replacement
# MAGIC ),
# MAGIC anom AS (
# MAGIC   SELECT f.machine_id, f.failure_time, f.failed_component, COUNT(a.machine_id) AS anomalies_24h_before
# MAGIC   FROM f LEFT JOIN gold_sensor_anomalies a
# MAGIC     ON  a.machine_id = f.machine_id
# MAGIC     AND a.event_timestamp >= f.failure_time - INTERVAL 24 HOURS
# MAGIC     AND a.event_timestamp <  f.failure_time
# MAGIC   GROUP BY 1, 2, 3
# MAGIC ),
# MAGIC err AS (
# MAGIC   SELECT f.machine_id, f.failure_time, f.failed_component, COUNT(e.machine_id) AS errors_24h_before
# MAGIC   FROM f LEFT JOIN silver_errors e
# MAGIC     ON  e.machine_id = f.machine_id
# MAGIC     AND e.event_timestamp >= f.failure_time - INTERVAL 24 HOURS
# MAGIC     AND e.event_timestamp <  f.failure_time
# MAGIC   GROUP BY 1, 2, 3
# MAGIC ),
# MAGIC normal AS (
# MAGIC   SELECT machine_id,
# MAGIC          AVG(volt) AS machine_avg_volt, AVG(rotate) AS machine_avg_rotate,
# MAGIC          AVG(pressure) AS machine_avg_pressure, AVG(vibration) AS machine_avg_vibration
# MAGIC   FROM silver_telemetry_enriched GROUP BY machine_id
# MAGIC )
# MAGIC SELECT p.machine_id, p.failure_time, p.failed_component, p.model, p.has_same_hour_replacement,
# MAGIC        p.readings_before,
# MAGIC        ROUND(p.hours_since_failed_component_replacement, 1) AS hours_since_failed_component_replacement,
# MAGIC        a.anomalies_24h_before, e.errors_24h_before,
# MAGIC        ROUND(p.pre_avg_volt, 2)      AS pre_avg_volt,      ROUND(n.machine_avg_volt, 2)      AS machine_avg_volt,
# MAGIC        ROUND(p.pre_avg_rotate, 2)    AS pre_avg_rotate,    ROUND(n.machine_avg_rotate, 2)    AS machine_avg_rotate,
# MAGIC        ROUND(p.pre_avg_pressure, 2)  AS pre_avg_pressure,  ROUND(n.machine_avg_pressure, 2)  AS machine_avg_pressure,
# MAGIC        ROUND(p.pre_avg_vibration, 2) AS pre_avg_vibration, ROUND(n.machine_avg_vibration, 2) AS machine_avg_vibration
# MAGIC FROM pre p
# MAGIC JOIN anom a USING (machine_id, failure_time, failed_component)
# MAGIC JOIN err  e USING (machine_id, failure_time, failed_component)
# MAGIC JOIN normal n USING (machine_id)

# COMMAND ----------

assert_unique("gold_failure_precursors", "machine_id, failure_time, failed_component")
print("Failures in Silver:", spark.table("silver_failures").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Gold table 4: maintenance KPIs per machine and component
# MAGIC
# MAGIC Grain: one row per machine per component (100 machines x 4 components = 400 rows).
# MAGIC `CROSS JOIN` builds every machine-component pair first, so a component that never failed still gets a row
# MAGIC with 0 instead of quietly disappearing.
# MAGIC
# MAGIC - **planned_replacements** = replacements in 2015 minus failures that had a same-hour replacement
# MAGIC - **mtbf_hours** (Mean Time Between Failures) = hours observed (8,760, one year) / number of failures.
# MAGIC   A standard reliability measure: higher is better. Null where a component never failed.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold_maintenance_kpis AS
# MAGIC WITH pairs AS (
# MAGIC   SELECT m.machine_id, m.model, m.age, c.component
# MAGIC   FROM silver_machines m
# MAGIC   CROSS JOIN (VALUES ('comp1'), ('comp2'), ('comp3'), ('comp4')) AS c(component)
# MAGIC ),
# MAGIC fails AS (
# MAGIC   SELECT machine_id, failed_component AS component,
# MAGIC          COUNT(*) AS failures,
# MAGIC          SUM(CASE WHEN has_same_hour_replacement THEN 1 ELSE 0 END) AS failures_with_replacement
# MAGIC   FROM gold_failure_precursors GROUP BY 1, 2
# MAGIC ),
# MAGIC repl AS (
# MAGIC   SELECT machine_id, component, COUNT(*) AS replacements
# MAGIC   FROM silver_maint
# MAGIC   WHERE to_date(event_timestamp) BETWEEN '2015-01-01' AND '2016-01-01'
# MAGIC   GROUP BY 1, 2
# MAGIC )
# MAGIC SELECT p.machine_id, p.model, p.age, p.component,
# MAGIC        COALESCE(f.failures, 0)                                             AS failures,
# MAGIC        COALESCE(f.failures_with_replacement, 0)                            AS failures_with_replacement,
# MAGIC        COALESCE(f.failures, 0) - COALESCE(f.failures_with_replacement, 0)  AS failures_without_replacement_record,
# MAGIC        COALESCE(r.replacements, 0)                                         AS replacements,
# MAGIC        COALESCE(r.replacements, 0) - COALESCE(f.failures_with_replacement, 0) AS planned_replacements,
# MAGIC        ROUND(8760.0 / NULLIF(f.failures, 0), 1)                            AS mtbf_hours
# MAGIC FROM pairs p
# MAGIC LEFT JOIN fails f USING (machine_id, component)
# MAGIC LEFT JOIN repl  r USING (machine_id, component)

# COMMAND ----------

assert_unique("gold_maintenance_kpis", "machine_id, component")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Totals must match Session 4: 761 failures, 743 with replacement, 18 without
# MAGIC SELECT SUM(failures) AS failures,
# MAGIC        SUM(failures_with_replacement) AS with_replacement,
# MAGIC        SUM(failures_without_replacement_record) AS without_replacement,
# MAGIC        SUM(replacements) AS replacements_2015,
# MAGIC        SUM(planned_replacements) AS planned_2015
# MAGIC FROM gold_maintenance_kpis

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Spark SQL analytics: questions a maintenance manager would ask
# MAGIC
# MAGIC Each query below answers one business question from the Gold tables.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Q1. How many machine-days fall in each health status?
# MAGIC SELECT health_status,
# MAGIC        COUNT(*) AS machine_days,
# MAGIC        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_of_days
# MAGIC FROM gold_equipment_health_daily
# MAGIC GROUP BY health_status
# MAGIC ORDER BY machine_days DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Before vs after: how often each rule raises a false alarm, and how many failures it warns about
# MAGIC WITH f AS (
# MAGIC   SELECT DISTINCT machine_id, to_date(failure_time) AS fail_date FROM gold_failure_precursors
# MAGIC ),
# MAGIC warned AS (
# MAGIC   SELECT f.machine_id, f.fail_date,
# MAGIC          MAX(CASE WHEN h.health_status_v1 = 'Alert'  THEN 1 ELSE 0 END) AS v1_alert,
# MAGIC          MAX(CASE WHEN h.health_status_v1 <> 'Normal' THEN 1 ELSE 0 END) AS v1_flag,
# MAGIC          MAX(CASE WHEN h.health_status = 'Alert'     THEN 1 ELSE 0 END) AS v2_alert,
# MAGIC          MAX(CASE WHEN h.health_status <> 'Normal'   THEN 1 ELSE 0 END) AS v2_flag
# MAGIC   FROM f
# MAGIC   JOIN gold_equipment_health_daily h
# MAGIC     ON h.machine_id = f.machine_id
# MAGIC    AND h.event_date BETWEEN date_sub(f.fail_date, 1) AND f.fail_date
# MAGIC   GROUP BY f.machine_id, f.fail_date
# MAGIC ),
# MAGIC ordinary AS (
# MAGIC   SELECT * FROM gold_equipment_health_daily WHERE readings = 24 AND failure_count = 0
# MAGIC )
# MAGIC SELECT 'v1: anomalies + errors' AS rule,
# MAGIC        ROUND(AVG(CASE WHEN health_status_v1 = 'Alert'  THEN 1 ELSE 0 END) * 100, 1) AS pct_ordinary_days_alert,
# MAGIC        ROUND(AVG(CASE WHEN health_status_v1 <> 'Normal' THEN 1 ELSE 0 END) * 100, 1) AS pct_ordinary_days_flagged,
# MAGIC        (SELECT ROUND(AVG(v1_alert) * 100, 1) FROM warned) AS pct_failures_alerted,
# MAGIC        (SELECT ROUND(AVG(v1_flag)  * 100, 1) FROM warned) AS pct_failures_flagged
# MAGIC FROM ordinary
# MAGIC UNION ALL
# MAGIC SELECT 'v2: errors only',
# MAGIC        ROUND(AVG(CASE WHEN health_status = 'Alert'  THEN 1 ELSE 0 END) * 100, 1),
# MAGIC        ROUND(AVG(CASE WHEN health_status <> 'Normal' THEN 1 ELSE 0 END) * 100, 1),
# MAGIC        (SELECT ROUND(AVG(v2_alert) * 100, 1) FROM warned),
# MAGIC        (SELECT ROUND(AVG(v2_flag)  * 100, 1) FROM warned)
# MAGIC FROM ordinary

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Q2. Do warning signs come before failures? (the honest test of our health_status thresholds)
# MAGIC -- Compare: share of failures with 1+ anomaly in the 24 h before, vs share of ordinary full days with 1+ anomaly.
# MAGIC WITH before_failure AS (
# MAGIC   SELECT COUNT(*) AS n,
# MAGIC          SUM(CASE WHEN anomalies_24h_before > 0 THEN 1 ELSE 0 END) AS with_anomaly,
# MAGIC          SUM(CASE WHEN errors_24h_before > 0 THEN 1 ELSE 0 END)    AS with_error
# MAGIC   FROM gold_failure_precursors
# MAGIC ),
# MAGIC ordinary AS (
# MAGIC   SELECT COUNT(*) AS n,
# MAGIC          SUM(CASE WHEN anomaly_count > 0 THEN 1 ELSE 0 END) AS with_anomaly,
# MAGIC          SUM(CASE WHEN error_count > 0 THEN 1 ELSE 0 END)   AS with_error
# MAGIC   FROM gold_equipment_health_daily
# MAGIC   WHERE readings = 24 AND failure_count = 0
# MAGIC )
# MAGIC SELECT '24 h before a failure' AS window, n,
# MAGIC        ROUND(with_anomaly * 100.0 / n, 1) AS pct_with_anomaly,
# MAGIC        ROUND(with_error * 100.0 / n, 1)   AS pct_with_error
# MAGIC FROM before_failure
# MAGIC UNION ALL
# MAGIC SELECT 'Ordinary day (no failure)', n,
# MAGIC        ROUND(with_anomaly * 100.0 / n, 1), ROUND(with_error * 100.0 / n, 1)
# MAGIC FROM ordinary

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Q3. Before each type of failure, which sensor moves, and which way?
# MAGIC -- Average of (24 h before failure) minus (machine's yearly average)
# MAGIC SELECT failed_component,
# MAGIC        COUNT(*) AS failures,
# MAGIC        ROUND(AVG(pre_avg_volt - machine_avg_volt), 2)           AS volt_shift,
# MAGIC        ROUND(AVG(pre_avg_rotate - machine_avg_rotate), 2)       AS rotate_shift,
# MAGIC        ROUND(AVG(pre_avg_pressure - machine_avg_pressure), 2)   AS pressure_shift,
# MAGIC        ROUND(AVG(pre_avg_vibration - machine_avg_vibration), 2) AS vibration_shift
# MAGIC FROM gold_failure_precursors
# MAGIC GROUP BY failed_component
# MAGIC ORDER BY failed_component

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Q4. Which error types show up most in the 24 h before a failure, compared with how common they are overall?
# MAGIC WITH before AS (
# MAGIC   SELECT e.error_id, COUNT(*) AS errors_before_failure
# MAGIC   FROM gold_failure_precursors f
# MAGIC   JOIN silver_errors e
# MAGIC     ON  e.machine_id = f.machine_id
# MAGIC     AND e.event_timestamp >= f.failure_time - INTERVAL 24 HOURS
# MAGIC     AND e.event_timestamp <  f.failure_time
# MAGIC   GROUP BY e.error_id
# MAGIC ),
# MAGIC total AS (SELECT error_id, COUNT(*) AS errors_total FROM silver_errors GROUP BY error_id)
# MAGIC SELECT t.error_id, t.errors_total, COALESCE(b.errors_before_failure, 0) AS errors_before_failure,
# MAGIC        ROUND(COALESCE(b.errors_before_failure, 0) * 100.0 / t.errors_total, 1) AS pct_followed_by_failure
# MAGIC FROM total t LEFT JOIN before b USING (error_id)
# MAGIC ORDER BY pct_followed_by_failure DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Q5. Reliability by machine model and component: failures and MTBF
# MAGIC SELECT model, component,
# MAGIC        COUNT(*) AS machines,
# MAGIC        SUM(failures) AS failures,
# MAGIC        ROUND(8760.0 * COUNT(*) / NULLIF(SUM(failures), 0), 0) AS fleet_mtbf_hours
# MAGIC FROM gold_maintenance_kpis
# MAGIC GROUP BY model, component
# MAGIC ORDER BY model, component

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Q6. Top 10 machines to look at first: most Alert days, with their failures
# MAGIC SELECT h.machine_id, MAX(h.model) AS model, MAX(h.age) AS age,
# MAGIC        SUM(CASE WHEN h.health_status = 'Alert' THEN 1 ELSE 0 END) AS alert_days,
# MAGIC        SUM(h.anomaly_count) AS anomalies,
# MAGIC        SUM(h.error_count)   AS errors,
# MAGIC        SUM(h.failure_count) AS failures
# MAGIC FROM gold_equipment_health_daily h
# MAGIC GROUP BY h.machine_id
# MAGIC ORDER BY alert_days DESC, failures DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 5 Findings (measured)
# MAGIC
# MAGIC - gold_sensor_anomalies: 27,667 rows (~0.8% of sensor-hours), evenly split across 4 sensors and HIGH/LOW,
# MAGIC   avg |z| ~3.44. Pattern consistent with random noise
# MAGIC - gold_equipment_health_daily: 36,600 rows (100 machines x 366 dates); reconciles to Silver:
# MAGIC   readings 876,100; anomalies 27,667; errors 3,919; failures 761; replacements 2,886
# MAGIC - gold_failure_precursors: 761 rows (all failures had readings in the prior 24 h)
# MAGIC - gold_maintenance_kpis: 400 rows; failures 761 / with replacement 743 / without 18; planned replacements 2015: 2,143
# MAGIC - Q2: before a failure, 51.0% had an anomaly vs 54.0% of ordinary days (no warning value);
# MAGIC   98.0% had an error vs 9.4% of ordinary days (strong warning signal)
# MAGIC - Q3: each component has its own sensor signature in the 24 h before failure (vs machine yearly mean):
# MAGIC   comp1 volt +20.1; comp2 rotate -77.6; comp3 pressure +24.2; comp4 vibration +9.9.
# MAGIC   The drift is slow, so a previous-24h baseline drifts with it and z-score flags miss it
# MAGIC - Q4: error5 is followed by a failure 57.0% of the time; error1 only 21.4%
# MAGIC - Q5: least reliable model1 + comp3 (MTBF ~2,061 h); comp3 never failed on model3/model4; best model4 + comp4 (~7,188 h)
# MAGIC - health_status v1 -> v2 (errors only): ordinary days flagged 58.3% -> 9.4%; failures flagged 98.9% -> 98.2%;
# MAGIC   failures on Alert 49.7% -> 62.8%; ordinary days on Alert 4.7% -> 2.0%
# MAGIC - Caveat: v2 was chosen and tested on the same data; a fair held-out test is done in Session 7
# MAGIC - Q6 (v2): top 10 machines all had 8 to 19 failures (fleet average 7.6)

# COMMAND ----------

