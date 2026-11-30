# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 03 - Silver Layer: Clean and Validate Telemetry
# MAGIC
# MAGIC **Goal:** turn `bronze_telemetry` into two Silver tables:
# MAGIC - `silver_telemetry`: readings that passed every rule, with tidy names and 24-hour rolling features
# MAGIC - `silver_telemetry_rejected`: readings that failed a rule, with the reason written next to them
# MAGIC
# MAGIC Analogy: if Bronze is the receiving dock, Silver is **quality inspection**. Every box is checked.
# MAGIC Good boxes go to the shelves. Bad boxes go to a quarantine area with a label saying what is wrong.
# MAGIC Nothing is thrown in the bin, so every row can still be accounted for.
# MAGIC
# MAGIC **Built from the supplied Day 2 notebook, with 4 fixes:**
# MAGIC 1. Real table and column names (no placeholders)
# MAGIC 2. Duplicates: keep the first copy, reject only the extra copies (the original rejected *both*)
# MAGIC 3. No invented engineering limits: only rules the data itself can justify
# MAGIC 4. Rolling window measured in **hours**, not rows, so a missing hour cannot stretch the window

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration

# COMMAND ----------

from functools import reduce
from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG = "workspace"
SCHEMA = "predictive_maintenance"

BRONZE_TABLE   = f"{CATALOG}.{SCHEMA}.bronze_telemetry"
SILVER_TABLE   = f"{CATALOG}.{SCHEMA}.silver_telemetry"
REJECTED_TABLE = f"{CATALOG}.{SCHEMA}.silver_telemetry_rejected"

SENSORS = ["volt", "rotate", "pressure", "vibration"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read Bronze and rename columns
# MAGIC
# MAGIC Silver uses consistent, readable names. Every table in the project will use `machine_id` and
# MAGIC `event_timestamp`, so joins later are simple. The audit columns from Bronze are kept.

# COMMAND ----------

bronze_df = spark.table(BRONZE_TABLE)
bronze_count = bronze_df.count()
print(f"Bronze rows: {bronze_count:,}")

standardized_df = bronze_df.select(
    F.col("machineID").alias("machine_id"),
    F.col("datetime").alias("event_timestamp"),
    *SENSORS,
    "_rescued_data",
    "_ingestion_timestamp",
    "_source_file",
)

# A fingerprint for each row: same machine + same hour always gives the same id.
standardized_df = standardized_df.withColumn(
    "_record_id",
    F.sha2(F.concat_ws("||",
        F.coalesce(F.col("machine_id").cast("string"), F.lit("<NULL>")),
        F.coalesce(F.col("event_timestamp").cast("string"), F.lit("<NULL>")),
    ), 256),
)

standardized_df.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The validation rules
# MAGIC
# MAGIC Each rule becomes a True/False column. A row is **rejected** if any rule is True.
# MAGIC
# MAGIC | Rule | Why it is justified without inventing limits |
# MAGIC |---|---|
# MAGIC | `missing_machine_id` | A reading with no machine cannot be used for any machine-level analysis |
# MAGIC | `missing_event_time` | A reading with no time cannot be placed in a trend |
# MAGIC | `duplicate_extra_copy` | Same machine + same hour twice: keep the first, reject the extras |
# MAGIC | `missing_sensor_value` | Health features need all 4 sensors for that hour |
# MAGIC | `negative_sensor_value` | Voltage, rotation, pressure and vibration magnitudes cannot be below zero |
# MAGIC | `unparsed_source_value` | Bronze rescued a value that did not fit the schema |
# MAGIC
# MAGIC **Deliberately NOT a rule:** "value too high". The dataset gives no units or limits, so a high
# MAGIC vibration might be a real warning sign, not bad data. Unusual-but-real readings stay in Silver
# MAGIC and are flagged later as anomalies in Gold. Bad data and unusual data are different things.

# COMMAND ----------

def apply_rules(df):
    """Adds one rule_* column per rule, a rejection_reasons list, and record_status."""

    # Number each copy of the same machine + hour. Copy 1 = earliest ingested.
    copy_window = (Window.partitionBy("machine_id", "event_timestamp")
                         .orderBy(F.col("_ingestion_timestamp"), F.col("_source_file")))
    df = df.withColumn("_copy_number", F.row_number().over(copy_window))

    any_sensor_missing  = reduce(lambda a, b: a | b, [F.col(s).isNull() for s in SENSORS])
    any_sensor_negative = reduce(lambda a, b: a | b, [F.col(s) < 0 for s in SENSORS])

    rules = {
        "missing_machine_id":    F.col("machine_id").isNull(),
        "missing_event_time":    F.col("event_timestamp").isNull(),
        "duplicate_extra_copy":  F.col("_copy_number") > 1,
        "missing_sensor_value":  any_sensor_missing,
        "negative_sensor_value": F.coalesce(any_sensor_negative, F.lit(False)),
        "unparsed_source_value": F.col("_rescued_data").isNotNull(),
    }

    for name, condition in rules.items():
        df = df.withColumn(f"rule_{name}", condition)

    reasons = F.array(*[F.when(F.col(f"rule_{n}"), F.lit(n)) for n in rules])
    df = (df.withColumn("rejection_reasons", F.filter(reasons, lambda x: x.isNotNull()))
            .withColumn("record_status",
                        F.when(F.size("rejection_reasons") > 0, "REJECTED").otherwise("VALID")))
    return df, list(rules)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Prove the rules work (self-test)
# MAGIC
# MAGIC Our real data is clean, so the rules would reject 0 rows and we could not tell if they work.
# MAGIC So we build 6 fake rows with **known** problems and check each rule catches exactly its problem.
# MAGIC Nothing here is written to any table. This is like testing a smoke alarm with test smoke.

# COMMAND ----------

test_df = (
    spark.createDataFrame(
        [
            (1,    "2015-01-01 06:00:00", 170.0, 450.0, 100.0, 40.0, "test_a.csv"),  # good
            (1,    "2015-01-01 06:00:00", 170.0, 450.0, 100.0, 40.0, "test_b.csv"),  # extra copy of row 1
            (None, "2015-01-01 07:00:00", 170.0, 450.0, 100.0, 40.0, "test_a.csv"),  # no machine
            (2,    None,                  170.0, 450.0, 100.0, 40.0, "test_a.csv"),  # no time
            (3,    "2015-01-01 06:00:00", 170.0, 450.0,  -5.0, 40.0, "test_a.csv"),  # negative pressure
            (4,    "2015-01-01 06:00:00", 170.0, 450.0, 100.0, None, "test_a.csv"),  # missing vibration
        ],
        "machine_id int, ts_text string, volt double, rotate double, pressure double, vibration double, _source_file string",
    )
    .withColumn("event_timestamp", F.to_timestamp("ts_text"))
    .drop("ts_text")
    .withColumn("_ingestion_timestamp", F.current_timestamp())
    .withColumn("_rescued_data", F.lit(None).cast("string"))
)

test_result, _ = apply_rules(test_df)
display(test_result.select("machine_id", "event_timestamp", *SENSORS, "_source_file",
                           "rejection_reasons", "record_status"))

expected = {"VALID": 1, "REJECTED": 5}
actual = {r["record_status"]: r["count"] for r in test_result.groupBy("record_status").count().collect()}
assert actual == expected, f"Self-test failed: expected {expected}, got {actual}"
print("Self-test PASSED: 1 valid, 5 rejected, each for its planted reason")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Apply the rules to the real data

# COMMAND ----------

checked_df, rule_names = apply_rules(standardized_df)

rule_cols = [f"rule_{n}" for n in rule_names]

valid_df = (checked_df.filter(F.col("record_status") == "VALID")
                      .drop(*rule_cols, "rejection_reasons", "record_status",
                            "_copy_number", "_rescued_data"))

rejected_df = (checked_df.filter(F.col("record_status") == "REJECTED")
                         .drop(*rule_cols, "_copy_number")
                         .withColumn("_rejected_timestamp", F.current_timestamp()))

valid_count = valid_df.count()
rejected_count = rejected_df.count()

print(f"Bronze rows:   {bronze_count:,}")
print(f"Valid rows:    {valid_count:,}")
print(f"Rejected rows: {rejected_count:,}")

assert bronze_count == valid_count + rejected_count, "Reconciliation failed: rows went missing"
print("PASS: Bronze = Valid + Rejected (no row lost)")

# COMMAND ----------

# Which rules fired, and how often (empty if nothing was rejected)
display(
    rejected_df.select(F.explode("rejection_reasons").alias("reason"))
               .groupBy("reason").count().orderBy(F.desc("count"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Rolling 24-hour features per machine
# MAGIC
# MAGIC For each reading we look back over **that machine's last 24 hours** (this hour + the 23 before it):
# MAGIC - `<sensor>_mean_24h`: the average, which shows the machine's recent "normal"
# MAGIC - `<sensor>_std_24h`: how much it has been jumping around
# MAGIC - `<sensor>_dev_from_24h_mean`: how far *this* reading is from its recent normal
# MAGIC
# MAGIC Analogy: a doctor does not judge your temperature against everyone else's; they compare it with
# MAGIC *your* usual. The window gives each machine its own moving baseline.
# MAGIC
# MAGIC **Why hours, not rows:** `rangeBetween` uses the timestamp in seconds. If an hour were ever missing,
# MAGIC a 24-*row* window would quietly stretch to 25 hours. A 24-*hour* window cannot.
# MAGIC
# MAGIC `partitionBy("machine_id")` groups each machine's rows together. Spark has to move rows between
# MAGIC workers to do this; that movement is called a **shuffle**, and it is the most expensive thing Spark does.

# COMMAND ----------

WINDOW_SECONDS = 23 * 3600   # current hour + previous 23 hours = 24 hourly readings

w24 = (Window.partitionBy("machine_id")
             .orderBy(F.col("event_timestamp").cast("long"))
             .rangeBetween(-WINDOW_SECONDS, 0))

silver_df = (valid_df
             .withColumn("event_date", F.to_date("event_timestamp"))
             .withColumn("readings_in_24h", F.count(F.lit(1)).over(w24)))

for s in SENSORS:
    silver_df = (silver_df
        .withColumn(f"{s}_mean_24h", F.avg(s).over(w24))
        .withColumn(f"{s}_std_24h", F.stddev_samp(s).over(w24))
        .withColumn(f"{s}_dev_from_24h_mean", F.col(s) - F.col(f"{s}_mean_24h")))

silver_df = silver_df.withColumn("_silver_processed_timestamp", F.current_timestamp())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Write the two Silver tables

# COMMAND ----------

(silver_df.write.format("delta").mode("overwrite")
          .option("overwriteSchema", "true").saveAsTable(SILVER_TABLE))

(rejected_df.write.format("delta").mode("overwrite")
            .option("overwriteSchema", "true").saveAsTable(REJECTED_TABLE))

silver_written = spark.table(SILVER_TABLE).count()
rejected_written = spark.table(REJECTED_TABLE).count()
print(f"{SILVER_TABLE}: {silver_written:,} rows")
print(f"{REJECTED_TABLE}: {rejected_written:,} rows")
assert silver_written + rejected_written == bronze_count, "Written tables do not reconcile to Bronze"
print("PASS: written tables reconcile to Bronze")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Check the rolling window behaves as expected
# MAGIC
# MAGIC For machine 1, `readings_in_24h` should climb 1, 2, 3 ... 24 over the first day, then stay at 24.
# MAGIC The first 23 hours have a smaller window because there is no earlier data to look back on.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT event_timestamp, readings_in_24h,
# MAGIC        ROUND(vibration, 2)                  AS vibration,
# MAGIC        ROUND(vibration_mean_24h, 2)         AS vibration_mean_24h,
# MAGIC        ROUND(vibration_dev_from_24h_mean, 2) AS vibration_dev
# MAGIC FROM workspace.predictive_maintenance.silver_telemetry
# MAGIC WHERE machine_id = 1
# MAGIC ORDER BY event_timestamp
# MAGIC LIMIT 27

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Across ALL machines: the window should never hold more than 24 readings
# MAGIC SELECT MIN(readings_in_24h) AS min_window,
# MAGIC        MAX(readings_in_24h) AS max_window,
# MAGIC        SUM(CASE WHEN readings_in_24h = 24 THEN 1 ELSE 0 END) AS full_windows,
# MAGIC        COUNT(*) AS total_rows
# MAGIC FROM workspace.predictive_maintenance.silver_telemetry

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 3 Findings (measured)
# MAGIC
# MAGIC - Self-test: 6 planted rows -> 1 valid, 5 rejected, each caught by its own rule (PASS)
# MAGIC - Bronze / Valid / Rejected: 876,100 / 876,100 / 0 (reconciliation PASS)
# MAGIC - Rules that fired on real data: none (consistent with Session 1: no nulls, duplicates or negatives)
# MAGIC - Window check: min 1, max 24 readings; 873,800 full windows of 876,100 rows
# MAGIC   (2,300 partial = 100 machines x 23 start-up hours, as expected)
# MAGIC - Machine 1: readings_in_24h climbs 1 to 24 over the first day; first-row deviation is 0 and std is null (one reading only)
# MAGIC - Timing: feature cell <1s (lazy plan only); write 11s (shuffle + window calculations run here)
# MAGIC - New feature columns: event_date, readings_in_24h, and for each of volt/rotate/pressure/vibration:
# MAGIC   _mean_24h, _std_24h, _dev_from_24h_mean

# COMMAND ----------

