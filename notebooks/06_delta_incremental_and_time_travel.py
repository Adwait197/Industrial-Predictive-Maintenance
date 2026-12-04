# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 06 - Delta Lake: Incremental Loads, MERGE, Time Travel and OPTIMIZE
# MAGIC
# MAGIC **The real-world situation we simulate:** sensor data does not arrive once. It arrives in batches
# MAGIC (every hour, day or month). Rebuilding the whole table every time new data arrives is slow and wasteful
# MAGIC on big data. So we load **only the new batch** and add it to the existing table. That is an **incremental load**.
# MAGIC
# MAGIC **What we do, using REAL data (nothing invented except 3 clearly labelled test rows):**
# MAGIC 1. Pretend December has not arrived yet: remove December from `bronze_telemetry` with a Delta `DELETE`
# MAGIC 2. December "arrives" as a new file. Load it with `MERGE`
# MAGIC 3. Run the same `MERGE` again to prove it does **not** create duplicates (idempotent)
# MAGIC 4. A test batch arrives with 3 planted bad rows + 1 re-sent row. Watch Bronze keep the bad rows and skip the
# MAGIC    re-send, then (in the Job) watch Silver quarantine the bad rows
# MAGIC 5. **Time travel:** read the table as it was at every step
# MAGIC 6. **OPTIMIZE:** tidy small files into bigger ones
# MAGIC
# MAGIC Analogy: Delta's history (the transaction log) is like **track changes** in Word. Every edit is recorded,
# MAGIC you can see who changed what, and you can look at any earlier version.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration and the Bronze reader (same as notebook 02)

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T

spark.sql("USE CATALOG workspace")
spark.sql("USE SCHEMA predictive_maintenance")

BRONZE = "bronze_telemetry"
RAW_FILE = "/Volumes/workspace/predictive_maintenance/raw_files/azure_pdm/PdM_telemetry.csv"
INCOMING = "/Volumes/workspace/predictive_maintenance/raw_files/incoming"

TELEMETRY_SCHEMA = T.StructType([
    T.StructField("datetime",  T.TimestampType(), True),
    T.StructField("machineID", T.IntegerType(),   True),
    T.StructField("volt",      T.DoubleType(),    True),
    T.StructField("rotate",    T.DoubleType(),    True),
    T.StructField("pressure",  T.DoubleType(),    True),
    T.StructField("vibration", T.DoubleType(),    True),
])

def read_bronze_csv(path):
    """Exactly the same reading rules as notebook 02, so incremental rows look identical to the first load."""
    return (spark.read.format("csv")
                 .option("header", "true")
                 .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
                 .option("rescuedDataColumn", "_rescued_data")
                 .schema(TELEMETRY_SCHEMA)
                 .load(path)
                 .withColumn("_ingestion_timestamp", F.current_timestamp())
                 .withColumn("_source_file", F.col("_metadata.file_path")))

def write_csv(df, path):
    (df.coalesce(1).write.mode("overwrite")
       .option("header", "true")
       .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
       .csv(path))

def bronze_count():
    return spark.table(BRONZE).count()

print(f"Rows in {BRONZE} right now: {bronze_count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Create the "incoming" December file
# MAGIC
# MAGIC We cut December (2015-12-01 onwards) out of the original CSV and save it as its own file in an
# MAGIC `incoming` folder. This is real data, just packaged as if it had arrived later.

# COMMAND ----------

december = (spark.read.option("header", "true")
                      .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
                      .schema(TELEMETRY_SCHEMA)
                      .csv(RAW_FILE)
                      .filter(F.col("datetime") >= "2015-12-01"))

write_csv(december, f"{INCOMING}/telemetry_2015_12")
print("December rows written to incoming:", spark.read.option("header", "true").csv(f"{INCOMING}/telemetry_2015_12").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Pretend December has not arrived: Delta DELETE
# MAGIC
# MAGIC A plain CSV or Parquet folder cannot delete rows. You would have to rewrite everything.
# MAGIC Delta can, and it records the delete as a new version.

# COMMAND ----------

before = bronze_count()
spark.sql(f"DELETE FROM {BRONZE} WHERE datetime >= '2015-12-01'")
after = bronze_count()
print(f"Before DELETE: {before:,}   After DELETE: {after:,}   Removed: {before - after:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. December arrives: load it with MERGE
# MAGIC
# MAGIC **MERGE** compares each incoming row with the table using a key (machine + hour):
# MAGIC - **No match** -> it is new -> INSERT it
# MAGIC - **Match** -> we already have it -> do nothing
# MAGIC
# MAGIC Analogy: checking deliveries against the stock register. A box already on the register is not booked in twice.
# MAGIC
# MAGIC `<=>` is **null-safe equals**: it treats two nulls as equal. Plain `=` says "null = null" is unknown, so a
# MAGIC row with a missing machine id would never match and would be inserted again on every re-run.

# COMMAND ----------

MERGE_SQL = f"""
MERGE INTO {BRONZE} AS t
USING incoming_batch AS s
ON  t.machineID <=> s.machineID
AND t.datetime  <=> s.datetime
WHEN NOT MATCHED THEN INSERT *
"""

read_bronze_csv(f"{INCOMING}/telemetry_2015_12").createOrReplaceTempView("incoming_batch")
display(spark.sql(MERGE_SQL))
print(f"Rows in {BRONZE} after December MERGE: {bronze_count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Run the exact same MERGE again (idempotency test)
# MAGIC
# MAGIC Pipelines get re-run all the time: a job fails halfway, someone clicks Run twice, a file is sent twice.
# MAGIC A good load gives the same result however many times it runs. Expect **0 inserted**.

# COMMAND ----------

display(spark.sql(MERGE_SQL))
print(f"Rows in {BRONZE} after re-running the MERGE: {bronze_count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. A test batch with planted problems
# MAGIC
# MAGIC 4 rows, clearly labelled as a test file:
# MAGIC
# MAGIC | Row | Problem | Expected in Bronze | Expected in Silver |
# MAGIC |---|---|---|---|
# MAGIC | no machine id | `missing_machine_id` | inserted (Bronze keeps everything) | rejected |
# MAGIC | machine 5, pressure -12 | `negative_sensor_value` | inserted | rejected |
# MAGIC | machine 7, vibration missing | `missing_sensor_value` | inserted | rejected |
# MAGIC | machine 1, 2015-12-01 06:00, a real reading sent again | re-send | **skipped by MERGE** | never arrives |
# MAGIC
# MAGIC The planted rows use 10:30, a time no real reading has, so they cannot clash with real data.

# COMMAND ----------

planted = (spark.createDataFrame(
    [
        (None, "2015-12-15 10:00:00", 170.0, 450.0, 100.0, 40.0),
        (5,    "2015-12-15 10:30:00", 170.0, 450.0, -12.0, 40.0),
        (7,    "2015-12-15 10:30:00", 170.0, 450.0, 100.0, None),
    ],
    "machineID int, ts string, volt double, rotate double, pressure double, vibration double")
    .withColumn("datetime", F.to_timestamp("ts"))
    .select("datetime", "machineID", "volt", "rotate", "pressure", "vibration"))

resend = (spark.table(BRONZE)
               .filter((F.col("machineID") == 1) & (F.col("datetime") == "2015-12-01 06:00:00"))
               .select("datetime", "machineID", "volt", "rotate", "pressure", "vibration"))

write_csv(planted.unionByName(resend), f"{INCOMING}/planted_test_batch")

read_bronze_csv(f"{INCOMING}/planted_test_batch").createOrReplaceTempView("incoming_batch")
display(spark.sql(MERGE_SQL))
print(f"Rows in {BRONZE} after the test batch: {bronze_count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Time travel: the table at every step
# MAGIC
# MAGIC `DESCRIBE HISTORY` lists every version. `VERSION AS OF n` reads the table exactly as it was at version n.
# MAGIC Useful for: "what did the data look like when that report was made?", or undoing a mistake.

# COMMAND ----------

history = spark.sql(f"DESCRIBE HISTORY {BRONZE}").select("version", "timestamp", "operation", "operationMetrics")
display(history.orderBy("version"))

# COMMAND ----------

rows = []
for h in history.orderBy("version").collect():
    n = spark.sql(f"SELECT COUNT(*) AS n FROM {BRONZE} VERSION AS OF {h['version']}").first()["n"]
    rows.append((h["version"], h["operation"], n))

display(spark.createDataFrame(rows, "version long, operation string, rows_at_this_version long"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. OPTIMIZE: tidy up small files
# MAGIC
# MAGIC Every DELETE and MERGE writes new small files. Many small files make reads slower (Spark opens each one).
# MAGIC `OPTIMIZE` rewrites them into fewer, larger files. **The data does not change**, only how it is stored,
# MAGIC so the row count must stay the same.
# MAGIC
# MAGIC Analogy: combining lots of half-empty boxes on a shelf into a few full ones.

# COMMAND ----------

files_before = spark.sql(f"DESCRIBE DETAIL {BRONZE}").first()["numFiles"]
rows_before = bronze_count()

display(spark.sql(f"OPTIMIZE {BRONZE}"))

files_after = spark.sql(f"DESCRIBE DETAIL {BRONZE}").first()["numFiles"]
rows_after = bronze_count()
print(f"Files: {files_before} -> {files_after}")
print(f"Rows:  {rows_before:,} -> {rows_after:,}")
assert rows_before == rows_after, "OPTIMIZE must never change the data"
print("PASS: OPTIMIZE changed the files, not the data")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. What happens next
# MAGIC
# MAGIC Bronze now has the 3 planted rows. They should **not** reach Gold. The Databricks **Job** runs notebooks
# MAGIC 03, 04 and 05 in order; Silver should quarantine exactly these 3 rows. Check after the Job:

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Run this AFTER the Job finishes
# MAGIC SELECT machine_id, event_timestamp, pressure, vibration, rejection_reasons, _source_file
# MAGIC FROM workspace.predictive_maintenance.silver_telemetry_rejected

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Run this AFTER the Job finishes: telemetry row of the quality summary
# MAGIC SELECT * FROM workspace.predictive_maintenance.silver_quality_summary WHERE table_name = 'telemetry'

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 6 Findings (measured)
# MAGIC
# MAGIC - December incoming file: 75,100 rows (751 hours x 100 machines; includes 2016-01-01 00:00 to 06:00)
# MAGIC - DELETE: 876,100 -> 801,000 (removed 75,100); Delta used deletion vectors, so no files were rewritten
# MAGIC - December MERGE: 75,100 inserted
# MAGIC - Same MERGE re-run: 0 inserted, 0 updated (idempotent); it still created a new version in the history
# MAGIC - Test batch MERGE: 3 inserted (planted bad rows); the re-sent real reading was skipped; Bronze 876,103
# MAGIC - Time travel: v0 876,100 (create) -> v1 801,000 (delete) -> v2 876,100 (merge) -> v3 876,100 (re-run) -> v4 876,103 (test batch)
# MAGIC - OPTIMIZE: files 4 -> 1, rows 876,103 unchanged (PASS)
# MAGIC - Job pm_silver_gold_refresh (03 -> 04 -> 05, serverless): Succeeded in 4m 37s
# MAGIC   (silver_telemetry 3m 2s, silver_events_enrichment 52s, gold_analytics 42s)
# MAGIC - After Job: silver_telemetry_rejected holds exactly the 3 planted rows (missing_machine_id, missing_sensor_value,
# MAGIC   negative_sensor_value); quality summary 876,103 = 876,100 + 3, reconciled
# MAGIC - Lesson: after an idle session reset, USE CATALOG/SCHEMA was lost; full 3-part table names fixed it

# COMMAND ----------

