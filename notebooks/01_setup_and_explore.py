# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 01 - Setup and First Look at the Data
# MAGIC
# MAGIC **Goal of this notebook:** create our storage spaces, load the 5 raw CSV files, and *look* at them
# MAGIC before we build anything. No tables are written here. This is pure exploration.
# MAGIC
# MAGIC **Dataset:** Microsoft Azure Predictive Maintenance (Kaggle). Simulated data for 100 machines.
# MAGIC
# MAGIC | File | What one row means (to confirm below) |
# MAGIC |---|---|
# MAGIC | `PdM_telemetry.csv` | One hourly sensor reading for one machine (volt, rotate, pressure, vibration) |
# MAGIC | `PdM_errors.csv` | One error event logged by a machine |
# MAGIC | `PdM_maint.csv` | One component replacement (scheduled or after failure) |
# MAGIC | `PdM_failures.csv` | One component failure |
# MAGIC | `PdM_machines.csv` | One machine: its model and age |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Create the schema and volume
# MAGIC
# MAGIC Think of Unity Catalog like a filing cabinet:
# MAGIC - **Catalog** = the cabinet. Free Edition gives you one called `workspace`.
# MAGIC - **Schema** = a drawer. We make one called `predictive_maintenance` for this project.
# MAGIC - **Volume** = a folder in that drawer for *raw files* (CSVs). Tables go in the drawer itself.
# MAGIC
# MAGIC **Run this cell first, then upload the 5 CSVs into the volume (see instructions), then run the rest.**

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "predictive_maintenance"
VOLUME = "raw_files"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/azure_pdm"
print("Upload the CSVs into this folder:", RAW_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Check the files arrived

# COMMAND ----------

for f in dbutils.fs.ls(RAW_PATH):
    print(f"{f.name:<25} {f.size / 1_000_000:>8.2f} MB")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Load each CSV into a DataFrame
# MAGIC
# MAGIC A **DataFrame** is a table that Spark can split across many machines and process in parallel.
# MAGIC It looks like a Pandas DataFrame, but Pandas runs on one computer while Spark can run on hundreds.
# MAGIC
# MAGIC `inferSchema=True` lets Spark *guess* each column's type. That is fine for exploring.
# MAGIC In Bronze (next session) we will write the schema ourselves, because guesses can be wrong.

# COMMAND ----------

from pyspark.sql import functions as F

FILES = {
    "telemetry": "PdM_telemetry.csv",
    "errors":    "PdM_errors.csv",
    "maint":     "PdM_maint.csv",
    "failures":  "PdM_failures.csv",
    "machines":  "PdM_machines.csv",
}

dfs = {
    name: spark.read.csv(f"{RAW_PATH}/{file}", header=True, inferSchema=True)
    for name, file in FILES.items()
}

for name, df in dfs.items():
    print(f"\n=== {name} ===")
    df.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Lazy evaluation in action
# MAGIC
# MAGIC Spark does not do work the moment you ask. It writes down a *plan* and waits.
# MAGIC - **Transformations** (filter, select, join) only add steps to the plan. They are instant.
# MAGIC - **Actions** (count, show, write) make Spark actually run the plan.
# MAGIC
# MAGIC Analogy: writing a shopping list (transformations) vs. actually going to the shop (action).
# MAGIC Notice the first cell below finishes instantly, and the second one takes time.

# COMMAND ----------

# Transformation only: nothing runs yet
high_vibration = dfs["telemetry"].filter(F.col("vibration") > 60)
print("Plan created. No data has been read yet.")

# COMMAND ----------

# Action: now Spark reads the file and does the work
print("High-vibration readings:", high_vibration.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Profile every file: rows, exact duplicates, nulls

# COMMAND ----------

summary_rows = []
for name, df in dfs.items():
    rows = df.count()
    exact_dupes = rows - df.dropDuplicates().count()
    null_counts = df.select(
        [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    ).first().asDict()
    total_nulls = sum(v or 0 for v in null_counts.values())
    summary_rows.append((name, rows, len(df.columns), exact_dupes, total_nulls))

profile_df = spark.createDataFrame(
    summary_rows, "file string, rows long, columns int, exact_duplicate_rows long, total_null_cells long"
)
display(profile_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Look closer at telemetry (the main sensor table)

# COMMAND ----------

tel = dfs["telemetry"]

# How many machines, and what time period?
display(tel.agg(
    F.countDistinct("machineID").alias("machines"),
    F.min("datetime").alias("first_reading"),
    F.max("datetime").alias("last_reading"),
))

# COMMAND ----------

# Basic statistics for each sensor: count, mean, stddev, min, max
display(tel.select("volt", "rotate", "pressure", "vibration").describe())

# COMMAND ----------

# Is "machine + hour" unique? This will become our business key.
key_dupes = (
    tel.groupBy("machineID", "datetime").count()
       .filter(F.col("count") > 1)
)
print("Machine-hour combinations that appear more than once:", key_dupes.count())

# COMMAND ----------

# Readings per machine. Hourly data for a full year would be close to 24 x 365 = 8,760.
display(
    tel.groupBy("machineID").count()
       .agg(F.min("count").alias("min_per_machine"),
            F.max("count").alias("max_per_machine"),
            F.avg("count").alias("avg_per_machine"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Look at the event tables

# COMMAND ----------

display(dfs["errors"].groupBy("errorID").count().orderBy("errorID"))

# COMMAND ----------

display(dfs["maint"].groupBy("comp").count().orderBy("comp"))

# COMMAND ----------

display(dfs["failures"].groupBy("failure").count().orderBy("failure"))

# COMMAND ----------

display(dfs["machines"].groupBy("model").agg(
    F.count("*").alias("machines"),
    F.min("age").alias("min_age"),
    F.max("age").alias("max_age"),
).orderBy("model"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 1 Findings (measured)
# MAGIC
# MAGIC - Telemetry rows: 876,100 (100 machines x 8,761 hourly readings)
# MAGIC - Errors / Maint / Failures / Machines rows: 3,919 / 3,286 / 761 / 100
# MAGIC - Time period: 2015-01-01 06:00 to 2016-01-01 06:00 (one year; 8,761 readings because both ends are counted)
# MAGIC - Exact duplicate rows: 0 in all 5 files
# MAGIC - Null cells: 0 in all 5 files
# MAGIC - Duplicate machine + hour keys: 0 (machineID + datetime is a valid business key)
# MAGIC - Readings per machine: min 8,761, max 8,761 (no missing hours)
# MAGIC - Error types: 5 (error1 to error5). Components: 4 (comp1 to comp4). Machine models: 4 (model1 to model4), ages 0 to 20
# MAGIC - Sensor ranges (min / max): volt 95.333/255.124 , rotate 138.432/695.020 , pressure 51.237/185.951 , vibration 14.877/76.791
# MAGIC - Surprising: the data is fully clean because it is simulated; maintenance records start in 2014, before telemetry begins;
# MAGIC   maintenance (3,286) far outnumbers failures (761), so most maintenance is planned
# MAGIC - Units: not given in the dataset; no engineering limits will be invented

# COMMAND ----------

