# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 02 - Bronze Layer: Raw Ingestion into Delta Tables
# MAGIC
# MAGIC **Goal:** copy the 5 raw CSV files into 5 Delta tables, *without changing the data*.
# MAGIC
# MAGIC **What Bronze does (and does not do)**
# MAGIC
# MAGIC | Bronze DOES | Bronze does NOT |
# MAGIC |---|---|
# MAGIC | Keep every source row and the original column names | Rename, clean, remove or fix anything |
# MAGIC | Use a schema we wrote ourselves (no guessing) | Join tables together |
# MAGIC | Add 2 audit columns: when loaded, from which file | Calculate any business numbers |
# MAGIC | Catch values that do not fit the schema instead of losing them | Silently drop bad rows |
# MAGIC
# MAGIC Analogy: Bronze is the **goods-receiving dock** at a warehouse. Every box is logged
# MAGIC (what arrived, when, from which truck) and stored exactly as delivered. Inspection and
# MAGIC sorting happen later, in Silver.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T

CATALOG = "workspace"
SCHEMA = "predictive_maintenance"
RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw_files/azure_pdm"

def table_name(name: str) -> str:
    """Full 3-part Unity Catalog name: catalog.schema.table"""
    return f"{CATALOG}.{SCHEMA}.bronze_{name}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Write the schemas ourselves
# MAGIC
# MAGIC In Session 1 Spark *guessed* the types (`inferSchema`). Guessing has two problems:
# MAGIC 1. Spark reads the whole file an extra time just to guess, which is slow on big data.
# MAGIC 2. If next month's file has one bad value, the guess can silently change (e.g. a number column becomes text).
# MAGIC
# MAGIC So we declare the types up front. Source column names are kept exactly as they are (`machineID`, `datetime`).
# MAGIC Renaming to tidy names is a Silver job.

# COMMAND ----------

SCHEMAS = {
    "telemetry": T.StructType([
        T.StructField("datetime",  T.TimestampType(), True),
        T.StructField("machineID", T.IntegerType(),   True),
        T.StructField("volt",      T.DoubleType(),    True),
        T.StructField("rotate",    T.DoubleType(),    True),
        T.StructField("pressure",  T.DoubleType(),    True),
        T.StructField("vibration", T.DoubleType(),    True),
    ]),
    "errors": T.StructType([
        T.StructField("datetime",  T.TimestampType(), True),
        T.StructField("machineID", T.IntegerType(),   True),
        T.StructField("errorID",   T.StringType(),    True),
    ]),
    "maint": T.StructType([
        T.StructField("datetime",  T.TimestampType(), True),
        T.StructField("machineID", T.IntegerType(),   True),
        T.StructField("comp",      T.StringType(),    True),
    ]),
    "failures": T.StructType([
        T.StructField("datetime",  T.TimestampType(), True),
        T.StructField("machineID", T.IntegerType(),   True),
        T.StructField("failure",   T.StringType(),    True),
    ]),
    "machines": T.StructType([
        T.StructField("machineID", T.IntegerType(),   True),
        T.StructField("model",     T.StringType(),    True),
        T.StructField("age",       T.IntegerType(),   True),
    ]),
}

FILES = {
    "telemetry": "PdM_telemetry.csv",
    "errors":    "PdM_errors.csv",
    "maint":     "PdM_maint.csv",
    "failures":  "PdM_failures.csv",
    "machines":  "PdM_machines.csv",
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Read one file the Bronze way
# MAGIC
# MAGIC Three new ideas in this function:
# MAGIC - **`rescuedDataColumn`**: if a value does not fit the schema (e.g. the word `"abc"` in a number column),
# MAGIC   Databricks keeps the original text in a column called `_rescued_data` instead of quietly turning it into null.
# MAGIC   Nothing is lost.
# MAGIC - **`_ingestion_timestamp`**: when this row entered Bronze.
# MAGIC - **`_source_file`**: which file the row came from. `_metadata` is a hidden column Databricks attaches to
# MAGIC   every file it reads.

# COMMAND ----------

def read_bronze(name: str):
    return (
        spark.read
             .format("csv")
             .option("header", "true")
             .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
             .option("rescuedDataColumn", "_rescued_data")
             .schema(SCHEMAS[name])
             .load(f"{RAW_PATH}/{FILES[name]}")
             .withColumn("_ingestion_timestamp", F.current_timestamp())
             .withColumn("_source_file", F.col("_metadata.file_path"))
    )

# Look at one before writing anything
preview = read_bronze("telemetry")
preview.printSchema()
display(preview.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Write all 5 Bronze Delta tables
# MAGIC
# MAGIC - `format("delta")`: store as a Delta table (Parquet files + a transaction log).
# MAGIC - `mode("overwrite")`: re-running this notebook replaces the table instead of adding duplicate rows.
# MAGIC   Running it twice gives the same result as running it once (this is called *idempotent*).
# MAGIC - `saveAsTable(...)`: registers the table in Unity Catalog so you can find it in the Catalog
# MAGIC   and query it with SQL.

# COMMAND ----------

ingestion_log = []

for name in FILES:
    df = read_bronze(name)
    source_rows = df.count()

    (df.write
       .format("delta")
       .mode("overwrite")
       .option("overwriteSchema", "true")
       .saveAsTable(table_name(name)))

    bronze_rows = spark.table(table_name(name)).count()
    rescued_rows = spark.table(table_name(name)).filter(F.col("_rescued_data").isNotNull()).count()
    status = "PASS" if (source_rows == bronze_rows and rescued_rows == 0) else "CHECK"

    ingestion_log.append((table_name(name), source_rows, bronze_rows, rescued_rows, status))
    print(f"{status}  {table_name(name):<55} source={source_rows:>9,}  bronze={bronze_rows:>9,}  rescued={rescued_rows}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Ingestion check: source rows = Bronze rows

# COMMAND ----------

ingestion_log_df = spark.createDataFrame(
    ingestion_log,
    "table string, source_rows long, bronze_rows long, rescued_rows long, status string",
)
display(ingestion_log_df)

assert all(row[4] == "PASS" for row in ingestion_log), "At least one table failed the ingestion check"
print("All 5 Bronze tables: source rows = Bronze rows, 0 rescued rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Your first Spark SQL
# MAGIC
# MAGIC The tables are now registered, so plain SQL works on them. Same engine, different language.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT machineID, datetime, volt, rotate, pressure, vibration, _source_file, _ingestion_timestamp
# MAGIC FROM workspace.predictive_maintenance.bronze_telemetry
# MAGIC WHERE machineID = 1
# MAGIC ORDER BY datetime
# MAGIC LIMIT 5

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. What makes a Delta table different from a plain file?
# MAGIC
# MAGIC A Delta table = **Parquet data files** + a **transaction log** (`_delta_log`).
# MAGIC The log records every change, like a logbook on a machine. That log is what gives Delta:
# MAGIC - **ACID transactions**: a write either fully happens or not at all, never half.
# MAGIC - **Schema enforcement**: wrong-shaped data is refused (demo below).
# MAGIC - **Time travel**: you can read the table as it was at an earlier version.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Format, number of files, size, and where the table lives
# MAGIC DESCRIBE DETAIL workspace.predictive_maintenance.bronze_telemetry

# COMMAND ----------

# MAGIC %sql
# MAGIC -- The logbook: every write is a numbered version
# MAGIC DESCRIBE HISTORY workspace.predictive_maintenance.bronze_telemetry

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Schema enforcement demo
# MAGIC
# MAGIC We try to append a row with an **extra column** (`location`) that the table does not have.
# MAGIC A plain CSV or Parquet folder would accept it without complaint. Delta refuses.

# COMMAND ----------

bad_rows = spark.createDataFrame(
    [(999, "model9", 5, "Abu Dhabi")],
    "machineID int, model string, age int, location string",
)

try:
    bad_rows.write.format("delta").mode("append").saveAsTable(table_name("machines"))
    print("Unexpected: the write was accepted")
except Exception as e:
    print("Delta refused the write. First part of the error message:\n")
    print(str(e)[:400])

# Confirm the table was not changed
print("\nRows in bronze_machines after the failed write:", spark.table(table_name("machines")).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 2 Findings (measured)
# MAGIC
# MAGIC - Bronze tables created: 5 (bronze_telemetry, bronze_errors, bronze_maint, bronze_failures, bronze_machines)
# MAGIC - Source rows vs Bronze rows: telemetry 876,100 / 876,100; errors 3,919 / 3,919; maint 3,286 / 3,286;
# MAGIC   failures 761 / 761; machines 100 / 100 (all PASS)
# MAGIC - Rescued rows: 0 in all 5 tables (every value matched the declared schema)
# MAGIC - bronze_telemetry: numFiles = 2 , sizeInBytes = 26250020 (source CSV was about 80 MB)
# MAGIC - DESCRIBE HISTORY: version 0, operation CREATE OR REPLACE TABLE AS SELECT
# MAGIC - Schema enforcement: appending a row with an extra column was refused (DELTA_METADATA_MISMATCH)
# MAGIC - Rows in bronze_machines after the failed write: 100 (unchanged)

# COMMAND ----------

