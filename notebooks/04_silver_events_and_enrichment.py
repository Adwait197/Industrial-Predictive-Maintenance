# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 04 - Silver Layer: Event Tables, Enrichment and Quality Summary
# MAGIC
# MAGIC **Goal, in three parts:**
# MAGIC 1. Clean the 4 smaller tables (errors, maintenance, failures, machines) the same way we cleaned telemetry
# MAGIC 2. For every hourly reading, work out **hours since each component was last replaced**, and attach the
# MAGIC    machine's model and age
# MAGIC 3. Build one **quality summary** table that proves every row in the project is accounted for
# MAGIC
# MAGIC Analogy for part 2: a car's service book. The odometer alone tells you little. "12,000 km since the last
# MAGIC oil change" tells you a lot. Here, "hours since comp2 was last replaced" turns a plain sensor reading
# MAGIC into something a maintenance engineer can act on.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration

# COMMAND ----------

from functools import reduce
from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG = "workspace"
SCHEMA = "predictive_maintenance"

def t(name: str) -> str:
    return f"{CATALOG}.{SCHEMA}.{name}"

COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]
AUDIT_COLS = ["_rescued_data", "_ingestion_timestamp", "_source_file"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read Bronze and rename to Silver names
# MAGIC
# MAGIC Same naming as `silver_telemetry`: `machine_id`, `event_timestamp`. The category columns also get
# MAGIC clearer names: `errorID` becomes `error_id`, `comp` becomes `component`, `failure` becomes `failed_component`.

# COMMAND ----------

errors_std = spark.table(t("bronze_errors")).select(
    F.col("machineID").alias("machine_id"),
    F.col("datetime").alias("event_timestamp"),
    F.col("errorID").alias("error_id"),
    *AUDIT_COLS)

maint_std = spark.table(t("bronze_maint")).select(
    F.col("machineID").alias("machine_id"),
    F.col("datetime").alias("event_timestamp"),
    F.col("comp").alias("component"),
    *AUDIT_COLS)

failures_std = spark.table(t("bronze_failures")).select(
    F.col("machineID").alias("machine_id"),
    F.col("datetime").alias("event_timestamp"),
    F.col("failure").alias("failed_component"),
    *AUDIT_COLS)

machines_std = spark.table(t("bronze_machines")).select(
    F.col("machineID").alias("machine_id"),
    "model", "age",
    *AUDIT_COLS)

# The list of real machines. Every event must belong to one of these.
known_machines = (machines_std.select("machine_id").where(F.col("machine_id").isNotNull())
                              .distinct().withColumn("_known_machine", F.lit(True)))
print("Known machines:", known_machines.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. One rule function for all 4 tables
# MAGIC
# MAGIC Rules shared by every table:
# MAGIC - `missing_machine_id`: no machine, so the row cannot be used
# MAGIC - `unknown_machine`: the machine id is not in the machines table. This is called a **referential
# MAGIC   integrity** check: every "child" row must point to a real "parent". An error logged against machine 999,
# MAGIC   which does not exist, is a data problem.
# MAGIC - `duplicate_extra_copy`: same row twice, keep the first arrival (same logic as Session 3)
# MAGIC - `unparsed_source_value`: Bronze rescued a value that did not fit the schema
# MAGIC
# MAGIC Plus table-specific rules (passed in as `extra_rules`), such as "error_id must be error1 to error5".
# MAGIC Those allowed values come from what we measured in Session 1, and are written in the data dictionary.
# MAGIC
# MAGIC **`F.broadcast(...)`:** the machines list is tiny (100 rows). Broadcasting copies it to every worker,
# MAGIC so the big table never has to be shuffled for this join. Small table + big table = broadcast join.

# COMMAND ----------

def apply_rules(df, key_cols, extra_rules, check_machine=True):
    copy_window = (Window.partitionBy(*key_cols)
                         .orderBy(F.col("_ingestion_timestamp"), F.col("_source_file")))
    df = df.withColumn("_copy_number", F.row_number().over(copy_window))

    rules = {
        "missing_machine_id":    F.col("machine_id").isNull(),
        "duplicate_extra_copy":  F.col("_copy_number") > 1,
        "unparsed_source_value": F.col("_rescued_data").isNotNull(),
    }
    if check_machine:
        df = df.join(F.broadcast(known_machines), on="machine_id", how="left")
        rules["unknown_machine"] = F.col("machine_id").isNotNull() & F.col("_known_machine").isNull()
    rules.update(extra_rules)

    for name, cond in rules.items():
        df = df.withColumn(f"rule_{name}", F.coalesce(cond, F.lit(True)))

    reasons = F.array(*[F.when(F.col(f"rule_{n}"), F.lit(n)) for n in rules])
    df = (df.withColumn("rejection_reasons", F.filter(reasons, lambda x: x.isNotNull()))
            .withColumn("record_status",
                        F.when(F.size("rejection_reasons") > 0, "REJECTED").otherwise("VALID")))
    helper_cols = [f"rule_{n}" for n in rules] + ["_copy_number"]
    if check_machine:
        helper_cols.append("_known_machine")
    return df, helper_cols

def event_time_rule():
    return {"missing_event_time": F.col("event_timestamp").isNull()}

TABLE_SPECS = {
    "errors": {
        "df": errors_std,
        "key": ["machine_id", "event_timestamp", "error_id"],
        "rules": {**event_time_rule(),
                  "invalid_error_id": ~F.col("error_id").rlike("^error[1-5]$")},
        "check_machine": True,
    },
    "maint": {
        "df": maint_std,
        "key": ["machine_id", "event_timestamp", "component"],
        "rules": {**event_time_rule(),
                  "invalid_component": ~F.col("component").rlike("^comp[1-4]$")},
        "check_machine": True,
    },
    "failures": {
        "df": failures_std,
        "key": ["machine_id", "event_timestamp", "failed_component"],
        "rules": {**event_time_rule(),
                  "invalid_component": ~F.col("failed_component").rlike("^comp[1-4]$")},
        "check_machine": True,
    },
    "machines": {
        "df": machines_std,
        "key": ["machine_id"],
        "rules": {"invalid_model": ~F.col("model").rlike("^model[1-4]$"),
                  "invalid_age":   F.col("age") < 0},
        "check_machine": False,   # this IS the machines table
    },
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Self-test: plant 3 bad error rows and check they are caught
# MAGIC
# MAGIC The new rules here are `unknown_machine` and `invalid_error_id`, so the test targets them.

# COMMAND ----------

test_errors = (
    spark.createDataFrame(
        [
            (1,   "2015-01-03 07:00:00", "error1", "test_a.csv"),   # good
            (999, "2015-01-03 07:00:00", "error1", "test_a.csv"),   # machine 999 does not exist
            (2,   "2015-01-03 07:00:00", "error9", "test_a.csv"),   # error9 is not a real error type
        ],
        "machine_id int, ts_text string, error_id string, _source_file string")
    .withColumn("event_timestamp", F.to_timestamp("ts_text")).drop("ts_text")
    .withColumn("_ingestion_timestamp", F.current_timestamp())
    .withColumn("_rescued_data", F.lit(None).cast("string"))
)

spec = TABLE_SPECS["errors"]
test_checked, _ = apply_rules(test_errors, spec["key"], spec["rules"], spec["check_machine"])
display(test_checked.select("machine_id", "event_timestamp", "error_id", "rejection_reasons", "record_status")
                    .orderBy("machine_id"))

result = {r["machine_id"]: r["rejection_reasons"] for r in test_checked.collect()}
assert result[1] == [] and result[999] == ["unknown_machine"] and result[2] == ["invalid_error_id"], result
print("Self-test PASSED: machine 999 caught as unknown_machine, error9 caught as invalid_error_id")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Run the rules on all 4 tables and write Silver
# MAGIC
# MAGIC Valid rows go to `silver_<table>`. Rejected rows from all 4 tables go into **one** quarantine table,
# MAGIC `silver_events_rejected`. Because the 4 tables have different columns, each rejected row is stored as
# MAGIC a single JSON text column (`record_json`), plus which table it came from and why it was rejected.

# COMMAND ----------

summary_rows = []
rejected_parts = []

for name, spec in TABLE_SPECS.items():
    bronze_rows = spec["df"].count()
    checked, helper_cols = apply_rules(spec["df"], spec["key"], spec["rules"], spec["check_machine"])
    original_cols = spec["df"].columns

    valid = (checked.filter(F.col("record_status") == "VALID")
                    .select(*[c for c in original_cols if c != "_rescued_data"])
                    .withColumn("_silver_processed_timestamp", F.current_timestamp()))

    rejected = (checked.filter(F.col("record_status") == "REJECTED")
                       .select(F.lit(name).alias("source_table"),
                               F.to_json(F.struct(*original_cols)).alias("record_json"),
                               "rejection_reasons",
                               F.current_timestamp().alias("_rejected_timestamp")))

    (valid.write.format("delta").mode("overwrite")
          .option("overwriteSchema", "true").saveAsTable(t(f"silver_{name}")))

    valid_rows = spark.table(t(f"silver_{name}")).count()
    rejected_rows = rejected.count()
    rejected_parts.append(rejected)
    summary_rows.append((name, bronze_rows, valid_rows, rejected_rows))
    status = "PASS" if bronze_rows == valid_rows + rejected_rows else "FAIL"
    print(f"{status}  silver_{name:<9} bronze={bronze_rows:>6,}  valid={valid_rows:>6,}  rejected={rejected_rows}")

all_rejected = reduce(lambda a, b: a.unionByName(b), rejected_parts)
(all_rejected.write.format("delta").mode("overwrite")
             .option("overwriteSchema", "true").saveAsTable(t("silver_events_rejected")))
print("\nRows in silver_events_rejected:", spark.table(t("silver_events_rejected")).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Cross-table check: does every failure have a matching maintenance record?
# MAGIC
# MAGIC When a component fails, it should be replaced, so we expect a maintenance row for the same machine,
# MAGIC same hour and same component. We **measure** this instead of assuming it. Whatever the answer is,
# MAGIC it tells us how the two tables relate, which matters for the KPIs in Gold.

# COMMAND ----------

failures_s = spark.table(t("silver_failures"))
maint_s = spark.table(t("silver_maint"))

matched = failures_s.alias("f").join(
    maint_s.alias("m"),
    (F.col("f.machine_id") == F.col("m.machine_id")) &
    (F.col("f.event_timestamp") == F.col("m.event_timestamp")) &
    (F.col("f.failed_component") == F.col("m.component")),
    "left_semi")

total_failures = failures_s.count()
matched_failures = matched.count()
total_maint = maint_s.count()

print(f"Failures:                              {total_failures:,}")
print(f"Failures with a matching maint record: {matched_failures:,}")
print(f"Maintenance records in total:          {total_maint:,}")
print(f"Maintenance NOT caused by a failure:   {total_maint - matched_failures:,} (planned replacements)")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- The 18 failures with no same-hour replacement, and the NEXT replacement of that component on that machine
# MAGIC WITH unmatched AS (
# MAGIC   SELECT f.*
# MAGIC   FROM workspace.predictive_maintenance.silver_failures f
# MAGIC   LEFT ANTI JOIN workspace.predictive_maintenance.silver_maint m
# MAGIC     ON  f.machine_id       = m.machine_id
# MAGIC     AND f.event_timestamp  = m.event_timestamp
# MAGIC     AND f.failed_component = m.component
# MAGIC )
# MAGIC SELECT u.machine_id,
# MAGIC        u.event_timestamp  AS failure_time,
# MAGIC        u.failed_component,
# MAGIC        MIN(m.event_timestamp) AS next_replacement,
# MAGIC        ROUND((unix_timestamp(MIN(m.event_timestamp)) - unix_timestamp(u.event_timestamp)) / 3600, 1) AS hours_later
# MAGIC FROM unmatched u
# MAGIC LEFT JOIN workspace.predictive_maintenance.silver_maint m
# MAGIC   ON  u.machine_id       = m.machine_id
# MAGIC   AND u.failed_component = m.component
# MAGIC   AND m.event_timestamp  > u.event_timestamp
# MAGIC GROUP BY u.machine_id, u.event_timestamp, u.failed_component
# MAGIC ORDER BY failure_time

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Check 1: at what hour of the day do failures and maintenance records happen?
# MAGIC SELECT 'failures' AS source, hour(event_timestamp) AS hour_of_day, COUNT(*) AS records
# MAGIC FROM workspace.predictive_maintenance.silver_failures
# MAGIC GROUP BY hour(event_timestamp)
# MAGIC UNION ALL
# MAGIC SELECT 'maint', hour(event_timestamp), COUNT(*)
# MAGIC FROM workspace.predictive_maintenance.silver_maint
# MAGIC GROUP BY hour(event_timestamp)
# MAGIC ORDER BY source, hour_of_day
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Check 2: for those 18, was the component replaced just BEFORE the failure instead?
# MAGIC SELECT f.machine_id, f.event_timestamp AS failure_time, f.failed_component,
# MAGIC        MAX(m.event_timestamp) AS previous_replacement,
# MAGIC        ROUND((unix_timestamp(f.event_timestamp) - unix_timestamp(MAX(m.event_timestamp))) / 3600, 1) AS hours_before
# MAGIC FROM workspace.predictive_maintenance.silver_failures f
# MAGIC LEFT JOIN workspace.predictive_maintenance.silver_maint m
# MAGIC   ON  f.machine_id = m.machine_id
# MAGIC   AND f.failed_component = m.component
# MAGIC   AND m.event_timestamp < f.event_timestamp
# MAGIC WHERE f.event_timestamp = '2015-01-02 03:00:00'
# MAGIC GROUP BY f.machine_id, f.event_timestamp, f.failed_component
# MAGIC ORDER BY hours_before

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Hours since each component was last replaced
# MAGIC
# MAGIC **The idea in plain words:** put every telemetry reading and every maintenance record for a machine on
# MAGIC one timeline, in time order. Walk along the timeline. Every time you pass a comp2 replacement, write
# MAGIC down its time. At each telemetry reading, look at the most recent comp2 time you wrote down.
# MAGIC
# MAGIC **How the code does it:**
# MAGIC 1. `unionByName`: stack telemetry rows and maintenance rows into one table (the timeline)
# MAGIC 2. `F.last(..., ignorenulls=True)` over a window from the start of time up to the current row:
# MAGIC    "the most recent non-empty value so far". This is the "write it down and carry it forward" step.
# MAGIC 3. Keep only the telemetry rows again
# MAGIC
# MAGIC If a replacement happens in the **same hour** as a reading, the replacement is placed first, so that
# MAGIC reading shows 0 hours (freshly replaced). Maintenance records from 2014 are included, which is why they matter.

# COMMAND ----------

telemetry = spark.table(t("silver_telemetry"))

tele_rows = telemetry.withColumn("_is_maint", F.lit(0))
for c in COMPONENTS:
    tele_rows = tele_rows.withColumn(f"_replaced_{c}", F.lit(None).cast("timestamp"))

maint_rows = maint_s.select(
    "machine_id", "event_timestamp",
    F.lit(1).alias("_is_maint"),
    *[F.when(F.col("component") == c, F.col("event_timestamp")).alias(f"_replaced_{c}") for c in COMPONENTS])

timeline = tele_rows.unionByName(maint_rows, allowMissingColumns=True)

carry_forward = (Window.partitionBy("machine_id")
                       .orderBy(F.col("event_timestamp"), F.desc("_is_maint"))
                       .rowsBetween(Window.unboundedPreceding, Window.currentRow))

for c in COMPONENTS:
    timeline = timeline.withColumn(f"last_{c}_replacement",
                                   F.last(f"_replaced_{c}", ignorenulls=True).over(carry_forward))

enriched = timeline.filter(F.col("_is_maint") == 0)
for c in COMPONENTS:
    enriched = enriched.withColumn(
        f"hours_since_{c}_replacement",
        (F.unix_timestamp("event_timestamp") - F.unix_timestamp(f"last_{c}_replacement")) / 3600.0)

enriched = enriched.drop("_is_maint", *[f"_replaced_{c}" for c in COMPONENTS])

# Attach model and age (small table, so broadcast join)
machines_s = spark.table(t("silver_machines")).select("machine_id", "model", "age")
enriched = enriched.join(F.broadcast(machines_s), on="machine_id", how="left")

(enriched.write.format("delta").mode("overwrite")
         .option("overwriteSchema", "true").saveAsTable(t("silver_telemetry_enriched")))

enriched_rows = spark.table(t("silver_telemetry_enriched")).count()
print(f"silver_telemetry rows:          {telemetry.count():,}")
print(f"silver_telemetry_enriched rows: {enriched_rows:,}")
assert enriched_rows == telemetry.count(), "Row count changed during enrichment"
print("PASS: enrichment added columns without adding or losing rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Check the new columns make sense

# COMMAND ----------

# MAGIC %sql
# MAGIC -- No negative hours (a replacement can never be in the future), and how many readings have no earlier replacement
# MAGIC SELECT
# MAGIC   MIN(hours_since_comp1_replacement) AS min_c1, MAX(hours_since_comp1_replacement) AS max_c1,
# MAGIC   SUM(CASE WHEN hours_since_comp1_replacement IS NULL THEN 1 ELSE 0 END) AS null_c1,
# MAGIC   MIN(hours_since_comp2_replacement) AS min_c2, MAX(hours_since_comp2_replacement) AS max_c2,
# MAGIC   SUM(CASE WHEN hours_since_comp2_replacement IS NULL THEN 1 ELSE 0 END) AS null_c2,
# MAGIC   MIN(hours_since_comp3_replacement) AS min_c3, MAX(hours_since_comp3_replacement) AS max_c3,
# MAGIC   SUM(CASE WHEN hours_since_comp3_replacement IS NULL THEN 1 ELSE 0 END) AS null_c3,
# MAGIC   MIN(hours_since_comp4_replacement) AS min_c4, MAX(hours_since_comp4_replacement) AS max_c4,
# MAGIC   SUM(CASE WHEN hours_since_comp4_replacement IS NULL THEN 1 ELSE 0 END) AS null_c4,
# MAGIC   SUM(CASE WHEN model IS NULL THEN 1 ELSE 0 END) AS missing_model
# MAGIC FROM workspace.predictive_maintenance.silver_telemetry_enriched

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Watch the counter reset: machine 1, the hours around each comp-replacement in 2015
# MAGIC SELECT event_timestamp, last_comp1_replacement, hours_since_comp1_replacement,
# MAGIC        last_comp2_replacement, hours_since_comp2_replacement
# MAGIC FROM workspace.predictive_maintenance.silver_telemetry_enriched
# MAGIC WHERE machine_id = 1
# MAGIC   AND (hours_since_comp1_replacement BETWEEN 0 AND 2 OR hours_since_comp2_replacement BETWEEN 0 AND 2)
# MAGIC ORDER BY event_timestamp
# MAGIC LIMIT 12

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Project-wide quality summary
# MAGIC
# MAGIC One small table answering "is every row accounted for?" for every Silver table. This is what
# MAGIC a data engineer shows when someone asks "how do you know your pipeline is complete?"

# COMMAND ----------

tele_bronze = spark.table(t("bronze_telemetry")).count()
tele_valid = spark.table(t("silver_telemetry")).count()
tele_rejected = spark.table(t("silver_telemetry_rejected")).count()

all_rows = [("telemetry", tele_bronze, tele_valid, tele_rejected)] + summary_rows

quality_df = (spark.createDataFrame(all_rows, "table_name string, bronze_rows long, valid_rows long, rejected_rows long")
              .withColumn("reconciled", F.col("bronze_rows") == F.col("valid_rows") + F.col("rejected_rows"))
              .withColumn("rejection_rate_pct", F.round(F.col("rejected_rows") / F.col("bronze_rows") * 100, 4))
              .withColumn("failures_with_maint_match", F.when(F.col("table_name") == "failures", F.lit(matched_failures)))
              .withColumn("measured_at", F.current_timestamp()))

(quality_df.write.format("delta").mode("overwrite")
           .option("overwriteSchema", "true").saveAsTable(t("silver_quality_summary")))

display(spark.table(t("silver_quality_summary")))
assert quality_df.filter(~F.col("reconciled")).count() == 0, "A table failed reconciliation"
print("PASS: all 5 tables reconcile (Bronze = Valid + Rejected)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 4 Findings (measured)
# MAGIC
# MAGIC - Self-test: machine 999 caught as unknown_machine; error9 caught as invalid_error_id (PASS)
# MAGIC - Bronze / Valid / Rejected: errors 3,919 / 3,919 / 0; maint 3,286 / 3,286 / 0;
# MAGIC   failures 761 / 761 / 0; machines 100 / 100 / 0
# MAGIC - Rows in silver_events_rejected: 0
# MAGIC - Failures with a same-hour matching replacement: 743 of 761
# MAGIC - The other 18: all stamped 2015-01-02 03:00; every other failure and all 3,286 maint records are at 06:00;
# MAGIC   previous replacement of that component was 117 to 2,997 hours earlier, so not a mis-logged replacement.
# MAGIC   Retained (no rule broken); reported separately as a known limitation
# MAGIC - Planned (non-failure) replacements: 2,543
# MAGIC - silver_telemetry_enriched: 876,100 rows (= silver_telemetry, PASS), enrichment cell 10s
# MAGIC - Hours since replacement (min / max / nulls): comp1 0 / 11,807 / 0; comp2 0 / 8,375 / 0;
# MAGIC   comp3 0 / 8,903 / 0; comp4 0 / 9,479 / 0; missing model: 0
# MAGIC - Zero nulls because 2014 maintenance records give every component a starting point
# MAGIC - Quality summary: all 5 tables reconciled

# COMMAND ----------

