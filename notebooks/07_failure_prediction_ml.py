# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Industrial Predictive Maintenance Data Platform
# MAGIC ## 07 - Predicting Failures: a Small, Honest ML Model
# MAGIC
# MAGIC **The question:** every morning at 06:00, for every machine, *will it fail in the next 24 hours?*
# MAGIC
# MAGIC **The rules we follow so the result can be trusted:**
# MAGIC 1. **No peeking at the future (no leakage).** Every feature uses only data available at 06:00 that morning.
# MAGIC    Session 5 compared failures with each machine's *yearly* average; that is fine for analysis but would be
# MAGIC    cheating in a model, because the yearly average includes months that have not happened yet.
# MAGIC 2. **Test on months the model has never seen.** Train on January to August, test on September to December.
# MAGIC    A random split would let the model learn from November and be tested on October, which is not how
# MAGIC    it would be used in real life.
# MAGIC 3. **Beat a simple baseline.** If the model is not better than the simple error rule from Session 5, it is not
# MAGIC    worth having. We report both.
# MAGIC 4. **Honest metrics.** Failures are rare (around 2% of machine-days), so "accuracy" is useless: a model that
# MAGIC    always says "no failure" would be 98% accurate and catch nothing. We use **precision** and **recall**.
# MAGIC
# MAGIC **Precision** = of the machines we warned about, how many really failed? (Low precision = many false alarms.)
# MAGIC **Recall** = of the machines that really failed, how many did we warn about? (Low recall = missed failures.)
# MAGIC
# MAGIC The data engineering (features) is done in Spark SQL. The model itself is trained with scikit-learn on a
# MAGIC small table (one row per machine per day), which is the right tool at this size.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup

# COMMAND ----------

import sklearn
print("scikit-learn version:", sklearn.__version__)

spark.sql("USE CATALOG workspace")
spark.sql("USE SCHEMA predictive_maintenance")
CAT = "workspace.predictive_maintenance"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Build the feature table (Spark SQL)
# MAGIC
# MAGIC **One row = one machine at 06:00 on one day** (the "decision time").
# MAGIC
# MAGIC | Feature group | What it is | Why (from Session 5) |
# MAGIC |---|---|---|
# MAGIC | `*_drift` | sensor average over the last 24 h **minus** its average over the 7 days before that | Q3: each component's failure shows as a slow drift in one sensor. Comparing with the *previous week* (not the whole year) uses only the past |
# MAGIC | `*_std_24h` | how much each sensor wobbled in the last 24 h | instability |
# MAGIC | `errors_24h`, `error1_24h` ... `error5_24h` | errors logged in the last 24 h | Q2 and Q4: errors were the strongest warning sign |
# MAGIC | `hours_since_compN_replacement` | running hours since each part was last replaced | wear |
# MAGIC | `model`, `age` | machine type and age | Q5: reliability differs by model |
# MAGIC
# MAGIC **Label** `fails_next_24h` = 1 if any failure is recorded after 06:00 today and up to 06:00 tomorrow.
# MAGIC
# MAGIC Decision days start on 9 January, so every row has a full 7-day history behind it.
# MAGIC **Split:** train = up to 30 Aug, test = from 1 Sep. 31 Aug is left out as a one-day **gap**, because its
# MAGIC label looks into 1 Sep, which belongs to the test period.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE workspace.predictive_maintenance.ml_failure_features AS
# MAGIC WITH hourly AS (
# MAGIC   SELECT machine_id, event_timestamp, model, age,
# MAGIC          volt_mean_24h, rotate_mean_24h, pressure_mean_24h, vibration_mean_24h,
# MAGIC          volt_std_24h,  rotate_std_24h,  pressure_std_24h,  vibration_std_24h,
# MAGIC          hours_since_comp1_replacement, hours_since_comp2_replacement,
# MAGIC          hours_since_comp3_replacement, hours_since_comp4_replacement,
# MAGIC          AVG(volt)      OVER w7 AS volt_mean_prev7d,
# MAGIC          AVG(rotate)    OVER w7 AS rotate_mean_prev7d,
# MAGIC          AVG(pressure)  OVER w7 AS pressure_mean_prev7d,
# MAGIC          AVG(vibration) OVER w7 AS vibration_mean_prev7d
# MAGIC   FROM workspace.predictive_maintenance.silver_telemetry_enriched
# MAGIC   WINDOW w7 AS (PARTITION BY machine_id ORDER BY unix_timestamp(event_timestamp)
# MAGIC                 RANGE BETWEEN 691200 PRECEDING AND 86400 PRECEDING)   -- from 8 days ago to 1 day ago
# MAGIC ),
# MAGIC decision AS (
# MAGIC   SELECT * FROM hourly
# MAGIC   WHERE hour(event_timestamp) = 6
# MAGIC     AND event_timestamp BETWEEN '2015-01-09 06:00:00' AND '2015-12-31 06:00:00'
# MAGIC ),
# MAGIC errs AS (
# MAGIC   SELECT d.machine_id, d.event_timestamp,
# MAGIC          COUNT(e.error_id) AS errors_24h,
# MAGIC          SUM(CASE WHEN e.error_id = 'error1' THEN 1 ELSE 0 END) AS error1_24h,
# MAGIC          SUM(CASE WHEN e.error_id = 'error2' THEN 1 ELSE 0 END) AS error2_24h,
# MAGIC          SUM(CASE WHEN e.error_id = 'error3' THEN 1 ELSE 0 END) AS error3_24h,
# MAGIC          SUM(CASE WHEN e.error_id = 'error4' THEN 1 ELSE 0 END) AS error4_24h,
# MAGIC          SUM(CASE WHEN e.error_id = 'error5' THEN 1 ELSE 0 END) AS error5_24h
# MAGIC   FROM decision d
# MAGIC   LEFT JOIN workspace.predictive_maintenance.silver_errors e
# MAGIC     ON  e.machine_id = d.machine_id
# MAGIC     AND e.event_timestamp >  d.event_timestamp - INTERVAL 24 HOURS
# MAGIC     AND e.event_timestamp <= d.event_timestamp
# MAGIC   GROUP BY d.machine_id, d.event_timestamp
# MAGIC ),
# MAGIC label AS (
# MAGIC   SELECT d.machine_id, d.event_timestamp,
# MAGIC          MAX(CASE WHEN f.machine_id IS NOT NULL THEN 1 ELSE 0 END) AS fails_next_24h
# MAGIC   FROM decision d
# MAGIC   LEFT JOIN workspace.predictive_maintenance.silver_failures f
# MAGIC     ON  f.machine_id = d.machine_id
# MAGIC     AND f.event_timestamp >  d.event_timestamp
# MAGIC     AND f.event_timestamp <= d.event_timestamp + INTERVAL 24 HOURS
# MAGIC   GROUP BY d.machine_id, d.event_timestamp
# MAGIC )
# MAGIC SELECT d.machine_id,
# MAGIC        d.event_timestamp          AS decision_time,
# MAGIC        to_date(d.event_timestamp) AS decision_date,
# MAGIC        d.model, d.age,
# MAGIC        d.volt_mean_24h      - d.volt_mean_prev7d      AS volt_drift,
# MAGIC        d.rotate_mean_24h    - d.rotate_mean_prev7d    AS rotate_drift,
# MAGIC        d.pressure_mean_24h  - d.pressure_mean_prev7d  AS pressure_drift,
# MAGIC        d.vibration_mean_24h - d.vibration_mean_prev7d AS vibration_drift,
# MAGIC        d.volt_std_24h, d.rotate_std_24h, d.pressure_std_24h, d.vibration_std_24h,
# MAGIC        d.hours_since_comp1_replacement, d.hours_since_comp2_replacement,
# MAGIC        d.hours_since_comp3_replacement, d.hours_since_comp4_replacement,
# MAGIC        e.errors_24h, e.error1_24h, e.error2_24h, e.error3_24h, e.error4_24h, e.error5_24h,
# MAGIC        l.fails_next_24h,
# MAGIC        CASE WHEN to_date(d.event_timestamp) <= '2015-08-30' THEN 'train'
# MAGIC             WHEN to_date(d.event_timestamp) >= '2015-09-01' THEN 'test'
# MAGIC             ELSE 'gap' END AS split
# MAGIC FROM decision d
# MAGIC JOIN errs  e USING (machine_id, event_timestamp)
# MAGIC JOIN label l USING (machine_id, event_timestamp)

# COMMAND ----------

# MAGIC %sql
# MAGIC -- How big is each split, and how rare are failures in each?
# MAGIC SELECT split,
# MAGIC        COUNT(*) AS machine_days,
# MAGIC        SUM(fails_next_24h) AS failure_days,
# MAGIC        ROUND(AVG(fails_next_24h) * 100, 2) AS pct_failure_days
# MAGIC FROM workspace.predictive_maintenance.ml_failure_features
# MAGIC GROUP BY split
# MAGIC ORDER BY split

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Move the small feature table into pandas
# MAGIC
# MAGIC About 36,000 rows fits easily in memory, so we hand it to scikit-learn. On billions of rows you would
# MAGIC keep training in Spark instead; here that would be slower, not faster.

# COMMAND ----------

import pandas as pd
import numpy as np

pdf = spark.table(f"{CAT}.ml_failure_features").toPandas()
pdf = pd.get_dummies(pdf, columns=["model"], prefix="model", dtype=int)

FEATURES = [c for c in pdf.columns if c not in
            ("machine_id", "decision_time", "decision_date", "fails_next_24h", "split")]

train = pdf[pdf["split"] == "train"]
test  = pdf[pdf["split"] == "test"]
X_train, y_train = train[FEATURES], train["fails_next_24h"]
X_test,  y_test  = test[FEATURES],  test["fails_next_24h"]

assert not pdf[FEATURES].isnull().any().any(), "Features contain nulls"
print(f"{len(FEATURES)} features")
print(f"Train: {len(train):,} rows, {int(y_train.sum())} failure days")
print(f"Test:  {len(test):,} rows, {int(y_test.sum())} failure days")
print("Features:", FEATURES)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Three contenders, all scored on the same unseen test months
# MAGIC
# MAGIC 1. **Rule (baseline):** the Session 5 v2 Alert rule, applied to the last 24 h: any error5, or 2+ errors.
# MAGIC    No training at all.
# MAGIC 2. **Logistic regression:** a simple, explainable model. It adds up weighted features.
# MAGIC 3. **Random forest:** many small decision trees voting. Handles "if this AND that" patterns.
# MAGIC
# MAGIC `class_weight="balanced"` tells the models that a missed failure matters more than a normal day,
# MAGIC because failures are so rare. `random_state=42` makes the result the same every run.
# MAGIC
# MAGIC **PR-AUC** (average precision) summarises precision and recall across all thresholds in one number.
# MAGIC For comparison: a model that guesses randomly scores about the failure rate (~0.02).

# COMMAND ----------

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix

def score(name, y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 3),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 3),
        "pr_auc":    round(average_precision_score(y_true, y_prob), 3) if y_prob is not None else None,
        "true_alerts (tp)": int(tp), "false_alarms (fp)": int(fp),
        "missed_failures (fn)": int(fn), "quiet_normal_days (tn)": int(tn),
    }

results = []

# 1. Rule baseline
rule_pred = ((X_test["error5_24h"] >= 1) | (X_test["errors_24h"] >= 2)).astype(int)
results.append(score("Rule: error5 or 2+ errors", y_test, rule_pred))

# 2. Logistic regression
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
logreg.fit(X_train, y_train)
lr_prob = logreg.predict_proba(X_test)[:, 1]
results.append(score("Logistic regression", y_test, (lr_prob >= 0.5).astype(int), lr_prob))

# 3. Random forest
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_prob = rf.predict_proba(X_test)[:, 1]
results.append(score("Random forest", y_test, (rf_prob >= 0.5).astype(int), rf_prob))

results_df = pd.DataFrame(results)
display(results_df)

# COMMAND ----------

# Ablation: train the same random forest on one feature group at a time
groups = {
    "errors only":                   [c for c in FEATURES if c.startswith("error")],
    "sensor drift only":             [c for c in FEATURES if c.endswith("_drift")],
    "sensor std only":               [c for c in FEATURES if c.endswith("_std_24h")],
    "hours since replacement + model/age":
                                     [c for c in FEATURES if c.startswith("hours_since") or c.startswith("model_") or c == "age"],
    "all features":                  FEATURES,
}

rows = []
for name, cols in groups.items():
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1).fit(X_train[cols], y_train)
    p = m.predict_proba(X_test[cols])[:, 1]
    r = score(f"RF: {name}", y_test, (p >= 0.5).astype(int), p)
    r["n_features"] = len(cols)
    rows.append(r)

display(pd.DataFrame(rows))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. What did the random forest rely on?
# MAGIC
# MAGIC **Feature importance** = how much each feature helped the trees split failures from normal days.
# MAGIC If the model is sensible, it should lean on the same signals Session 5 found by hand:
# MAGIC errors (especially error5) and the sensor drifts.

# COMMAND ----------

importance = (pd.DataFrame({"feature": FEATURES, "importance": rf.feature_importances_})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True))
importance["importance"] = importance["importance"].round(4)
display(importance.head(15))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Save the test-period predictions as a Gold table (for the dashboard)
# MAGIC
# MAGIC One row per machine per day in Sep to Dec: the model's risk score, whether it would raise an alert,
# MAGIC and what actually happened. The dashboard in Session 8 reads this table.

# COMMAND ----------

pred_pdf = test[["machine_id", "decision_date", "errors_24h", "error5_24h", "fails_next_24h"]].copy()
pred_pdf["risk_score"] = np.round(rf_prob, 4)
pred_pdf["predicted_alert"] = (rf_prob >= 0.5).astype(int)
pred_pdf["model_name"] = "random_forest_v1"

(spark.createDataFrame(pred_pdf)
      .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable(f"{CAT}.gold_failure_risk_predictions"))

print("Rows written:", spark.table(f"{CAT}.gold_failure_risk_predictions").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Record the run in MLflow (optional, but standard practice)
# MAGIC
# MAGIC MLflow is Databricks' lab notebook for experiments: it stores which settings produced which scores,
# MAGIC so results can be compared and reproduced later. If this cell errors on Free Edition, skip it; nothing
# MAGIC else depends on it.

# COMMAND ----------

try:
    import mlflow
    for row, name in zip(results[1:], ["logistic_regression", "random_forest"]):
        with mlflow.start_run(run_name=name):
            mlflow.log_param("train_period", "2015-01-09 to 2015-08-30")
            mlflow.log_param("test_period", "2015-09-01 to 2015-12-31")
            mlflow.log_param("n_features", len(FEATURES))
            for k in ("precision", "recall", "f1", "pr_auc"):
                mlflow.log_metric(k, float(row[k]))
    print("Logged 2 runs to MLflow. Open 'Experiments' in the left sidebar to see them.")
except Exception as e:
    print("MLflow logging skipped:", str(e)[:200])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Session 7 Findings (measured)
# MAGIC
# MAGIC - Feature table (one row per machine per day at 06:00, 23 features, no future data):
# MAGIC   train 23,400 rows / 458 failure days (1.96%); gap 100 / 1; test 12,200 / 225 (1.84%)
# MAGIC - Test period Sep to Dec 2015 (never seen in training):
# MAGIC   Rule (error5 or 2+ errors): precision 0.624, recall 0.671, F1 0.647 (151 caught, 91 false alarms, 74 missed)
# MAGIC   Logistic regression: precision 0.578, recall 1.000, F1 0.733, PR-AUC 0.822 (164 false alarms)
# MAGIC   Random forest: precision 0.978, recall 1.000, F1 0.989, PR-AUC 0.999 (225 of 225 caught, 5 false alarms)
# MAGIC - Ablation (random forest on one feature group, PR-AUC): errors only 0.671; hours since replacement + model/age 0.374;
# MAGIC   sensor drift only 0.288; sensor std only 0.019 (= chance, base rate 0.018); all features 0.999.
# MAGIC   No single group is near-perfect, which is evidence against leakage; the power comes from combining
# MAGIC   "something is wrong" (errors) with "which part" (drift) and "how worn" (hours since replacement)
# MAGIC - Top features: errors_24h (0.448), hours_since_comp2_replacement, error3/1/5 counts, volt_drift, other hours_since and drifts
# MAGIC - gold_failure_risk_predictions: 12,200 rows; MLflow: 2 runs logged
# MAGIC - Limitation: the dataset is simulated with clean precursor patterns, so near-perfect scores are not expected on real plant data

# COMMAND ----------

