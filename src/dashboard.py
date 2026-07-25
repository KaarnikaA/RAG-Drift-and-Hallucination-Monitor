"""
Streamlit dashboard: pick any two logged batches from metrics.db,
compare context_recall (and other metrics if populated), view
per-question breakdown and drift verdict.

Usage:
    streamlit run dashboard.py
"""
import sqlite3
import pandas as pd
import streamlit as st

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

from config import METRICS_DB_PATH

st.set_page_config(page_title="RAG Drift Monitor", layout="wide")


@st.cache_data
def get_batch_labels():
    conn = sqlite3.connect(METRICS_DB_PATH)
    labels = pd.read_sql_query(
        "SELECT DISTINCT batch_label FROM query_metrics ORDER BY batch_label", conn
    )["batch_label"].tolist()
    conn.close()
    return labels


@st.cache_data
def load_batch(label: str) -> pd.DataFrame:
    conn = sqlite3.connect(METRICS_DB_PATH)
    df = pd.read_sql_query(
        """SELECT question, answer, faithfulness, answer_relevancy,
                  context_precision, context_recall, timestamp
           FROM query_metrics WHERE batch_label = ?""",
        conn, params=(label,)
    )
    conn.close()
    return df


def run_drift_check(baseline_df: pd.DataFrame, current_df: pd.DataFrame, metric: str):
    data_def = DataDefinition(numerical_columns=[metric])
    reference = Dataset.from_pandas(baseline_df[[metric]].dropna(), data_definition=data_def)
    current = Dataset.from_pandas(current_df[[metric]].dropna(), data_definition=data_def)
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=reference, current_data=current)
    return result


st.title("RAG Drift Monitor — JPMorgan Chase 10-K")
st.caption("Compares RAGAS metrics across baseline vs drift-corpus batches to detect retrieval/answer degradation.")

labels = get_batch_labels()
if len(labels) < 2:
    st.warning("Need at least 2 logged batches to compare. Run run_batch.py for baseline and drift first.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    baseline_label = st.selectbox("Baseline batch", labels, index=0)
with col2:
    drift_label = st.selectbox("Drift/comparison batch", labels,
                                index=min(1, len(labels) - 1))

baseline_df = load_batch(baseline_label)
drift_df = load_batch(drift_label)

st.divider()

metrics_available = [m for m in
                      ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
                      if baseline_df[m].notna().any() or drift_df[m].notna().any()]

if not metrics_available:
    st.error("No populated metric columns found in either batch.")
    st.stop()

st.subheader("Metric summary")
summary_rows = []
for m in metrics_available:
    summary_rows.append({
        "metric": m,
        f"{baseline_label} (mean)": baseline_df[m].mean(),
        f"{drift_label} (mean)": drift_df[m].mean(),
        "delta": drift_df[m].mean() - baseline_df[m].mean(),
    })
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

st.divider()

st.subheader("Drift detection (Evidently)")
metric_choice = st.selectbox("Metric to test for drift", metrics_available,
                              index=metrics_available.index("context_recall")
                              if "context_recall" in metrics_available else 0)

if st.button("Run drift check"):
    with st.spinner("Running Evidently drift test..."):
        result = run_drift_check(baseline_df, drift_df, metric_choice)
        result_dict = result.dict()
    st.success("Drift check complete — see report below.")
    st.components.v1.html(result.get_html(), height=600, scrolling=True)

st.divider()

st.subheader("Per-question breakdown")
merged = baseline_df[["question"] + metrics_available].merge(
    drift_df[["question"] + metrics_available],
    on="question", suffixes=(f"_{baseline_label}", f"_{drift_label}")
)
st.dataframe(merged, use_container_width=True)

with st.expander("Raw baseline batch"):
    st.dataframe(baseline_df, use_container_width=True)
with st.expander("Raw drift batch"):
    st.dataframe(drift_df, use_container_width=True)