"""
Loads two batches from metrics.db by label and runs Evidently's
data drift detection on the context_recall column (the only metric
currently reliable with the local llama3.2:3b judge — faithfulness
and answer_relevancy are deferred until a stronger judge model is
swapped in).

Usage:
    python detect_drift.py --baseline baseline_llama3.2-3b_v2 --drift drift_llama3.2-3b_v2
"""
import argparse
import sqlite3
import pandas as pd

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

from config import METRICS_DB_PATH


def load_batch(conn, label: str) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT question, context_recall FROM query_metrics WHERE batch_label = ?",
        conn, params=(label,)
    )
    if df.empty:
        raise ValueError(f"No rows found for batch_label='{label}'")
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Compare two batches for drift")
    parser.add_argument("--baseline", required=True, help="batch_label for baseline")
    parser.add_argument("--drift", required=True, help="batch_label for drift batch")
    parser.add_argument("--out", default="../logs/drift_report.html",
                         help="Output HTML report path")
    return parser.parse_args()


def main():
    args = parse_args()
    conn = sqlite3.connect(METRICS_DB_PATH)

    baseline_df = load_batch(conn, args.baseline)
    drift_df = load_batch(conn, args.drift)
    conn.close()

    print(f"Baseline: {len(baseline_df)} rows, mean context_recall={baseline_df['context_recall'].mean():.3f}")
    print(f"Drift:    {len(drift_df)} rows, mean context_recall={drift_df['context_recall'].mean():.3f}")

    # evidently 0.7.x wraps dataframes in Dataset objects with an explicit
    # DataDefinition describing which columns are numerical.
    data_def = DataDefinition(numerical_columns=["context_recall"])

    reference = Dataset.from_pandas(baseline_df[["context_recall"]], data_definition=data_def)
    current = Dataset.from_pandas(drift_df[["context_recall"]], data_definition=data_def)

    report = Report([DataDriftPreset()])
    my_eval = report.run(reference_data=reference, current_data=current)
    my_eval.save_html(args.out)
    print(f"\nDrift report saved to {args.out}")

    # Quick console summary
    result_dict = my_eval.dict()
    print("\nSummary (raw dict keys):", list(result_dict.keys()))


if __name__ == "__main__":
    main()