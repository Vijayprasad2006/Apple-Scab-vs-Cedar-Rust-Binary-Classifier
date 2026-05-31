from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path("runs/apple_scab_vs_cedar_rust")


st.set_page_config(page_title="Apple Leaf Disease Classifier", layout="wide")
st.title("Apple Scab vs Cedar Apple Rust")

comparison_path = ROOT / "comparison.csv"
if comparison_path.exists():
    comparison = pd.read_csv(comparison_path)
    st.subheader("Accuracy Gap")
    st.dataframe(comparison, use_container_width=True)
    gap_plot = ROOT / "accuracy_gap.png"
    if gap_plot.exists():
        st.image(str(gap_plot))
else:
    st.info("Run training and comparison first to populate this dashboard.")

run_dirs = sorted(path for path in ROOT.iterdir() if path.is_dir()) if ROOT.exists() else []

for run_dir in run_dirs:
    st.divider()
    st.header(run_dir.name)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = pd.read_json(metrics_path, typ="series")
        columns = st.columns(4)
        for idx, key in enumerate(["accuracy", "macro_f1", "macro_precision", "macro_recall"]):
            if key in metrics:
                columns[idx].metric(key.replace("_", " ").title(), f"{float(metrics[key]):.3f}")

    image_cols = st.columns(3)
    for col, filename in zip(image_cols, ["training_curves.png", "test_confusion_matrix.png", "test_roc_curves.png"]):
        path = run_dir / filename
        if path.exists():
            col.image(str(path), caption=filename)

    report_path = run_dir / "test_classification_report.csv"
    if report_path.exists():
        st.dataframe(pd.read_csv(report_path), use_container_width=True)
