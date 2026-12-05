"""Streamlit view for observed AIOps Challenge 2020 data; no simulated fallbacks."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from aiops_analysis import (evaluate_fault_localization, lagged_service_relationships,
                           rank_root_cause_evidence, score_temporal_anomalies)
from aiops_data import DATA_ROOT, discover_dataset, load_aiops_days


@st.cache_data(show_spinner=False, max_entries=2)
def _cached_load(days: tuple[str, ...], chunksize: int, include_traces: bool):
    return load_aiops_days(list(days), root=DATA_ROOT, chunksize=chunksize, include_traces=include_traces)


def render_real_dashboard() -> None:
    inventory = discover_dataset(DATA_ROOT)
    st.header("Real AIOps Challenge 2020 data")
    st.caption("Observed telemetry and annotated incidents only. This mode does not run synthetic simulations or apply simulated intervention effects.")
    status_cols = st.columns(4)
    status_cols[0].metric("Dataset", "Available" if inventory["available"] else "Incomplete")
    status_cols[1].metric("Daily archives", inventory["archive_count"])
    status_cols[2].metric("Fault records", inventory["fault_rows"] if inventory["fault_rows"] is not None else "Unavailable")
    status_cols[3].metric("Excel documentation", len(inventory["documentation_files"]))
    st.caption(f"Data root: `{DATA_ROOT}`. Date archives are read directly from ZIP; the files are not extracted.")
    if not inventory["available"]:
        st.error("Dataset inputs are missing. Expected the fault CSV and daily 2020_*.zip files under the AIOps data directory.")
        return

    all_days = inventory["days"]
    default_days = ["2020_04_11"] if "2020_04_11" in all_days else all_days[:1]
    days = st.multiselect("Archive days to process", all_days, default=default_days,
                          help="One archive day contains roughly 10 million rows when traces are included. Start with one day for a bounded run.")
    include_traces = st.checkbox("Include trace service features and dependency extraction", value=True,
                                 help="Uses chunked CSV reading and a temporary SQLite parent-span index; large days can take several minutes.")
    chunksize = st.select_slider("CSV chunk size", options=[25_000, 50_000, 100_000, 200_000], value=100_000)
    if st.button("Process selected real data", type="primary", disabled=not days):
        st.session_state["aiops_processed_days"] = tuple(sorted(days))
        st.session_state["aiops_include_traces"] = include_traces
        st.session_state["aiops_chunksize"] = chunksize
    cached_days = st.session_state.get("aiops_processed_days")
    if not cached_days:
        st.info("Select one or more dates, then process the real archive data. No real-data metrics are shown before processing.")
        return
    if tuple(sorted(days)) != cached_days or include_traces != st.session_state.get("aiops_include_traces") or chunksize != st.session_state.get("aiops_chunksize"):
        st.info("Controls changed. Process the selected dates again to refresh the real-data analysis.")
        return
    try:
        with st.spinner(f"Streaming {len(cached_days)} archive day(s), aggregating five-minute windows, and aligning fault records…"):
            data = _cached_load(cached_days, chunksize, include_traces)
    except Exception as error:
        st.exception(error)
        return

    report = data.report
    window = data.metrics
    faults = data.faults
    st.subheader("Selected dataset coverage")
    if window.empty:
        st.warning("No usable telemetry rows were read for the selected days. Check per-file schema and invalid-row counts below.")
    start, end = (window["window_start"].min(), window["window_start"].max()) if not window.empty else (None, None)
    trace_services = int(window.loc[window["domain"] == "trace", "entity_id"].nunique()) if not window.empty else 0
    coverage = st.columns(5)
    coverage[0].metric("Raw rows processed", f"{report['rows_processed']:,}")
    coverage[1].metric("Aggregated metric records", f"{report['aggregated_metric_rows']:,}")
    coverage[2].metric("Time range", "Unavailable" if start is None else f"{start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M}")
    coverage[3].metric("Observed services / entities", f"{window['entity_id'].nunique():,}" if not window.empty else "0")
    coverage[4].metric("Trace services", f"{trace_services:,}")
    st.caption("Five-minute window values preserve `source`, `domain`, entity identity, metric name, and trace call type. Timestamps are normalized to the dataset's China-local clock.")
    quality = report["data_quality"]
    st.caption(f"Data quality counts (a row may have more than one issue): invalid timestamps {quality['invalid_timestamps']:,}; invalid numeric values {quality['invalid_numeric_values']:,}; missing values {quality['missing_values']:,}; missing entities {quality['missing_entities']:,}; rows skipped for schema mismatch {quality['schema_skipped_rows']:,}.")

    faults_info = report["faults"]
    st.subheader("Annotation coverage and label status")
    label_cols = st.columns(5)
    label_cols[0].metric("Selected fault records", faults_info["selected_faults"])
    label_cols[1].metric("Matched to telemetry", faults_info["matched_faults"])
    label_cols[2].metric("Unmatched records", faults_info["unmatched_faults"])
    label_cols[3].metric("Labelled entity windows", faults_info["labelled_windows"])
    label_cols[4].metric("Confirmed healthy windows", 0)
    annotation_validity = report["annotation_validity"]
    st.caption(f"Fault CSV coverage: {annotation_validity['total_rows']:,} annotation rows, "
               f"{annotation_validity['valid_rows']:,} valid. Matching above covers only the selected archive dates.")
    unmatched_reasons = faults_info.get("unmatched_reasons", {})
    if unmatched_reasons:
        readable_reasons = {
            "invalid_timestamp": "invalid timestamp",
            "invalid_duration": "invalid or non-positive duration",
            "missing_target_entity": "missing target entity",
            "no_telemetry_in_fault_window": "no target/container telemetry in the annotated window",
        }
        explanation = "; ".join(
            f"{count} {readable_reasons.get(reason, reason.replace('_', ' '))}"
            for reason, count in sorted(unmatched_reasons.items()))
        st.caption(f"Unmatched selected annotations: {explanation}.")
    balance = report["class_balance"]
    st.caption(f"Unlabelled entity windows: {balance['unlabelled_windows']:,}. Unlabelled does not mean healthy; only annotation-supported incident windows receive label 1.")
    class_chart = pd.DataFrame({"Window status": ["Annotated failure", "Confirmed healthy", "Unlabelled"],
                                "Count": [balance["confirmed_failure_windows"], 0, balance["unlabelled_windows"]]})
    st.plotly_chart(px.bar(class_chart, x="Window status", y="Count", color="Window status", template="plotly_white",
                           title="Label coverage (unlabelled windows are not negatives)"), width="stretch")
    st.info(report["supervised_status"])
    st.caption("Supervised accuracy, precision, recall, F1, ROC-AUC, and confusion matrix: N/A because the selected dataset slice has no confirmed healthy labels. Unlabelled windows are not used as negatives.")

    st.subheader("Real telemetry anomaly analysis")
    with st.spinner("Calculating prior-window anomaly scores…"):
        metric_anomalies, anomaly_windows = score_temporal_anomalies(window)
        localization = evaluate_fault_localization(faults, anomaly_windows)
        evidence = rank_root_cause_evidence(window, anomaly_windows, faults, data.dependencies,
                                            metric_anomalies=metric_anomalies)
        lagged = lagged_service_relationships(window, data.dependencies)
    st.caption("Simple baseline: per-metric prior-only EWMA z-score (flag at |z| ≥ 3). Stronger unsupervised ranker: root-sum-square anomaly score across metrics for an entity-window (flag at score ≥ 4). Neither detector is a supervised failure classifier.")
    detector_cols = st.columns(4)
    for col, label, key in zip(detector_cols,
        ["Baseline hit@1", "Baseline hit@3", "Multivariate hit@1", "Multivariate hit@3"],
        ["baseline_hit_at_1", "baseline_hit_at_3", "multivariate_hit_at_1", "multivariate_hit_at_3"]):
        value = localization[key]
        col.metric(label, "N/A" if value is None else f"{value:.1%}")
    st.caption(f"Fault-location ranking is evaluated on {localization['matched_events']} matched annotated incidents. Hit@k measures whether the recorded target entity appears among the top k anomalous entities in its annotated window; it is not accuracy or causal proof.")
    st.subheader("Fault-by-fault root-cause evidence")
    if evidence.empty:
        st.info("No matched fault window had usable prior metric history for ranked temporal evidence.")
    else:
        st.dataframe(evidence.head(100), hide_index=True, width="stretch")
        st.caption("The recorded location comes from the fault CSV. Other ranked entities are co-occurring temporal anomalies; candidate relationships are observational and not proven causal effects.")
    st.subheader("Candidate lagged service relationships")
    st.caption("Correlations compare caller and callee trace latency/error series at lags of 0–10 minutes on observed span-parent edges. These are candidate causal relationships, not causal discovery.")
    if lagged.empty:
        st.info("No dependency/lag pairs had enough aligned windows for a correlation estimate.")
    else:
        st.dataframe(lagged.head(50), hide_index=True, width="stretch")

    st.subheader("Inspect an observed metric series")
    if not window.empty:
        entities = sorted(window["entity_id"].dropna().astype(str).unique())
        entity = st.selectbox("Service or resource", entities)
        entity_rows = window[window["entity_id"].astype(str) == entity]
        metric_names = sorted(entity_rows["metric"].dropna().astype(str).unique())
        chosen_metrics = st.multiselect("Metric names", metric_names, default=metric_names[:3])
        subset = entity_rows[entity_rows["metric"].isin(chosen_metrics)]
        if not subset.empty:
            chart = px.line(subset, x="window_start", y="value", color="metric", line_dash="source",
                            hover_data=["day", "domain", "related_entity_id", "call_type", "label"],
                            template="plotly_white", labels={"window_start": "Dataset local time", "value": "Aggregated value"})
            st.plotly_chart(chart, width="stretch")
    st.subheader("Ingestion quality by source file")
    source_stats = pd.DataFrame([{"Archive / source": key, **stats} for key, stats in report["source_stats"].items()])
    if not source_stats.empty:
        st.dataframe(source_stats, hide_index=True, width="stretch")
    st.subheader("Observed trace dependency edges")
    if data.dependencies.empty:
        st.info("No parent/child service edges resolved in the selected trace records.")
    else:
        st.dataframe(data.dependencies.sort_values("span_calls", ascending=False).head(100), hide_index=True, width="stretch")
    st.caption(f"Temporary dependency index resolved {len(data.dependencies):,} caller→callee edges. Processed dates: {', '.join(cached_days)}.")

