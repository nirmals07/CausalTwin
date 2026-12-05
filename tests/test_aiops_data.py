import csv
import zipfile

import pandas as pd

from aiops_data import _align_faults, load_aiops_days, load_fault_annotations, normalize_column
from aiops_analysis import (evaluate_fault_localization, lagged_service_relationships,
                            rank_root_cause_evidence, score_temporal_anomalies)


DAY = "2020_04_11"
BASE_MS = 1586534400000


def _csv_bytes(header, rows):
    import io
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def make_dataset(root):
    archive_dir = root / "AIOps挑战赛数据"
    archive_dir.mkdir(parents=True)
    with (root / "故障整理（预赛）.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "object", "fault_desrcibtion", "kpi", "name", "container",
                         "log_time", "log_block", "block", "start_time", "duration"])
        writer.writerow(["1", "docker", "CPU fault", "cpu_used", "docker_001", "container_001",
                         "2020/4/11 0:05", "", "", "", "5min"])
    archive = archive_dir / f"{DAY}.zip"
    platform_header = ["itemid", "name", "bomc_id", "timestamp", "value", "cmdb_id"]
    business_header = ["serviceName", "startTime", "avg_time", "num", "succee_num", "succee_rate"]
    trace_header = ["callType", "startTime", "elapsedTime", "success", "traceId", "id", "pid", "cmdb_id", "serviceName"]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{DAY}/平台指标/dcos_docker.csv", _csv_bytes(platform_header, [
            ["1", "cpu_used", "x", BASE_MS, "10", "docker_001"],
            ["1", "cpu_used", "x", BASE_MS + 300_000, "20", "docker_001"],
            ["1", "cpu_used", "x", BASE_MS + 600_000, "", "docker_001"],
            ["1", "cpu_used", "x", "bad timestamp", "30", "docker_001"],
        ]))
        z.writestr(f"{DAY}/业务指标/esb.csv", _csv_bytes(business_header, [
            ["service-a", BASE_MS + 300_000, "15", "5", "4", "0.8"]]))
        z.writestr(f"{DAY}/调用链指标/trace_osb.csv", _csv_bytes(trace_header, [
            ["OSB", BASE_MS + 300_000, "8", "True", "trace-1", "parent", "None", "os_021", "service-parent"]]))
        z.writestr(f"{DAY}/调用链指标/trace_csf.csv", _csv_bytes(trace_header, [
            ["CSF", BASE_MS + 301_000, "15", "False", "trace-1", "child", "parent", "os_021", "service-child"]]))
    return root


def test_real_ingestion_streams_zip_and_aligns_fault_to_five_minute_window(tmp_path):
    root = make_dataset(tmp_path / "data")
    result = load_aiops_days([DAY], root=root, chunksize=2)
    assert result.report["archives_processed"] == 1
    assert result.report["rows_processed"] == 7
    assert result.report["data_quality"]["invalid_timestamps"] == 1
    assert result.report["data_quality"]["missing_values"] == 1
    assert result.report["faults"]["selected_faults"] == 1
    assert result.report["faults"]["matched_faults"] == 1
    assert result.faults.iloc[0].match_reason == "matched_target_entity"
    assert result.report["annotation_validity"]["valid_rows"] == 1
    fault_rows = result.metrics[result.metrics["label"].eq(1)]
    assert set(fault_rows["entity_id"]) == {"docker_001"}
    assert fault_rows["window_start"].iloc[0] == pd.Timestamp("2020-04-11 00:05")
    assert result.metrics["label"].isna().any()
    assert result.report["class_balance"]["confirmed_healthy_windows"] == 0
    assert result.report["supervised_status"].startswith("Not trained")
    assert result.dependencies.iloc[0]["caller_service"] == "service-parent"
    assert result.dependencies.iloc[0]["callee_service"] == "service-child"


def test_fault_parser_prefers_actual_start_time_and_retains_log_time(tmp_path):
    root = make_dataset(tmp_path / "data")
    faults = load_fault_annotations(root)
    assert len(faults) == 1
    assert faults.iloc[0].time_source == "log_time"
    assert faults.iloc[0].fault_start == pd.Timestamp("2020-04-11 00:05")
    assert normalize_column("serviceName") == "service_name"


def test_fault_matching_reports_telemetry_gaps_separately_from_invalid_annotations(tmp_path):
    root = make_dataset(tmp_path / "data")
    faults = load_fault_annotations(root)
    _metrics, selected, stats = _align_faults(pd.DataFrame(), faults, {DAY})
    assert not bool(selected.iloc[0].matched)
    assert selected.iloc[0].match_reason == "no_telemetry_in_fault_window"
    assert stats["unmatched_reasons"] == {"no_telemetry_in_fault_window": 1}


def test_anomaly_scores_use_prior_windows_and_root_cause_evidence_is_explicit():
    times = pd.date_range("2020-04-11", periods=6, freq="5min")
    metrics = pd.DataFrame({
        "day": [DAY] * 6, "window_start": times, "entity_id": ["docker_001"] * 6,
        "related_entity_id": [pd.NA] * 6, "metric": ["cpu_used"] * 6,
        "source": ["dcos_docker"] * 6, "domain": ["platform"] * 6,
        "call_type": [""] * 6, "value": [10, 10, 10, 10, 10, 50],
        "label": pd.Series([pd.NA] * 5 + [1], dtype="Int64"),
    })
    repeated = metrics.iloc[[2]].copy()
    repeated["related_entity_id"] = "another-provenance-key"
    metrics = pd.concat([metrics, repeated], ignore_index=True)
    anomalies, windows = score_temporal_anomalies(metrics)
    assert len(anomalies) == 6  # Same-window provenance rows are one temporal observation.
    assert not anomalies.duplicated(["day", "window_start", "entity_id", "source", "metric", "call_type"]).any()
    assert anomalies.iloc[-1].anomaly_z > 3
    assert windows.iloc[-1].baseline_anomaly
    faults = pd.DataFrame([{"fault_id": "1", "fault_type": "CPU fault", "fault_start": times[-1],
                            "duration_minutes": 5, "day": DAY, "target_entity": "docker_001",
                            "related_container": "container_001", "matched": True}])
    ranked = rank_root_cause_evidence(metrics, windows, faults, pd.DataFrame())
    assert not ranked.empty
    assert "not causal" not in ranked.iloc[0].evidence_type.lower()
    assert evaluate_fault_localization(faults, windows)["matched_events"] == 1


def test_invalid_day_selection_is_rejected(tmp_path):
    root = make_dataset(tmp_path / "data")
    try:
        load_aiops_days(["2020_04_12"], root=root)
    except ValueError as error:
        assert "available" in str(error).lower()
    else:
        raise AssertionError("unavailable archive day should fail")


def test_lagged_service_relationships_are_candidate_correlations():
    times = pd.date_range("2020-04-11", periods=14, freq="5min")
    parent_values = list(range(14))
    child_values = [0] + parent_values[:-1]
    frame = pd.DataFrame([
        {"day": DAY, "window_start": timestamp, "entity_id": service,
         "metric": "trace_mean_latency_ms", "domain": "trace", "value": value}
        for service, values in (("caller", parent_values), ("callee", child_values))
        for timestamp, value in zip(times, values)
    ])
    edges = pd.DataFrame([{"day": DAY, "caller_service": "caller", "callee_service": "callee", "span_calls": 13}])
    ranked = lagged_service_relationships(frame, edges, max_lag_windows=1, minimum_pairs=8)
    assert not ranked.empty
    best = ranked.sort_values("correlation", key=lambda values: values.abs(), ascending=False).iloc[0]
    assert best.lag_minutes == 5
    assert best.correlation > .99


def test_fault_localization_aggregates_full_interval_and_deduplicates_entities_and_incidents():
    start = pd.Timestamp("2020-04-11 00:09")
    faults = pd.DataFrame([
        {"fault_id": "event-1", "fault_type": "CPU fault", "fault_start": start,
         "duration_minutes": 5, "day": DAY, "target_entity": "docker_001", "matched": True},
        # A repeated annotation row must not add another denominator count.
        {"fault_id": "event-1", "fault_type": "CPU fault", "fault_start": start,
         "duration_minutes": 5, "day": DAY, "target_entity": "docker_001", "matched": True},
    ])
    windows = pd.DataFrame([
        {"day": DAY, "window_start": pd.Timestamp("2020-04-11 00:05"), "entity_id": "docker_001",
         "baseline_score": 1.0, "multivariate_score": 2.0},
        {"day": DAY, "window_start": pd.Timestamp("2020-04-11 00:05"), "entity_id": "peer",
         "baseline_score": 10.0, "multivariate_score": 20.0},
        {"day": DAY, "window_start": pd.Timestamp("2020-04-11 00:10"), "entity_id": "docker_001",
         "baseline_score": 11.0, "multivariate_score": 21.0},
        {"day": DAY, "window_start": pd.Timestamp("2020-04-11 00:10"), "entity_id": "peer",
         "baseline_score": 3.0, "multivariate_score": 4.0},
    ])
    result = evaluate_fault_localization(faults, windows)
    assert result["matched_events"] == 1
    assert result["baseline_hit_at_1"] == 1.0
    assert result["multivariate_hit_at_1"] == 1.0
    assert len(result["event_ranks"]) == 2
    assert all(len(row["candidate_entities"]) == len(set(row["candidate_entities"]))
               for row in result["event_ranks"])
