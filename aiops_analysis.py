"""Unsupervised temporal anomaly scoring and evidence-led AIOps root-cause candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd


def score_temporal_anomalies(metrics: pd.DataFrame, ewm_span: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score one value per metric/entity/window against its past, then combine by entity/window."""
    if metrics.empty:
        return metrics.copy(), pd.DataFrame(columns=["day", "window_start", "entity_id", "baseline_score", "multivariate_score", "anomalous_metric_count"])
    group_cols = ["day", "entity_id", "source", "metric", "call_type"]
    # The ingester preserves provenance such as called resource, item ID and BOMC ID.
    # Those can yield several rows for one service metric in the same five-minute bucket.
    # Average them to one service-level observation before shifting/ewm so simultaneous
    # records cannot leak into one another's past or overweight a metric in RSS scoring.
    keys = group_cols + ["window_start"]
    aggregations = {"value": ("value", "mean")}
    if "domain" in metrics:
        aggregations["domain"] = ("domain", "first")
    if "label" in metrics:
        aggregations["label"] = ("label", "max")
    frame = (metrics.groupby(keys, observed=True, dropna=False, as_index=False)
             .agg(**aggregations)
             .sort_values(["day", "entity_id", "source", "metric", "call_type", "window_start"]))
    groups = frame.groupby(group_cols, observed=True, dropna=False)["value"]
    prior_mean = groups.transform(lambda series: series.shift(1).ewm(span=ewm_span, min_periods=3, adjust=False).mean())
    prior_std = groups.transform(lambda series: series.shift(1).ewm(span=ewm_span, min_periods=3, adjust=False).std(bias=False))
    scale_floor = prior_mean.abs().fillna(0) * 1e-6 + 1e-6
    frame["baseline_mean"] = prior_mean
    frame["baseline_std"] = prior_std
    frame["anomaly_z"] = ((frame["value"] - prior_mean) / prior_std.clip(lower=scale_floor)).clip(-25, 25)
    frame["baseline_anomaly"] = frame["anomaly_z"].abs() >= 3.0
    scored = frame[frame["anomaly_z"].notna()].copy()
    if scored.empty:
        return frame, pd.DataFrame(columns=["day", "window_start", "entity_id", "baseline_score", "multivariate_score", "anomalous_metric_count"])
    scored["abs_z"] = scored["anomaly_z"].abs()
    window_keys = ["day", "window_start", "entity_id"]
    windows = scored.groupby(window_keys, observed=True, dropna=False).agg(
        baseline_score=("abs_z", "max"),
        multivariate_score=("anomaly_z", lambda values: float(np.sqrt(np.square(values).sum()))),
        anomalous_metric_count=("baseline_anomaly", "sum"),
        metric_count=("metric", "size"),
    ).reset_index()
    windows["multivariate_anomaly"] = windows["multivariate_score"] >= 4.0
    windows["baseline_anomaly"] = windows["baseline_score"] >= 3.0
    return frame, windows


def evaluate_fault_localization(faults: pd.DataFrame, anomaly_windows: pd.DataFrame) -> dict[str, object]:
    """Rank unique entities over each complete annotated interval using anomaly scores only."""
    matched = faults[faults["matched"]].copy() if "matched" in faults else faults.iloc[0:0].copy()
    # Duplicate annotation rows with the same incident ID must not increase evaluation weight.
    matched = matched.drop_duplicates("fault_id") if "fault_id" in matched else matched
    if matched.empty:
        return {"matched_events": 0, "baseline_hit_at_1": None,
                "baseline_hit_at_3": None, "multivariate_hit_at_1": None,
                "multivariate_hit_at_3": None, "event_ranks": []}
    records = []
    for fault in matched.itertuples(index=False):
        if (pd.isna(fault.fault_start) or pd.isna(fault.duration_minutes) or
                float(fault.duration_minutes) <= 0):
            for score in ("baseline_score", "multivariate_score"):
                records.append({"fault_id": str(fault.fault_id), "fault_type": str(fault.fault_type),
                                "day": str(fault.day), "window_start": pd.NaT,
                                "target_entity": str(fault.target_entity), "detector": score,
                                "target_rank": None, "candidate_entities": []})
            continue
        start = pd.Timestamp(fault.fault_start)
        end = start + pd.Timedelta(minutes=float(fault.duration_minutes))
        buckets = pd.date_range(start.floor("5min"), end - pd.Timedelta(microseconds=1), freq="5min")
        current = anomaly_windows[(anomaly_windows["day"] == fault.day) &
                                  anomaly_windows["window_start"].isin(buckets)]
        target = str(fault.target_entity).strip()
        for score in ("baseline_score", "multivariate_score"):
            if current.empty:
                ranked = current
            else:
                # One entity appears once per event, with its strongest score across all
                # five-minute buckets touched by the annotated duration.
                ranked = current.assign(entity_id=current["entity_id"].astype(str)).groupby(
                    "entity_id", as_index=False, sort=False)[score].max()
                ranked = ranked.dropna(subset=[score]).sort_values(
                    [score, "entity_id"], ascending=[False, True], kind="mergesort")
            entities = ranked["entity_id"].astype(str).tolist() if not ranked.empty else []
            rank = entities.index(target) + 1 if target in entities else None
            records.append({"fault_id": str(fault.fault_id), "fault_type": str(fault.fault_type),
                            "day": str(fault.day), "window_start": buckets[0] if len(buckets) else pd.NaT,
                            "target_entity": target, "detector": score, "target_rank": rank,
                            "candidate_entities": entities[:5]})
    details = pd.DataFrame(records)
    events = details.drop_duplicates(["fault_id", "detector"])
    n = int(matched["fault_id"].nunique()) if "fault_id" in matched else int(len(matched))
    def hit(detector: str, k: int) -> float | None:
        subset = events[events["detector"] == detector]
        return float(subset["target_rank"].map(lambda x: x is not None and x <= k).sum() / n) if n and not subset.empty else None
    return {"matched_events": n,
            "baseline_hit_at_1": hit("baseline_score", 1),
            "baseline_hit_at_3": hit("baseline_score", 3),
            "multivariate_hit_at_1": hit("multivariate_score", 1),
            "multivariate_hit_at_3": hit("multivariate_score", 3),
            "event_ranks": details.to_dict("records")}


def rank_root_cause_evidence(metrics: pd.DataFrame, anomaly_windows: pd.DataFrame,
                             faults: pd.DataFrame, dependencies: pd.DataFrame,
                             limit_per_fault: int = 8,
                             metric_anomalies: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return anomaly-correlation evidence around each recorded fault; never assert causality."""
    columns = ["fault_id", "fault_type", "fault_window", "recorded_location", "candidate_entity",
               "candidate_metric", "source", "value", "prior_mean", "anomaly_z", "evidence_type"]
    if metrics.empty or faults.empty or anomaly_windows.empty:
        return pd.DataFrame(columns=columns)
    anomalies = metric_anomalies if metric_anomalies is not None else score_temporal_anomalies(metrics)[0]
    matched = faults[faults["matched"]]
    result = []
    for fault in matched.itertuples(index=False):
        if pd.isna(fault.fault_start):
            continue
        start = pd.Timestamp(fault.fault_start)
        end = start + pd.Timedelta(minutes=float(fault.duration_minutes))
        buckets = pd.date_range(start.floor("5min"), end - pd.Timedelta(microseconds=1), freq="5min")
        target_ids = [str(fault.target_entity)]
        if pd.notna(fault.related_container):
            target_ids.append(str(fault.related_container))
        for bucket in buckets:
            at_time = anomalies[(anomalies["day"] == fault.day) & (anomalies["window_start"] == bucket)].copy()
            if at_time.empty:
                continue
            # Explain a recorded fault location with its highest prior-only metric anomalies.
            direct = at_time[at_time["entity_id"].astype(str).isin(target_ids)].sort_values("anomaly_z", key=lambda s: s.abs(), ascending=False)
            for row in direct.head(limit_per_fault).itertuples(index=False):
                evidence_type = ("Recorded target with prior-only temporal anomaly evidence"
                                 if pd.notna(row.anomaly_z) else "Recorded target; insufficient prior windows for an anomaly baseline")
                result.append({"fault_id": str(fault.fault_id), "fault_type": str(fault.fault_type),
                               "fault_window": bucket, "recorded_location": str(fault.target_entity),
                               "candidate_entity": str(row.entity_id), "candidate_metric": str(row.metric),
                               "source": str(row.source), "value": float(row.value),
                               "prior_mean": None if pd.isna(row.baseline_mean) else float(row.baseline_mean),
                               "anomaly_z": None if pd.isna(row.anomaly_z) else float(row.anomaly_z),
                               "evidence_type": evidence_type})
            # Rank other entities by co-occurring multivariate anomaly; observational only.
            event_score = anomaly_windows[(anomaly_windows["day"] == fault.day) & (anomaly_windows["window_start"] == bucket)]
            event_score = event_score[~event_score["entity_id"].astype(str).isin(target_ids)].sort_values("multivariate_score", ascending=False)
            for candidate in event_score.head(3).itertuples(index=False):
                detail = at_time[at_time["entity_id"].astype(str) == str(candidate.entity_id)].sort_values("anomaly_z", key=lambda s: s.abs(), ascending=False)
                if detail.empty:
                    continue
                row = detail.iloc[0]
                related_edges = dependencies[(dependencies["day"] == fault.day) & ((dependencies["caller_service"] == candidate.entity_id) |
                                              (dependencies["callee_service"] == candidate.entity_id))] if not dependencies.empty else dependencies
                edge_text = f"; trace dependency edges: {len(related_edges)}" if not related_edges.empty else ""
                result.append({"fault_id": str(fault.fault_id), "fault_type": str(fault.fault_type),
                               "fault_window": bucket, "recorded_location": str(fault.target_entity),
                               "candidate_entity": str(candidate.entity_id), "candidate_metric": str(row["metric"]),
                               "source": str(row["source"]), "value": float(row["value"]),
                               "prior_mean": None if pd.isna(row["baseline_mean"]) else float(row["baseline_mean"]),
                               "anomaly_z": None if pd.isna(row["anomaly_z"]) else float(row["anomaly_z"]),
                               "evidence_type": f"Co-occurring anomaly (candidate relationship, not causal){edge_text}"})
    frame = pd.DataFrame(result, columns=columns)
    if frame.empty:
        return frame
    return frame.sort_values(["fault_id", "anomaly_z"], key=lambda s: s.abs() if s.name == "anomaly_z" else s,
                             ascending=[True, False]).reset_index(drop=True)


def lagged_service_relationships(metrics: pd.DataFrame, dependencies: pd.DataFrame,
                                 max_lag_windows: int = 2, minimum_pairs: int = 8) -> pd.DataFrame:
    """Estimate lagged trace-service latency correlations on observed call edges only."""
    columns = ["day", "caller_service", "callee_service", "metric", "lag_minutes", "correlation", "paired_windows"]
    if metrics.empty or dependencies.empty:
        return pd.DataFrame(columns=columns)
    trace = metrics[(metrics["domain"] == "trace") & (metrics["metric"].isin(["trace_mean_latency_ms", "trace_error_rate"]))]
    trace = trace.groupby(["day", "window_start", "entity_id", "metric"], as_index=False, observed=True)["value"].mean()
    series_by_key = {
        (str(day), str(entity), str(metric)): group.set_index("window_start")["value"].sort_index()
        for (day, entity, metric), group in trace.groupby(["day", "entity_id", "metric"], observed=True)
    }
    result = []
    for edge in dependencies.itertuples(index=False):
        for metric in ("trace_mean_latency_ms", "trace_error_rate"):
            caller = series_by_key.get((str(edge.day), str(edge.caller_service), metric))
            callee = series_by_key.get((str(edge.day), str(edge.callee_service), metric))
            if caller is None or callee is None:
                continue
            for lag in range(max_lag_windows + 1):
                shifted = caller.copy()
                shifted.index = shifted.index + pd.Timedelta(minutes=5 * lag)
                pairs = pd.concat([shifted.rename("caller"), callee.rename("callee")], axis=1, join="inner").dropna()
                if len(pairs) < minimum_pairs:
                    continue
                corr = pairs["caller"].corr(pairs["callee"])
                if pd.notna(corr):
                    result.append({"day": edge.day, "caller_service": edge.caller_service,
                                   "callee_service": edge.callee_service, "metric": metric,
                                   "lag_minutes": 5 * lag, "correlation": float(corr),
                                   "paired_windows": int(len(pairs))})
    if not result:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(result, columns=columns).sort_values("correlation", key=lambda s: s.abs(), ascending=False)

