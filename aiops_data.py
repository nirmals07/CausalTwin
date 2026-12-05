"""Memory-bounded ingestion for the AIOps Challenge 2020 daily ZIP archives."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import io
import re
import sqlite3
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


DATA_ROOT = Path(__file__).parent / "data" / "aiops2020"
ARCHIVE_DIRNAME = "AIOps挑战赛数据"
FAULT_FILENAME = "故障整理（预赛）.csv"
PLATFORM_DIR = "平台指标"
BUSINESS_DIR = "业务指标"
TRACE_DIR = "调用链指标"
TRACE_FILES = {"trace_csf.csv", "trace_osb.csv", "trace_remote_process.csv",
               "trace_fly_remote.csv", "trace_jdbc.csv", "trace_local.csv"}


@dataclass
class AIOpsData:
    metrics: pd.DataFrame
    faults: pd.DataFrame
    dependencies: pd.DataFrame
    report: dict[str, object]


def normalize_column(name: object) -> str:
    """Normalize a header for internal joins while original headers remain in provenance."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).strip())
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()
    return re.sub(r"_+", "_", text)


def discover_dataset(root: str | Path = DATA_ROOT) -> dict[str, object]:
    root = Path(root)
    archive_dir = root / ARCHIVE_DIRNAME
    archives = sorted(archive_dir.glob("2020_*.zip")) if archive_dir.exists() else []
    faults_path = root / FAULT_FILENAME
    docs = sorted(p for p in root.rglob("*.xlsx") if not p.name.startswith("~$")) if root.exists() else []
    fault_count = None
    if faults_path.exists():
        try:
            fault_count = max(0, sum(1 for _ in faults_path.open("r", encoding="utf-8-sig")) - 1)
        except (OSError, UnicodeError):
            fault_count = None
    return {"available": bool(archives and faults_path.exists()), "root": str(root),
            "archive_dir": str(archive_dir), "days": [p.stem for p in archives],
            "archive_count": len(archives), "fault_file": str(faults_path) if faults_path.exists() else None,
            "fault_rows": fault_count, "documentation_files": [str(p) for p in docs]}


def _normalized_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    originals = {normalize_column(column): str(column) for column in frame.columns}
    out = frame.copy()
    out.columns = [normalize_column(column) for column in frame.columns]
    return out, originals


def load_fault_annotations(root: str | Path = DATA_ROOT) -> pd.DataFrame:
    """Parse fault CSV; start_time is the actual archive-aligned time when supplied."""
    path = Path(root) / FAULT_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Required fault annotations are missing: {path}")
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    frame, _ = _normalized_frame(frame)
    required = {"index", "object", "fault_desrcibtion", "kpi", "name", "container", "log_time", "start_time", "duration"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Fault CSV schema is missing columns: {sorted(required - set(frame.columns))}")
    chosen = frame["start_time"].astype(str).str.strip()
    use_start = chosen.ne("")
    chosen = chosen.where(use_start, frame["log_time"].astype(str).str.strip())
    parsed = pd.to_datetime(chosen, format="mixed", errors="coerce")
    minutes = pd.to_numeric(frame["duration"].str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    frame["fault_id"] = frame["index"].astype(str)
    frame["target_entity"] = frame["name"].astype(str).str.strip()
    frame["related_container"] = frame["container"].astype(str).str.strip().replace("", pd.NA)
    frame["fault_type"] = frame["fault_desrcibtion"].astype(str).str.strip()
    frame["kpi_list"] = frame["kpi"].astype(str).map(lambda s: [part.strip() for part in s.split(";") if part.strip()])
    frame["fault_start"] = parsed
    frame["duration_minutes"] = minutes
    frame["time_source"] = np.where(use_start, "start_time", "log_time")
    frame["day"] = parsed.dt.strftime("%Y_%m_%d")
    return frame


def _category(member: str) -> str | None:
    if f"/{PLATFORM_DIR}/" in member:
        return "platform"
    if f"/{BUSINESS_DIR}/" in member:
        return "business"
    if f"/{TRACE_DIR}/" in member:
        return "trace"
    return None


def _read_chunks(archive: zipfile.ZipFile, member: str, chunksize: int):
    stream = archive.open(member)
    try:
        prefix = stream.read(4096)
        stream.seek(0)
        try:
            prefix.decode("utf-8-sig")
            encoding = "utf-8-sig"
        except UnicodeDecodeError:
            encoding = "gb18030"
        text = io.TextIOWrapper(stream, encoding=encoding, errors="strict", newline="")
        yield from pd.read_csv(text, dtype=str, chunksize=chunksize, keep_default_na=True,
                               na_values=["None", "null", "NULL"], on_bad_lines="error")
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _timestamps(series: pd.Series, milliseconds: bool = True) -> pd.Series:
    numbers = pd.to_numeric(series, errors="coerce")
    result = pd.to_datetime(numbers, unit="ms" if milliseconds else "s", errors="coerce", utc=True)
    # Epoch values correspond to China local archive/fault-clock dates; normalize both to that wall clock.
    return result.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)


def _aggregate_numeric(day: str, window: pd.Series, entity: pd.Series, resource: pd.Series,
                       metric: pd.Series, value: pd.Series, source: str, domain: str,
                       row_count: pd.Series | None = None, mode: str = "mean",
                       weight: pd.Series | None = None, call_type: pd.Series | None = None,
                       itemid: pd.Series | None = None, bomc_id: pd.Series | None = None) -> pd.DataFrame:
    raw = pd.DataFrame({"day": day, "window_start": window, "entity_id": entity.astype("string").str.strip(),
                        "related_entity_id": resource.astype("string").str.strip(),
                        "metric": metric.astype("string").str.strip(), "value": pd.to_numeric(value, errors="coerce")})
    raw["itemid"] = itemid.astype("string").str.strip() if itemid is not None else ""
    raw["bomc_id"] = bomc_id.astype("string").str.strip() if bomc_id is not None else ""
    raw["source"] = source
    raw["domain"] = domain
    raw["aggregation"] = mode
    raw["call_type"] = call_type.astype("string") if call_type is not None else ""
    raw["weight"] = (pd.to_numeric(weight, errors="coerce").fillna(1).clip(lower=0)
                     if weight is not None and mode == "mean" else 1.0)
    raw["row_count"] = row_count if row_count is not None else 1
    raw = raw[raw["window_start"].notna() & raw["entity_id"].notna() & raw["entity_id"].ne("") & raw["metric"].notna()]
    keys = ["day", "window_start", "entity_id", "related_entity_id", "metric", "source", "domain", "aggregation", "call_type", "itemid", "bomc_id"]
    valid = raw[raw["value"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=keys + ["value_sum", "weight_sum", "value_max", "valid_count", "row_count"])
    valid["value_sum"] = valid["value"] * valid["weight"]
    valid["weight_sum"] = valid["weight"]
    valid["valid_count"] = 1
    valid["row_count"] = 1
    result = valid.groupby(keys, observed=True, dropna=False, as_index=False).agg(
        value_sum=("value_sum", "sum"), weight_sum=("weight_sum", "sum"),
        value_max=("value", "max"), valid_count=("valid_count", "sum"), row_count=("row_count", "sum"))
    # Missing numeric values are reported separately in the source counters.
    return result


def _metric_chunk(frame: pd.DataFrame, day: str, member: str, category: str,
                  source_counters: dict[str, dict[str, int]]) -> pd.DataFrame:
    frame, _originals = _normalized_frame(frame)
    key = f"{day}/{Path(member).name}"
    stats = source_counters[key]
    stats["rows_read"] += len(frame)
    source = Path(member).stem
    if category == "platform":
        required = {"timestamp", "value", "name", "cmdb_id"}
        if not required.issubset(frame.columns):
            stats["schema_skipped_rows"] += len(frame)
            return pd.DataFrame()
        ts = _timestamps(frame["timestamp"])
        stats["invalid_timestamps"] += int(ts.isna().sum())
        numeric = pd.to_numeric(frame["value"], errors="coerce")
        stats["missing_values"] += int(frame["value"].isna().sum())
        stats["invalid_numeric_values"] += int((frame["value"].notna() & numeric.isna()).sum())
        stats["missing_entities"] += int(frame["cmdb_id"].isna().sum())
        stats["missing_metric_names"] += int(frame["name"].isna().sum())
        metric = frame["name"].fillna("").astype(str)
        return _aggregate_numeric(day, ts.dt.floor("5min"), frame["cmdb_id"], pd.Series(pd.NA, index=frame.index),
                                  metric, numeric, source, category,
                                  itemid=frame["itemid"] if "itemid" in frame else None,
                                  bomc_id=frame["bomc_id"] if "bomc_id" in frame else None)
    if category == "business":
        required = {"start_time", "service_name"}
        if not required.issubset(frame.columns):
            stats["schema_skipped_rows"] += len(frame)
            return pd.DataFrame()
        ts = _timestamps(frame["start_time"])
        stats["invalid_timestamps"] += int(ts.isna().sum())
        stats["missing_entities"] += int(frame["service_name"].isna().sum())
        candidates = [c for c in ("avg_time", "num", "succee_num", "succee_rate") if c in frame]
        parts = []
        for col in candidates:
            vals = pd.to_numeric(frame[col], errors="coerce")
            stats["missing_values"] += int(frame[col].isna().sum())
            stats["invalid_numeric_values"] += int((frame[col].notna() & vals.isna()).sum())
            mode = "sum" if col in ("num", "succee_num") else "mean"
            weight = pd.to_numeric(frame.get("num", pd.Series(1, index=frame.index)), errors="coerce") if col in ("avg_time", "succee_rate") else None
            parts.append(_aggregate_numeric(day, ts.dt.floor("5min"), frame["service_name"],
                pd.Series(pd.NA, index=frame.index), pd.Series(col, index=frame.index), vals,
                source, category, mode=mode, weight=weight))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return pd.DataFrame()


def _trace_chunk(frame: pd.DataFrame, day: str, member: str,
                 source_counters: dict[str, dict[str, int]], db: sqlite3.Connection) -> pd.DataFrame:
    frame, _originals = _normalized_frame(frame)
    key = f"{day}/{Path(member).name}"
    stats = source_counters[key]
    stats["rows_read"] += len(frame)
    required = {"start_time", "elapsed_time", "success", "trace_id", "id", "pid", "cmdb_id"}
    if not required.issubset(frame.columns):
        stats["schema_skipped_rows"] += len(frame)
        return pd.DataFrame()
    ts = _timestamps(frame["start_time"])
    stats["invalid_timestamps"] += int(ts.isna().sum())
    latency = pd.to_numeric(frame["elapsed_time"], errors="coerce")
    stats["missing_values"] += int(frame["elapsed_time"].isna().sum())
    stats["invalid_numeric_values"] += int((frame["elapsed_time"].notna() & latency.isna()).sum())
    service = frame.get("service_name", pd.Series(index=frame.index, dtype="object"))
    ds_name = frame.get("ds_name", pd.Series(index=frame.index, dtype="object"))
    service = service.fillna("").astype(str).str.strip()
    ds_name = ds_name.fillna("").astype(str).str.strip()
    cmdb = frame["cmdb_id"].fillna("").astype(str).str.strip()
    service = service.mask(service.eq(""), ds_name).mask(lambda s: s.eq(""), cmdb)
    stats["missing_entities"] += int(service.eq("").sum())
    success = frame["success"].astype(str).str.strip().str.lower().map({"true": True, "1": True, "false": False, "0": False})
    call_type = frame.get("call_type", pd.Series("unknown", index=frame.index)).fillna("unknown").astype(str)
    valid = ts.notna() & service.ne("")
    if valid.any():
        trace = pd.DataFrame({"window_start": ts[valid].dt.floor("5min"), "service": service[valid],
                              "resource": cmdb[valid], "call_type": call_type[valid],
                              "latency": latency[valid], "success": success[valid]})
        grouped = trace.groupby(["window_start", "service", "resource", "call_type"], observed=True, dropna=False)
        agg = grouped.agg(call_count=("service", "size"), error_count=("success", lambda s: int((s == False).sum())),
                          known_success=("success", "count"), latency_sum=("latency", "sum"),
                          latency_count=("latency", "count"), latency_max=("latency", "max")).reset_index()
    else:
        agg = pd.DataFrame(columns=["window_start", "service", "resource", "call_type", "call_count", "error_count", "known_success", "latency_sum", "latency_count", "latency_max"])
    # Stage only the parent/span lookup needed to resolve cross-file service edges.
    spans = frame[["trace_id", "id", "pid"]].copy()
    spans["trace_id"] = spans["trace_id"].fillna("").astype(str)
    spans["span_id"] = spans["id"].fillna("").astype(str)
    spans["parent_id"] = spans["pid"].fillna("").astype(str)
    spans["service_id"] = service.astype(str)
    spans["day"] = day
    spans = spans[(spans.trace_id != "") & (spans.span_id != "") & (spans.service_id != "")]
    db.executemany("INSERT OR IGNORE INTO spans(day,trace_id,span_id,parent_id,service_id) VALUES (?,?,?,?,?)",
                   spans[["day", "trace_id", "span_id", "parent_id", "service_id"]].itertuples(index=False, name=None))
    if agg.empty:
        return pd.DataFrame()
    source = Path(member).stem
    result = []
    base = {"day": day, "window_start": agg["window_start"], "entity_id": agg["service"],
            "related_entity_id": agg["resource"], "source": source, "domain": "trace", "call_type": agg["call_type"]}
    specs = [("trace_call_count", agg["call_count"], "sum", None),
             ("trace_error_count", agg["error_count"], "sum", None),
             ("trace_error_rate", agg["error_count"] / agg["known_success"].replace(0, np.nan), "mean", agg["known_success"]),
             ("trace_mean_latency_ms", agg["latency_sum"] / agg["latency_count"].replace(0, np.nan), "mean", agg["latency_count"]),
             ("trace_max_latency_ms", agg["latency_max"], "max", agg["latency_count"])]
    for metric, value, mode, weight in specs:
        result.append(_aggregate_numeric(day, base["window_start"], base["entity_id"], base["related_entity_id"],
                                         pd.Series(metric, index=agg.index), value, source, "trace",
                                         mode=mode, weight=weight, call_type=base["call_type"]))
    return pd.concat(result, ignore_index=True)


def _finish_aggregates(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=["day", "window_start", "entity_id", "related_entity_id", "metric", "source", "domain", "call_type", "itemid", "bomc_id", "value", "valid_count", "row_count"])
    frame = pd.concat(parts, ignore_index=True)
    keys = ["day", "window_start", "entity_id", "related_entity_id", "metric", "source", "domain", "aggregation", "call_type", "itemid", "bomc_id"]
    frame = frame.groupby(keys, observed=True, dropna=False, as_index=False).agg(
        value_sum=("value_sum", "sum"), weight_sum=("weight_sum", "sum"), value_max=("value_max", "max"),
        valid_count=("valid_count", "sum"), row_count=("row_count", "sum"))
    frame["value"] = frame["value_sum"]
    mean = frame["aggregation"].eq("mean")
    frame.loc[mean, "value"] = frame.loc[mean, "value_sum"] / frame.loc[mean, "weight_sum"].replace(0, np.nan)
    maximum = frame["aggregation"].eq("max")
    frame.loc[maximum, "value"] = frame.loc[maximum, "value_max"]
    return frame.drop(columns=["value_sum", "weight_sum", "value_max", "aggregation"])


def _align_faults(metrics: pd.DataFrame, faults: pd.DataFrame, selected_days: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    faults = faults.copy()
    selected = faults[faults["day"].isin(selected_days)].copy()
    matched_ids: set[str] = set()
    matched_targets: set[str] = set()
    matched_containers: set[str] = set()
    invalid_reasons: dict[str, str] = {}
    fault_keys: dict[tuple[str, pd.Timestamp, str], list[tuple[str, str, str, str]]] = defaultdict(list)
    for row in selected.itertuples(index=False):
        fault_id = str(row.fault_id)
        if pd.isna(row.fault_start):
            invalid_reasons[fault_id] = "invalid_timestamp"
            continue
        if pd.isna(row.duration_minutes) or row.duration_minutes <= 0:
            invalid_reasons[fault_id] = "invalid_duration"
            continue
        target_entity = str(row.target_entity).strip()
        if not target_entity:
            invalid_reasons[fault_id] = "missing_target_entity"
            continue
        start = pd.Timestamp(row.fault_start)
        end = start + pd.Timedelta(minutes=float(row.duration_minutes))
        targets = [(target_entity, "target")]
        if pd.notna(row.related_container):
            container = str(row.related_container).strip()
            if container:
                targets.append((container, "container"))
        bucket = start.floor("5min")
        while bucket < end:
            for target, origin in targets:
                fault_keys[(row.day, bucket, target)].append((fault_id, str(row.fault_type), ";".join(row.kpi_list), origin))
            bucket += pd.Timedelta(minutes=5)
    if metrics.empty:
        metrics = metrics.assign(label=pd.Series(dtype="Int64"), fault_ids=pd.Series(dtype="object"))
        selected["matched"] = False
        selected["match_reason"] = [invalid_reasons.get(str(fault_id), "no_telemetry_in_fault_window")
                                     for fault_id in selected["fault_id"]]
        return metrics, selected, {"selected_faults": len(selected), "matched_faults": 0,
                                   "unmatched_faults": len(selected), "labelled_windows": 0,
                                   "unlabelled_windows": 0, "confirmed_healthy_windows": 0,
                                   "unmatched_reasons": selected.loc[~selected["matched"], "match_reason"].value_counts().to_dict()}
    metrics = metrics.copy()
    metrics["label"] = pd.Series(pd.NA, index=metrics.index, dtype="Int64")
    metrics["fault_ids"] = ""
    event_index = pd.MultiIndex.from_tuples(list(fault_keys), names=["day", "window_start", "entity"])
    metric_keys = pd.MultiIndex.from_arrays([metrics["day"], metrics["window_start"], metrics["entity_id"].astype(str)])
    related_keys = pd.MultiIndex.from_arrays([metrics["day"], metrics["window_start"], metrics["related_entity_id"].fillna("").astype(str)])
    matched_mask = metric_keys.isin(event_index) | related_keys.isin(event_index)
    matched_rows = np.flatnonzero(matched_mask)
    metrics.loc[matched_rows, "label"] = 1
    row_fault_ids: dict[int, str] = {}
    for idx in matched_rows:
        keys = [tuple(metric_keys[idx]), tuple(related_keys[idx])]
        matched_info = [info for key in keys for info in fault_keys.get(key, [])]
        ids = list(dict.fromkeys(info[0] for info in matched_info))
        if ids:
            row_fault_ids[idx] = ";".join(ids)
            matched_ids.update(ids)
            for fault_id, _fault_type, _kpis, origin in matched_info:
                (matched_targets if origin == "target" else matched_containers).add(fault_id)
    for idx, ids in row_fault_ids.items():
        metrics.at[idx, "fault_ids"] = ids
    selected["matched"] = selected["fault_id"].isin(matched_ids)
    def reason_for(fault_id: object) -> str:
        key = str(fault_id)
        if key in invalid_reasons:
            return invalid_reasons[key]
        target = key in matched_targets
        container = key in matched_containers
        if target and container:
            return "matched_target_and_container"
        if target:
            return "matched_target_entity"
        if container:
            return "matched_related_container"
        return "no_telemetry_in_fault_window"
    selected["match_reason"] = selected["fault_id"].map(reason_for)
    event_windows = metrics.groupby(["day", "window_start", "entity_id"], dropna=False)["label"].max()
    labelled = int(event_windows.eq(1).sum())
    unlabelled = int(event_windows.isna().sum())
    stats = {"selected_faults": int(len(selected)), "matched_faults": int(selected["matched"].sum()),
             "unmatched_faults": int((~selected["matched"]).sum()), "labelled_windows": labelled,
             "unlabelled_windows": unlabelled, "confirmed_healthy_windows": 0,
             "unmatched_reasons": selected.loc[~selected["matched"], "match_reason"].value_counts().to_dict()}
    return metrics, selected, stats


def load_aiops_days(days: list[str], root: str | Path = DATA_ROOT, chunksize: int = 100_000,
                    include_traces: bool = True) -> AIOpsData:
    """Stream selected daily archives, aggregate to 5-minute windows, and align supported fault labels."""
    root = Path(root)
    inventory = discover_dataset(root)
    if not inventory["available"]:
        raise FileNotFoundError(f"AIOps dataset requires {root / FAULT_FILENAME} and daily ZIPs under {root / ARCHIVE_DIRNAME}")
    available = set(inventory["days"])
    selected_days = sorted(set(days))
    if not selected_days or not set(selected_days).issubset(available):
        raise ValueError(f"Select one or more available dataset days. Available: {', '.join(sorted(available))}")
    if chunksize < 1:
        raise ValueError("chunksize must be positive.")
    all_faults = load_fault_annotations(root)
    counters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    parts: list[pd.DataFrame] = []
    schema_variants: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    with tempfile.TemporaryDirectory(prefix="causaltwin-aiops-") as temp:
        db = sqlite3.connect(str(Path(temp) / "spans.sqlite"))
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE spans(day TEXT, trace_id TEXT, span_id TEXT, parent_id TEXT, service_id TEXT, PRIMARY KEY(day,trace_id,span_id)) WITHOUT ROWID")
        for day in selected_days:
            archive_path = root / ARCHIVE_DIRNAME / f"{day}.zip"
            with zipfile.ZipFile(archive_path) as archive:
                members = [name for name in archive.namelist() if name.lower().endswith(".csv") and _category(name)]
                for member in members:
                    category = _category(member)
                    basename = Path(member).name
                    if category == "trace" and (not include_traces or basename not in TRACE_FILES):
                        continue
                    source_key = f"{day}/{basename}"
                    for chunk in _read_chunks(archive, member, chunksize):
                        normalized, originals = _normalized_frame(chunk)
                        schema_variants[basename].add(tuple(chunk.columns.astype(str)))
                        counters[source_key]["chunks_read"] += 1
                        counters[source_key]["original_columns"] = originals
                        if category == "trace":
                            parts.append(_trace_chunk(chunk, day, member, counters, db))
                        else:
                            parts.append(_metric_chunk(chunk, day, member, category, counters))
                        if counters[source_key]["chunks_read"] % 10 == 0:
                            db.commit()
        db.commit()
        dependency_rows = db.execute("""
            SELECT child.day, parent.service_id AS caller_service, child.service_id AS callee_service,
                   COUNT(*) AS span_calls
            FROM spans child JOIN spans parent
              ON child.day=parent.day AND child.trace_id=parent.trace_id AND child.parent_id=parent.span_id
            WHERE child.parent_id IS NOT NULL AND child.parent_id!='' AND child.service_id!=parent.service_id
            GROUP BY child.day, parent.service_id, child.service_id
        """).fetchall()
        db.close()
    aggregates = _finish_aggregates(parts)
    faults, selected_faults, fault_stats = _align_faults(aggregates, all_faults, set(selected_days))
    source_report = {key: dict(value) for key, value in counters.items()}
    total_rows = sum(stats.get("rows_read", 0) for stats in source_report.values())
    data_quality = {name: int(sum(stats.get(name, 0) for stats in source_report.values()))
                    for name in ("invalid_timestamps", "invalid_numeric_values", "missing_values",
                                 "missing_entities", "schema_skipped_rows")}
    valid_annotations = (all_faults["fault_start"].notna() & all_faults["duration_minutes"].gt(0) &
                         all_faults["target_entity"].astype(str).str.strip().ne("") )
    report = {"days_selected": selected_days, "archives_processed": len(selected_days),
              "rows_processed": int(total_rows), "aggregated_metric_rows": int(len(faults)),
              "source_stats": source_report,
              "data_quality": data_quality,
              "schema_variants": {name: [list(x) for x in variants] for name, variants in schema_variants.items()},
              "faults": fault_stats, "available_fault_records": int(len(all_faults)),
              "annotation_validity": {"total_rows": int(len(all_faults)),
                                      "valid_rows": int(valid_annotations.sum()),
                                      "invalid_timestamp": int(all_faults["fault_start"].isna().sum()),
                                      "invalid_duration": int((~all_faults["duration_minutes"].gt(0)).sum()),
                                      "missing_target_entity": int(all_faults["target_entity"].astype(str).str.strip().eq("").sum())},
              "not_selected_fault_records": int(len(all_faults) - len(selected_faults)),
              "class_balance": {"confirmed_failure_windows": fault_stats["labelled_windows"],
                                "confirmed_healthy_windows": 0,
                                "unlabelled_windows": fault_stats["unlabelled_windows"]},
              "supervised_status": "Not trained: fault annotations identify incidents, but no confirmed healthy windows are supplied; unlabeled windows are not converted to negatives."}
    deps = pd.DataFrame(dependency_rows, columns=["day", "caller_service", "callee_service", "span_calls"])
    return AIOpsData(metrics=faults, faults=selected_faults, dependencies=deps, report=report)

