"""Ground-truth causal graph, evidence-based root causes, and separate predictive ML."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def build_ground_truth_graph() -> nx.DiGraph:
    """Return the simulator's assumed graph, not a graph learned from observations."""
    graph = nx.DiGraph()
    edges = [("incoming_traffic", "cpu_utilization"), ("incoming_traffic", "database_connections"),
             ("incoming_traffic", "queue_length"), ("incoming_traffic", "memory_utilization"),
             ("cpu_utilization", "api_latency"), ("database_connections", "database_latency"),
             ("database_latency", "api_latency"), ("queue_length", "api_latency"),
             ("queue_length", "memory_utilization"), ("api_latency", "error_rate"),
             ("cpu_utilization", "error_rate"), ("database_latency", "error_rate"),
             ("queue_length", "error_rate"), ("error_rate", "failure"), ("api_latency", "failure"),
             ("cpu_utilization", "failure"), ("database_latency", "failure")]
    graph.add_edges_from(edges)
    return graph


EXPLANATIONS = {
    "incoming_traffic": "Traffic is unusually high; it increases work sent to CPU, database connections, and the queue.",
    "cpu_utilization": "CPU is near saturation, leaving little processing headroom and adding API delay and errors.",
    "database_connections": "Database connection demand is unusually high, contributing to elevated database latency.",
    "database_latency": "Database response time is elevated; it directly adds API latency and raises error risk.",
    "queue_length": "The work queue is backed up, which delays requests and increases memory pressure and errors.",
    "memory_utilization": "Memory pressure is high and can destabilize request handling; it is a downstream symptom in this simulator.",
    "api_latency": "End-to-end API latency is high, directly breaching the simulator's failure threshold.",
    "error_rate": "The observed error rate crosses the simulator's failure threshold.",
}


def identify_root_causes(data: pd.DataFrame, graph: nx.DiGraph | None = None) -> list[dict[str, str]]:
    """Rank anomalous upstream variables in failing periods using the assumed graph."""
    graph = graph or build_ground_truth_graph()
    failed = data[data["failure"] == 1]
    if failed.empty:
        return [{"cause": "No failure observed",
                 "explanation": f"None of the {len(data)} simulated intervals crossed the simulator's failure rule; the selected run is healthy."}]
    indicators = {"incoming_traffic": ("incoming_traffic", 125), "cpu_utilization": ("cpu_utilization", 78),
                  "database_connections": ("database_connections", 90), "database_latency": ("database_latency", 75),
                  "queue_length": ("queue_length", 90), "memory_utilization": ("memory_utilization", 82),
                  "api_latency": ("api_latency", 180), "error_rate": ("error_rate", .08)}
    candidates = []
    for node, (column, threshold) in indicators.items():
        value = float(failed[column].mean())
        if value >= threshold:
            upstream = len(nx.ancestors(graph, node))
            score = (value / threshold - 1) + upstream * .04
            candidates.append((score, node, value))
    candidates.sort(reverse=True)
    if not candidates:
        return [{"cause": "Failure threshold breach",
                 "explanation": (f"{len(failed)} of {len(data)} intervals were marked failed, but no measured contributor "
                                 "crossed the root-cause ranking thresholds. Treat this result as an unexplained simulated incident."),
                 "evidence": f"Mean API latency during failures: {failed['api_latency'].mean():.1f} ms; "
                            f"mean error rate: {failed['error_rate'].mean() * 100:.2f}%"}]
    results = []
    for _, node, value in candidates[:4]:
        if node == "error_rate":
            evidence = f"Failure-window mean {value * 100:.2f}%"
        elif node in ("cpu_utilization", "memory_utilization"):
            evidence = f"Failure-window mean {value:.1f}%"
        elif node in ("database_latency", "api_latency"):
            evidence = f"Failure-window mean {value:.1f} ms"
        else:
            evidence = f"Failure-window mean {value:.1f}"
        results.append({"cause": node, "explanation": f"{EXPLANATIONS[node]} Mean during failures: {evidence.split('mean ', 1)[-1]}.",
                        "evidence": evidence})
    return results


class NumpyLogisticRegression:
    """Small standardized binary logistic regression implemented with NumPy."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 1200, l2: float = 0.01):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyLogisticRegression":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if x.ndim != 2 or len(x) != len(y) or len(y) == 0:
            raise ValueError("x must be a non-empty 2D array aligned with y.")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("Features must be finite and labels must be binary 0/1.")
        if np.unique(y).size < 2:
            raise ValueError("Training requires examples from both classes.")
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        z = (x - self.mean_) / self.scale_
        weights = np.zeros(z.shape[1], dtype=float)
        bias = 0.0
        for _ in range(self.epochs):
            probabilities = self._sigmoid(z @ weights + bias)
            error = probabilities - y
            weights -= self.learning_rate * (z.T @ error / len(y) + self.l2 * weights)
            bias -= self.learning_rate * float(error.mean())
        self.coef_ = weights
        self.intercept_ = bias
        return self

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        values = np.clip(values, -35, 35)
        return 1.0 / (1.0 + np.exp(-values))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise ValueError("Fit the classifier before predicting.")
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.coef_) or not np.isfinite(x).all():
            raise ValueError("Prediction features must be finite and match the training feature count.")
        positive = self._sigmoid(((x - self.mean_) / self.scale_) @ self.coef_ + self.intercept_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= threshold).astype(int)


def _group_train_test_indices(groups: np.ndarray, labels: np.ndarray, seed: int,
                              test_fraction: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Hold out complete run groups; prefer both classes in each partition when possible."""
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    if len(groups) != len(labels):
        raise ValueError("groups and labels must have the same length.")
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return np.array([], dtype=int), np.array([], dtype=int)
    rng = np.random.default_rng(seed)
    n_test_groups = min(max(int(round(len(unique_groups) * test_fraction)), 1), len(unique_groups) - 1)
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    candidates = []
    for _ in range(256):
        order = rng.permutation(unique_groups)
        test_groups = order[:n_test_groups]
        train_groups = order[n_test_groups:]
        train = np.concatenate([group_indices[group] for group in train_groups])
        test = np.concatenate([group_indices[group] for group in test_groups])
        candidates.append((train, test))
        if np.unique(labels[train]).size == 2 and np.unique(labels[test]).size == 2:
            return train, test
    # If a class is confined to one run, retain it in training and allow a one-class test.
    for train, test in candidates:
        if len(test) and np.unique(labels[train]).size == 2:
            return train, test
    return np.array([], dtype=int), np.array([], dtype=int)


def _binary_metrics(labels: np.ndarray, probabilities: np.ndarray, predictions: np.ndarray) -> dict[str, float | None]:
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    accuracy = float((tp + tn) / max(len(labels), 1))
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    auc = None
    positives, negatives = probabilities[labels == 1], probabilities[labels == 0]
    if len(positives) and len(negatives):
        # Mann–Whitney form of ROC AUC with average ranks for ties.
        scores = np.concatenate((positives, negatives))
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=float)
        sorted_scores = scores[order]
        i = 0
        while i < len(scores):
            j = i + 1
            while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
                j += 1
            ranks[order[i:j]] = (i + 1 + j) / 2
            i = j
        auc = float((ranks[:len(positives)].sum() - len(positives) * (len(positives) + 1) / 2) /
                    (len(positives) * len(negatives)))
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "roc_auc": auc, "confusion_matrix": [[tn, fp], [fn, tp]]}


def train_failure_predictor(data: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    """Fit NumPy logistic regression and evaluate on unseen simulation seed groups."""
    features = ["incoming_traffic", "cpu_utilization", "database_connections", "database_latency",
                "queue_length", "memory_utilization", "api_latency", "error_rate"]
    if "failure" not in data or not set(features).issubset(data.columns):
        raise ValueError("Telemetry must include failure labels and all predictor features.")
    group_column = "seed" if "seed" in data.columns else "run_id" if "run_id" in data.columns else None
    if group_column is None:
        return {"model": None, "metrics": None,
                "message": "Prediction evaluation requires a seed or run_id column to hold out complete simulation runs."}
    x = data[features].to_numpy(dtype=float)
    raw_y = data["failure"].to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(raw_y.astype(float)).all() or not np.isin(raw_y, [0, 1]).all():
        raise ValueError("Telemetry features must be finite and failure labels must be binary 0/1.")
    y = raw_y.astype(int)
    if np.unique(y).size < 2:
        return {"model": None, "metrics": None,
                "message": "Predictor needs both failing and healthy examples; use a more stressful scenario."}
    if data[group_column].isna().any():
        raise ValueError(f"{group_column} values must not be missing.")
    groups = data[group_column].to_numpy()
    train_idx, test_idx = _group_train_test_indices(groups, y, seed)
    if len(train_idx) == 0 or len(test_idx) == 0 or np.unique(y[train_idx]).size < 2:
        return {"model": None, "metrics": None,
                "message": "Not enough distinct simulation runs to create a held-out split with both classes in training."}
    model = NumpyLogisticRegression().fit(x[train_idx], y[train_idx])
    probabilities = model.predict_proba(x[test_idx])[:, 1]
    predictions = model.predict(x[test_idx])
    metrics = _binary_metrics(y[test_idx], probabilities, predictions)
    metrics["importance"] = dict(zip(features, np.abs(model.coef_).tolist()))
    split = {"group_column": group_column,
             "train_runs": int(pd.unique(groups[train_idx]).size),
             "test_runs": int(pd.unique(groups[test_idx]).size),
             "test_groups": [str(value) for value in pd.unique(groups[test_idx])]}
    return {"model": model, "metrics": metrics, "split": split,
            "message": "NumPy logistic regression predicts simulated failure labels; evaluation holds out complete simulation seeds and does not discover causation."}

