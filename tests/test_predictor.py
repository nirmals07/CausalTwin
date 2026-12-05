import numpy as np
import pandas as pd

from causal_analysis import (NumpyLogisticRegression, _binary_metrics, _group_train_test_indices,
                             identify_root_causes, train_failure_predictor)
from simulator import SCENARIOS, simulate_cloud


FEATURES = ["incoming_traffic", "cpu_utilization", "database_connections", "database_latency",
            "queue_length", "memory_utilization", "api_latency", "error_rate"]


def make_data(labels):
    rng = np.random.default_rng(18)
    labels = np.asarray(labels, dtype=int)
    frame = pd.DataFrame(rng.normal(size=(len(labels), len(FEATURES))), columns=FEATURES)
    frame["incoming_traffic"] += labels * 3
    frame["failure"] = labels
    frame["seed"] = np.repeat(np.arange((len(labels) + 19) // 20), 20)[:len(labels)]
    return frame


def test_numpy_logistic_regression_fit_probability_and_classification():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = NumpyLogisticRegression(epochs=500).fit(x, y)
    probabilities = model.predict_proba(x)
    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert np.array_equal(model.predict(x), y)


def test_predictor_returns_holdout_metrics_and_model():
    labels = np.tile([0, 1], 40)
    result = train_failure_predictor(make_data(labels), seed=8)
    assert result["model"] is not None
    assert 0 <= result["metrics"]["accuracy"] <= 1
    assert 0 <= result["metrics"]["precision"] <= 1
    assert 0 <= result["metrics"]["recall"] <= 1
    assert 0 <= result["metrics"]["f1"] <= 1
    assert 0 <= result["metrics"]["roc_auc"] <= 1
    assert set(result["metrics"]["importance"]) == set(FEATURES)
    assert "NumPy logistic regression" in result["message"]
    assert result["split"]["train_runs"] + result["split"]["test_runs"] == 4


def test_predictor_handles_single_class_without_training():
    result = train_failure_predictor(make_data([0] * 20))
    assert result["model"] is None
    assert result["metrics"] is None
    assert "both failing and healthy" in result["message"]


def test_predictor_handles_minority_class_with_one_example():
    frame = make_data([0] * 20 + [1])
    frame["seed"] = [0] * 10 + [1] * 10 + [2]
    result = train_failure_predictor(frame, seed=3)
    assert result["model"] is not None
    assert result["metrics"]["roc_auc"] is None


def test_predictor_trains_on_both_classes_pooled_across_scenarios_without_scaling_leakage():
    runs = []
    for run_seed in range(8):
        for scenario in SCENARIOS:
            frame = simulate_cloud(scenario, duration=60, seed=run_seed)
            frame["seed"] = run_seed
            frame["scenario"] = scenario
            runs.append(frame)
    combined = pd.concat(runs, ignore_index=True)
    assert set(combined.failure.unique()) == {0, 1}
    train, test = _group_train_test_indices(combined.seed.to_numpy(), combined.failure.to_numpy(), seed=42)
    result = train_failure_predictor(combined, seed=42)
    assert result["model"] is not None
    np.testing.assert_allclose(result["model"].mean_, combined[FEATURES].to_numpy()[train].mean(axis=0))
    np.testing.assert_allclose(result["model"].scale_, combined[FEATURES].to_numpy()[train].std(axis=0))
    assert len(test) > 0
    assert set(combined.seed.iloc[train]).isdisjoint(set(combined.seed.iloc[test]))
    assert set(result["split"]["test_groups"]).isdisjoint(set(combined.seed.iloc[train].astype(str)))


def test_group_split_keeps_all_rows_from_each_seed_together():
    groups = np.repeat(np.arange(6), 12)
    labels = np.tile([0, 1], 36)
    train, test = _group_train_test_indices(groups, labels, seed=17)
    assert set(groups[train]).isdisjoint(set(groups[test]))
    assert set(labels[train]) == {0, 1}
    assert set(labels[test]) == {0, 1}


def test_binary_metrics_return_confusion_and_zero_safe_scores():
    metrics = _binary_metrics(np.array([0, 0, 1, 1]), np.array([.1, .8, .6, .9]), np.array([0, 1, 1, 1]))
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["accuracy"] == .75
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1
    assert metrics["f1"] == .8
    assert metrics["roc_auc"] == .75


def test_root_cause_output_is_clear_for_healthy_and_failed_runs():
    healthy = simulate_cloud("Normal operation", duration=120, seed=42)
    assert identify_root_causes(healthy)[0]["cause"] == "No failure observed"
    failed = simulate_cloud("Cascading failure", duration=240, seed=42)
    causes = identify_root_causes(failed)
    assert causes and "Mean during failures" in causes[0]["explanation"]
    assert causes[0].get("evidence")
