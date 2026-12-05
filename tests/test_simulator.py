import pytest
from simulator import SCENARIOS, InfrastructureConfig, simulate_cloud


def test_simulation_is_reproducible_and_has_expected_columns():
    first = simulate_cloud("Sudden traffic spike", duration=120, seed=11)
    second = simulate_cloud("Sudden traffic spike", duration=120, seed=11)
    assert first.equals(second)
    assert {"incoming_traffic", "cpu_utilization", "database_connections", "database_latency",
            "queue_length", "memory_utilization", "api_latency", "error_rate", "failure"} <= set(first)
    assert first.failure.isin([0, 1]).all()


def test_intervention_changes_structural_outcomes():
    baseline = simulate_cloud("Sudden traffic spike", duration=240, seed=7)
    mitigated = simulate_cloud("Sudden traffic spike", duration=240, seed=7,
        config=InfrastructureConfig(cpu_cores=12, db_pool_size=180, worker_count=20, traffic_rate_limit=120))
    assert mitigated.incoming_traffic.mean() < baseline.incoming_traffic.mean()
    assert mitigated.queue_length.mean() < baseline.queue_length.mean()
    assert mitigated.api_latency.mean() < baseline.api_latency.mean()
    assert mitigated.failure.mean() < baseline.failure.mean()


def test_scenarios_have_distinguishable_expected_signatures():
    runs = {scenario: simulate_cloud(scenario, duration=240, seed=42) for scenario in SCENARIOS}
    normal = runs["Normal operation"]
    spike = runs["Sudden traffic spike"]
    database = runs["Database bottleneck"]
    cascade = runs["Cascading failure"]
    assert normal.failure.mean() == 0
    assert spike.incoming_traffic.mean() > normal.incoming_traffic.mean()
    assert spike.failure.mean() > normal.failure.mean()
    assert database.database_latency.mean() > normal.database_latency.mean() * 2
    assert database.api_latency.mean() > normal.api_latency.mean()
    assert cascade.queue_length.mean() > spike.queue_length.mean()
    assert cascade.failure.mean() > spike.failure.mean()


def test_database_pool_intervention_changes_connection_wait_and_latency():
    constrained = simulate_cloud("Cascading failure", duration=240, seed=42,
                                 config=InfrastructureConfig(db_pool_size=30))
    expanded = simulate_cloud("Cascading failure", duration=240, seed=42,
                              config=InfrastructureConfig(db_pool_size=120))
    assert constrained.database_connections.max() <= 30
    assert constrained.database_latency.mean() > expanded.database_latency.mean()


def test_cpu_worker_and_rate_limit_interventions_change_their_equations():
    scenario = "Cascading failure"
    baseline = simulate_cloud(scenario, duration=240, seed=42)
    more_cpu = simulate_cloud(scenario, duration=240, seed=42,
                              config=InfrastructureConfig(cpu_cores=8))
    more_workers = simulate_cloud(scenario, duration=240, seed=42,
                                  config=InfrastructureConfig(worker_count=12))
    rate_limited = simulate_cloud(scenario, duration=240, seed=42,
                                  config=InfrastructureConfig(traffic_rate_limit=100))
    assert more_cpu.cpu_utilization.mean() < baseline.cpu_utilization.mean()
    assert more_workers.queue_length.mean() < baseline.queue_length.mean()
    assert rate_limited.incoming_traffic.mean() < baseline.incoming_traffic.mean()


def test_comparison_pair_uses_same_seed_and_scenario():
    baseline = simulate_cloud("Cascading failure", duration=240, seed=42)
    repeat = simulate_cloud("Cascading failure", duration=240, seed=42,
                            config=InfrastructureConfig(8, 120, 12, 180))
    assert len(baseline) == len(repeat) == 240
    assert baseline.incoming_traffic.equals(repeat.incoming_traffic)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        simulate_cloud("imaginary")
    with pytest.raises(ValueError):
        simulate_cloud(duration=0)
    with pytest.raises(ValueError):
        InfrastructureConfig(cpu_cores=0)
