"""Synthetic cloud telemetry simulator with explicit structural equations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

Scenario = Literal["Normal operation", "Sudden traffic spike", "Database bottleneck", "Cascading failure"]
SCENARIOS: tuple[Scenario, ...] = ("Normal operation", "Sudden traffic spike", "Database bottleneck", "Cascading failure")


@dataclass(frozen=True)
class InfrastructureConfig:
    cpu_cores: int = 4
    db_pool_size: int = 80
    worker_count: int = 8
    traffic_rate_limit: float = 180.0

    def __post_init__(self) -> None:
        if self.cpu_cores < 1 or self.db_pool_size < 1 or self.worker_count < 1:
            raise ValueError("CPU cores, database pool size, and worker count must be positive.")
        if not np.isfinite(self.traffic_rate_limit) or self.traffic_rate_limit <= 0:
            raise ValueError("Traffic rate limit must be a finite positive number.")


def simulate_cloud(scenario: Scenario = "Normal operation", *, duration: int = 240,
                   seed: int = 42, config: InfrastructureConfig | None = None) -> pd.DataFrame:
    """Generate minute-level synthetic telemetry; all capacity settings enter equations."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}.")
    if isinstance(duration, bool) or duration < 1:
        raise ValueError("duration must be a positive integer.")
    if int(duration) != duration:
        raise ValueError("duration must be a positive integer.")
    cfg = config or InfrastructureConfig()
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration))
    base = 72 + 9 * np.sin(2 * np.pi * t / max(duration, 1) * 2)
    traffic = base + rng.normal(0, 3, duration)
    spike_start, spike_end = int(duration * .35), int(duration * .62)
    if scenario == "Sudden traffic spike":
        traffic[spike_start:spike_end] += 115
    elif scenario == "Database bottleneck":
        pass
    elif scenario == "Cascading failure":
        traffic[spike_start:] += 70
    # Rate limiter is an actual structural intervention: admitted traffic is capped.
    incoming = np.clip(traffic, 0, cfg.traffic_rate_limit)
    cpu = np.zeros(duration)
    db_conn = np.zeros(duration)
    db_latency = np.zeros(duration)
    queue = np.zeros(duration)
    memory = np.zeros(duration)
    api = np.zeros(duration)
    errors = np.zeros(duration)
    failure = np.zeros(duration, dtype=int)
    backlog = 8.0
    db_degradation = 0.0
    for i in range(duration):
        # Queue integrates work beyond worker service capacity, then drains under capacity.
        work = incoming[i] * (1.0 + (0.24 if scenario == "Cascading failure" and i >= spike_start else 0))
        service = cfg.worker_count * 12.0
        backlog = max(0, 0.82 * backlog + work - service + rng.normal(0, 2))
        queue[i] = backlog
        connection_demand = max(0, incoming[i] * .58 + backlog * .08 + rng.normal(0, 2))
        db_conn[i] = min(cfg.db_pool_size, connection_demand)
        # Requests that cannot obtain a configured connection wait before reaching the DB.
        pool_wait = max(0, connection_demand - cfg.db_pool_size) * .9
        if scenario == "Database bottleneck":
            db_degradation = 34.0 + 4 * np.sin(i / 15)
        elif scenario == "Cascading failure":
            db_degradation = min(65, max(0, db_degradation + (0.8 if backlog > 50 else -0.25)))
        db_latency[i] = max(8, 18 + db_conn[i] * (0.42 if scenario != "Database bottleneck" else .92)
                             + pool_wait + db_degradation + rng.normal(0, 3))
        cpu[i] = np.clip(12 + (work / cfg.cpu_cores) * .72 + backlog * .045 + rng.normal(0, 2.5), 0, 100)
        memory[i] = np.clip(28 + queue[i] * .12 + incoming[i] * .10 + rng.normal(0, 2), 0, 100)
        api[i] = max(20, 35 + db_latency[i] * .72 + queue[i] * (0.12 / max(cfg.worker_count / 8, .25))
                     + cpu[i] * .45 + rng.normal(0, 8))
        overload = max(0, cpu[i] - 72) * .002 + max(0, db_latency[i] - 75) * .003 + max(0, queue[i] - 90) * .0012
        if scenario == "Cascading failure" and i >= spike_start:
            overload += max(0, api[i] - 160) * .0015
        errors[i] = np.clip(.004 + overload + rng.normal(0, .008), 0, 1)
        failure[i] = int(errors[i] >= .12 or api[i] >= 260 or (cpu[i] >= 96 and db_latency[i] >= 110))
    return pd.DataFrame({
        "time": t, "incoming_traffic": incoming, "cpu_utilization": cpu,
        "database_connections": db_conn, "database_latency": db_latency,
        "queue_length": queue, "memory_utilization": memory, "api_latency": api,
        "error_rate": errors, "failure": failure,
    })

