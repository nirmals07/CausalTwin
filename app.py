"""CausalTwin: interactive cloud reliability simulation dashboard."""
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from causal_analysis import build_ground_truth_graph, identify_root_causes, train_failure_predictor
from simulator import InfrastructureConfig, SCENARIOS, simulate_cloud

st.set_page_config(page_title="CausalTwin | Cloud Reliability", page_icon="☁️", layout="wide")
st.title("☁️ CausalTwin")
analysis_mode = st.sidebar.radio("Analysis mode", ["Synthetic Simulation", "Real AIOps Challenge 2020"])
if analysis_mode == "Real AIOps Challenge 2020":
    from real_dashboard import render_real_dashboard
    render_real_dashboard()
    st.stop()

st.caption("Synthetic Simulation · controlled experiment")
st.markdown("Explore how simulated infrastructure load can cascade into failures. Results in this mode are synthetic; the causal graph is the simulator's assumed ground truth and does not establish real-world cloud causation.")

with st.sidebar:
    st.header("Simulation controls")
    scenario = st.selectbox("Failure scenario", SCENARIOS)
    duration = st.slider("Simulation duration (minutes)", 60, 600, 240, 30)
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42)
    st.divider()
    st.subheader("Infrastructure configuration")
    cpu = st.slider("CPU cores", 1, 32, 4)
    pool = st.slider("Database connection pool", 10, 300, 80, 10)
    workers = st.slider("Worker count", 1, 32, 8)
    limit = st.slider("Traffic rate limit (requests/min)", 50, 350, 180, 10)

config = InfrastructureConfig(cpu, pool, workers, float(limit))
baseline_cfg = InfrastructureConfig()
data = simulate_cloud(scenario, duration=duration, seed=int(seed), config=config)
baseline = simulate_cloud(scenario, duration=duration, seed=int(seed), config=baseline_cfg)

def metrics(frame: pd.DataFrame) -> dict[str, float]:
    return {"Failure rate": frame.failure.mean() * 100, "Avg API latency (ms)": frame.api_latency.mean(),
            "Avg CPU utilization (%)": frame.cpu_utilization.mean(), "Avg DB latency (ms)": frame.database_latency.mean(),
            "Avg queue length": frame.queue_length.mean()}

st.subheader("Current simulation")
cols = st.columns(5)
for col, (label, value) in zip(cols, metrics(data).items()):
    col.metric(label, f"{value:.2f}%" if label == "Failure rate" else f"{value:.1f}")
st.caption("Failure rate is the percentage of simulated time intervals marked failed by the simulator's threshold rule.")

st.subheader("Telemetry over time")
view = st.multiselect("Signals", ["incoming_traffic", "cpu_utilization", "database_connections", "database_latency", "queue_length", "memory_utilization", "api_latency", "error_rate"], default=["incoming_traffic", "cpu_utilization", "database_latency", "queue_length", "api_latency"])
if view:
    names = {name: name.replace("_", " ").title() for name in view}
    names["error_rate"] = "Error rate (%)"
    chart = make_subplots(rows=len(view), cols=1, shared_xaxes=True, vertical_spacing=min(.08, .35 / len(view)),
                          subplot_titles=[names[name] for name in view])
    for row, signal in enumerate(view, start=1):
        series = data[signal] * 100 if signal == "error_rate" else data[signal]
        chart.add_trace(go.Scatter(x=data["time"], y=series, name=names[signal], mode="lines",
                                   line=dict(width=1.8), showlegend=False), row=row, col=1)
        chart.update_yaxes(title_text="Rate (%)" if signal == "error_rate" else
                           "Utilization (%)" if signal in ("cpu_utilization", "memory_utilization") else
                           "Latency (ms)" if "latency" in signal else
                           "Connections" if signal == "database_connections" else
                           "Requests / min" if signal == "incoming_traffic" else
                           "Queue items" if signal == "queue_length" else "Connections", row=row, col=1)
    chart.update_xaxes(title_text="Minute", row=len(view), col=1)
    chart.update_layout(template="plotly_white", height=max(300, 155 * len(view)), hovermode="x unified",
                        margin=dict(l=20, r=20, t=45, b=35))
    st.plotly_chart(chart, width="stretch")
else:
    st.info("Select at least one telemetry signal to display the chart.")

left, right = st.columns([1.15, 1])
with left:
    st.subheader("Assumed causal graph")
    graph = build_ground_truth_graph()
    layers = list(nx.topological_generations(graph))
    pos = {}
    for layer_index, layer in enumerate(layers):
        for item_index, node in enumerate(layer):
            pos[node] = (layer_index, (len(layer) - 1) / 2 - item_index)
    nodes = list(graph.nodes)
    fig = go.Figure()
    for source, target in graph.edges:
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        fig.add_annotation(x=x1 - .15, y=y1, ax=x0 + .15, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.1, arrowcolor="#9aa7b4",
                           standoff=7, startstandoff=7)
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        text=[n.replace("_", "<br>") for n in nodes], textposition="bottom center",
        textfont=dict(color="#12233f", size=11, family="Arial Black"),
        marker=dict(size=26, color="#9fc5ff", line=dict(color="#23436b", width=1.5)), hovertext=nodes, hoverinfo="text"))
    fig.update_layout(template="plotly_white", height=510, showlegend=False,
                      margin=dict(l=22, r=22, t=35, b=90), xaxis=dict(visible=False, range=[-.55, len(layers) - .45]),
                      yaxis=dict(visible=False, range=[-2.4, 2.4]), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.caption("Directed edges encode the simulator's structural assumptions. This graph is defined by us; it is not learned from telemetry.")
with right:
    st.subheader("Root-cause analysis")
    for item in identify_root_causes(data, graph):
        st.markdown(f"**{item['cause'].replace('_', ' ').title()}** — {item['explanation']}")
        if item.get("evidence"):
            st.caption(item["evidence"])
    st.caption("Root causes are ranked from thresholded failure-window evidence and upstream position in the known graph.")

st.subheader("Baseline vs current configuration")
baseline_metrics, current_metrics = metrics(baseline), metrics(data)
metric_units = {"Failure rate": "%", "Avg API latency (ms)": "ms", "Avg CPU utilization (%)": "%",
                "Avg DB latency (ms)": "ms", "Avg queue length": "requests"}
comparison = pd.DataFrame({
    "Metric": [f"{name.removesuffix(' (ms)').removesuffix(' (%)')} ({metric_units[name]})" for name in baseline_metrics],
    "Baseline": [f"{value:.2f}" for value in baseline_metrics.values()],
    "Current": [f"{value:.2f}" for value in current_metrics.values()],
    "Change": [f"{current_metrics[name] - value:+.2f}" for name, value in baseline_metrics.items()],
})
st.caption(f"Baseline and current runs use the same **{scenario}** scenario and random seed **{int(seed)}**. Negative change means a lower metric value.")
st.caption(f"Baseline configuration: 4 CPU cores, 80 DB connections, 8 workers, 180 requests/min limit. Current configuration: {cpu} CPU cores, {pool} DB connections, {workers} workers, {limit} requests/min limit.")
st.dataframe(comparison, hide_index=True, width="stretch")
st.markdown("**Intervention experiment 1 — add capacity:** increase CPU cores, database pool, or worker count, then compare the failure rate and queue. **Experiment 2 — limit demand:** reduce the traffic rate limit and inspect whether latency and failures fall. These controls change service capacity, admitted traffic, and structural equations. Comparisons reuse the same seed and scenario.")

st.subheader("Failure prediction · predictive ML")
prediction_runs = []
prediction_seeds = [int(seed) + 100 + offset for offset in range(8)]
for run_seed in prediction_seeds:
    for run_scenario in SCENARIOS:
        run = simulate_cloud(run_scenario, duration=duration, seed=run_seed, config=baseline_cfg)
        run["seed"] = run_seed
        run["scenario"] = run_scenario
        prediction_runs.append(run)
prediction_data = pd.concat(prediction_runs, ignore_index=True)
prediction = train_failure_predictor(prediction_data, seed=int(seed))
st.caption(prediction["message"])
st.caption(f"Evaluation uses {len(prediction_seeds)} independent seed groups across all four scenarios. Complete seed groups are held out together; feature scaling is fitted on training runs only.")
if prediction.get("metrics"):
    pm = prediction["metrics"]
    score_cols = st.columns(5)
    for col, label, key in zip(score_cols, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
                               ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        value = pm[key]
        digits = 5 if key == "roc_auc" else 4
        col.metric(label, "N/A" if value is None else f"{value:.{digits}f}")
    st.caption(f"Held-out runs: {prediction['split']['test_runs']} complete seeds; training runs: {prediction['split']['train_runs']} complete seeds.")
    st.markdown("**Confusion matrix** · rows are actual labels; columns are predicted labels.")
    st.dataframe(pd.DataFrame(pm["confusion_matrix"], index=["Actual healthy", "Actual failure"],
                              columns=["Predicted healthy", "Predicted failure"]), width="stretch")
    imp = pd.DataFrame({"Telemetry": list(pm["importance"]), "Importance": list(pm["importance"].values())}).sort_values("Importance")
    st.plotly_chart(px.bar(imp, x="Importance", y="Telemetry", orientation="h", template="plotly_white", title="Absolute standardized logistic regression coefficients"), width="stretch")
    st.caption("Absolute standardized coefficient magnitude is predictive, not causal. Predictive ML is separate from the heuristic root-cause analysis above.")
else:
    st.info(prediction["message"])
