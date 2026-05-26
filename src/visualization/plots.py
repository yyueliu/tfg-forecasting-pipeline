import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

MODEL_COLORS = {
    "naive_zero": "#7f7f7f",
    "linear_regression": "#1f77b4",
    "xgboost": "#ff7f02",
    "lstm": "#d62728",
    "gru": "#2ca02c",
}

def plot_predictions(y_true, predictions_dict, ticker, dates=None):
    """
    Reconstructed price predictions vs ground truth for one ticker.
    """
    x = dates if dates is not None else np.arange(len(y_true))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y_true,
        name="Actual",
        line=dict(color="black", width=2.5),
    ))
    for name, y_pred in predictions_dict.items():
        fig.add_trace(go.Scatter(
            x=x, y=y_pred,
            name=name,
            opacity=0.8,
            line=dict(color=MODEL_COLORS.get(name, "#888888"), width=1.5),
        ))
    
    fig.update_layout(
        title=f"{ticker} - Predicted vs Actual Price (Test Set)",
        xaxis_title="Date" if dates is not None else "Step",
        yaxis_title="Price (USD)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig

def plot_metrics_comparison(metrics_dict, metric_name):
    """
    Grouped bar chart: one group per ticker, one bar per model
    """
    tickers = list(metrics_dict.keys())

    # Preserve insertion order and deduplicate across tickers
    all_models = list(dict.fromkeys(
        m for t in tickers for m in metrics_dict[t]
    ))

    fig = go.Figure()
    for model in all_models:
        values = [metrics_dict[t].get(model) for t in tickers]
        fig.add_trace(go.Bar(
            name=model,
            x=tickers,
            y=values,
            marker_color=MODEL_COLORS.get(model, "#888888"),
        ))

    fig.update_layout(
        barmode="group",
        xaxis_title="Ticker",
        yaxis_title=metric_name,
        margin=dict(t=20, b=80),
        legend=dict(orientation="h", x=0, y=-0.2, yanchor="top"),
    )
    return fig

def plot_multiseed_metrics_comparison(ms_data, metric_name, include_naive=True):
    """
    Grouped bar chart of mean ± 1 std per model per ticker for one metric.
    Naive is included as a deterministic reference bar (std = 0)
    """
    _DISPLAY = {
    "rmse": "RMSE",
    "mae": "MAE",
    "mape": "MAPE",
    "directional_accuracy": "DA (%)",
    }

    # multiseed JSON keys for seeded models
    seeded_models = ["xgboost", "lstm", "gru"]
    tickers = list(ms_data["tickers"].keys())
    n_seeds = len(ms_data["seeds"])

    fig = go.Figure()

    # Naive reference bar
    if include_naive: 
        naive_vals = [ms_data["tickers"][t]["naive"][metric_name] for t in tickers]
        fig.add_trace(go.Bar(
            name="naive",
            x=tickers,
            y=naive_vals,
            error_y=dict(type="data", array=[0.0] * len(tickers), visible=True),
            marker_color=MODEL_COLORS.get("naive_zero", "#7f7f7f"),
        ))

    for model in seeded_models:
        means, stds = [], []
        for ticker in tickers:
            summary = ms_data["tickers"][ticker][model]["summary"]
            means.append(summary[f"{metric_name}_mean"])
            stds.append(summary[f"{metric_name}_std"])
        fig.add_trace(go.Bar(
            name=model,
            x=tickers,
            y=means,
            error_y=dict(type="data", array=stds, visible=True),
            marker_color=MODEL_COLORS.get(model, "#888888"),
        ))

    label = _DISPLAY.get(metric_name, metric_name)
    fig.update_layout(
        barmode="group",
        title=f"{label} by Ticker and Model (Mean ± 1 Std, {n_seeds} Seeds)",
        xaxis_title="Ticker",
        yaxis_title=label,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

def plot_rmse_ratio(ms_data):
    """
    Grouped bar chart of mean RMSE / naive RMSE per model per ticker, ± 1 std.
    Dashed line at 1.0 marks the naive (random walk) baseline
    Values above 1.0 indicate the model is worse than naive
    """
    seeded_models = ["xgboost", "lstm", "gru"]
    tickers = list(ms_data["tickers"].keys())
    n_seeds = len(ms_data["seeds"])

    fig = go.Figure()
    for model in seeded_models:
        means, stds = [], []
        for ticker in tickers:
            summary = ms_data["tickers"][ticker][model]["summary"]
            means.append(summary["ratio_rmse_naive_mean"])
            stds.append(summary["ratio_rmse_naive_std"])
        fig.add_trace(go.Bar(
            name=model,
            x=tickers,
            y=means,
            error_y=dict(type="data", array=stds, visible=True),
            marker_color=MODEL_COLORS.get(model, "#888888"),
        ))

    fig.add_hline(
        y=1.0,
        line=dict(color="black", dash="dash", width=1.5),
        annotation_text="Naive Baseline",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="group",
        title=f"RMSE / Naive RMSE by Ticker and Model (Mean ± 1 Std, {n_seeds} Seeds)",
        xaxis_title="Ticker",
        yaxis_title="RMSE / Naive RMSE",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

def plot_seed_strip(ms_data):
    """
    Strip plot: individual per-seed RMSE / naive RMSE for each model, one subplot per model
    Show seed-to-seed consistency of the ratio, supporting the robustness claim
    Dashed line at 1.0 marks the naive baseline
    """
    seeded_models = ["xgboost", "lstm", "gru"]
    tickers = list(ms_data["tickers"].keys())
    seeds = ms_data["seeds"]
    n_seeds = len(seeds)
    ticker_positions = list(range(len(tickers)))

    fig = make_subplots(
        rows=len(seeded_models), cols=1,
        shared_xaxes=True,
        subplot_titles=seeded_models,
        vertical_spacing=0.10,
    )

    jitter = np.linspace(-0.2, 0.2, n_seeds)

    for row_idx, model in enumerate(seeded_models, start=1):
        color = MODEL_COLORS.get(model, "#888888")
        for t_idx, ticker in enumerate(tickers):
            t_data = ms_data["tickers"][ticker]
            naive_rmse = t_data["naive"]["rmse"]
            ratios = [
                t_data[model]["seeds_raw"][str(s)]["rmse"] / naive_rmse
                for s in seeds
            ]
            fig.add_trace(
                go.Scatter(
                    x=[t_idx + j for j in jitter],
                    y=ratios,
                    mode="markers",
                    name=model,
                    showlegend=(t_idx == 0),
                    marker=dict(color=color, size=8, opacity=0.8),
                    customdata=[[ticker, s] for s in seeds],
                    hovertemplate=(
                        "%{customdata[0]} seed=%{customdata[1]}<br>"
                        "ratio=%{y:.4f}<extra></extra>"
                    ),
                ),
                row=row_idx, col=1,
            )
        fig.add_hline(
            y=1.0,
            line=dict(color="black", dash="dash", width=1),
            row=row_idx, col=1,
        )
        fig.update_xaxes(
            tickmode="array",
            tickvals=ticker_positions,
            ticktext=tickers,
            row=row_idx, col=1,
        )
        fig.update_yaxes(title_text="RMSE Ratio", row=row_idx, col=1)
    
    fig.update_xaxes(title_text="Ticker", row=len(seeded_models), col=1)
    fig.update_layout(
        title=f"Per-Seed RMSE / Naive RMSE ({n_seeds} Seeds)",
        height=280 * len(seeded_models),
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

def plot_train_val_test_split(price_series, train_end_idx, val_end_idx, ticker, dates=None):
    """
    Full price series colored by split region with vertical boundary lines.
    """
    n = len(price_series)
    x = dates if dates is not None else np.arange(n)

    segments = [
        ("Train", 0, train_end_idx, "#1f77b4"),
        ("Val", train_end_idx, val_end_idx, "#ff7f0e"),
        ("Test", val_end_idx, n, "#d62728"),
    ]

    fig = go.Figure()
    for label, start, end, color in segments:
        fig.add_trace(go.Scatter(
            x=x[start:end],
            y=price_series[start:end],
            name=label,
            line=dict(color=color, width=1.5),
        ))

    for label, idx in [("Val start", train_end_idx), ("Test start", val_end_idx)]:
        fig.add_vline(
            x=x[idx],
            line=dict(color="black", dash="dash", width=1),
        )
        fig.add_annotation(
            x=x[idx],
            y=1,
            yref="paper",
            text=label,
            showarrow=False,
            xanchor="left",
            font=dict(size=11),
        )

    fig.update_layout(
        title=f"{ticker} - Train / Val / Test Split",
        xaxis_title="Date" if dates is not None else "Step",
        yaxis_title="Price (USD)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig

def plot_residuals(y_true, predictions_dict, ticker, dates=None):
    """
    One subplot per model showing (y_pred - y_true) over time.
    """
    model_names = list(predictions_dict.keys())
    n_models = len(model_names)
    x = dates if dates is not None else np.arange(len(y_true))

    fig = make_subplots(
        rows=n_models, cols=1,
        shared_xaxes=True,
        subplot_titles=model_names,
        vertical_spacing=0.08,
    )

    for i, name in enumerate(model_names, start=1):
        residuals = predictions_dict[name] - y_true
        fig.add_trace(
            go.Scatter(
                x=x, y=residuals,
                name=name,
                showlegend=False,
                line=dict(color=MODEL_COLORS.get(name, "#888888"), width=1.2),
            ),
            row=i, col=1,
        )
        fig.add_hline(
            y=0,
            line_color="black", line_dash="dot", line_width=1,
            row=i, col=1,
        )

    fig.update_layout(
        title=f"{ticker} - Residuals (y_pred - y_true) per Model",
        height=280 * n_models,
        hovermode="x unified",
    )
    fig.update_xaxes(
        title_text="Date" if dates is not None else "Step",
        row=n_models, col=1,
    )
    return fig

def build_metrics_table(metrics_dict):
    """
    Styled table with one row per (ticker, model) pair.
    Columns are derived from the metric keys present in the data
    """
    _DISPLAY = {
        "rmse": "RMSE",
        "mae": "MAE",
        "mape": "MAPE",
        "directional_accuracy": "DA (%)",
    }

    # Derive metric keys from the first available model entry
    metric_keys = []
    for ticker_data in metrics_dict.values():
        for model_data in ticker_data.values():
            metric_keys = list(model_data.keys())
            break
        if metric_keys:
            break

    def _fmt(key, val):
        if val is None or val != val:  
            return "N/A"
        return f"{val:.1f}" if key == "directional_accuracy" else f"{val:.4f}"

    rows = []
    for ticker in sorted(metrics_dict.keys()):
        for model in sorted(metrics_dict[ticker].keys()):
            m = metrics_dict[ticker][model]
            row = {"Ticker": ticker, "Model": model}
            for k in metric_keys:
                row[k] = m.get(k, float("nan"))
            rows.append(row)
    
    header_vals = ["Ticker", "Model"] + [_DISPLAY.get(k, k) for k in metric_keys]
    n_cols = len(header_vals)
    row_colors = ["#f2f2f2" if i % 2 == 0 else "white" for i in range(len(rows))]
    col_widths = [2, 3] + [2] * len(metric_keys)

    fig = go.Figure(data=[go.Table(
        columnwidth=col_widths,
        header=dict(
            values=header_vals,
            fill_color="#2c3e50",
            font=dict(color="white", size=13),
            align="left",
        ),
        cells=dict(
            values=[
                [r["Ticker"] for r in rows],
                [r["Model"].replace("_", " ") for r in rows],
            ] + [
                [_fmt(k, r[k]) for r in rows]
                for k in metric_keys
            ],
            fill_color=[row_colors] * n_cols,
            align="left",
        ),
    )])
    fig.update_layout(
        title="Metrics Summary Table",
        margin=dict(t=50, b=10, l=10, r=10),
    )
    return fig

def save_figure(fig, path_html, path_png=None):
    """
    Save fig as HTML (always) and PNG (only if kaleido is installed).
    Prints a warning and continues silently if kaleido is missing.
    """
    parent = os.path.dirname(path_html)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.write_html(path_html)

    if path_png is not None:
        parent_png = os.path.dirname(path_png)
        if parent_png:
            os.makedirs(parent_png, exist_ok=True)
        try:
            fig.write_image(path_png)
        except Exception:
            print(f"Kaleido is not installed or misconfigured. Skipping PNG: {path_png}")

def plot_timing_results(timing_df):
    """
    Side by side bar charts: training time (s) and per instance inference time (ms) with ±1 std error bars
    """
    models = timing_df["model"].tolist()
    colors = [MODEL_COLORS.get(m, "#888888") for m in models]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Training Time (s)", "Inference Time per Instance (ms)"],
        horizontal_spacing=0.18,
    )

    fig.add_trace(
        go.Bar(
            x=models,
            y=timing_df["train_time_mean_s"].tolist(),
            error_y=dict(
                type="data",
                array=timing_df["train_time_std_s"].tolist(),
                visible=True,
            ),
            marker_color=colors,
            showlegend=False,
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(x=models,
            y=timing_df["infer_time_mean_ms"].tolist(),
            error_y=dict(
                type="data",
                array=timing_df["infer_time_std_ms"].tolist(),
                visible=True,
            ),
            marker_color=colors,
            showlegend=False,
        ),
        row=1, col=2,
    )

    fig.update_layout(
        title="Model Timing Benchmark",
        hovermode="x unified",
        width=900,
    )
    fig.update_yaxes(title_text="Time (s)", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Time (ms)", type="log" ,row=1, col=2, title_standoff=10)

    return fig
    