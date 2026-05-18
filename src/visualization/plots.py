import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Fixed color palette, naive_zero always gets index 0 (grey) regardless
# of its position in the input dict. Remaining models are assigned in order.
MODULE_COLORS = [
    "#7f7f7f",
    "#1f77b4",
    "#ff7f02",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#8c564b",
    "#e377c2",
]

def _color_map(model_names):
    """
    Return {model_name: color} with naive_zero always pinned to grey.
    """
    colors = {}
    idx = 0
    if "naive_zero" in model_names:
        colors["naive_zero"] = MODULE_COLORS[0]
        idx = 1
    for name in model_names:
        if name == "naive_zero":
            continue
        colors[name] = MODULE_COLORS[idx % len(MODULE_COLORS)]
        idx += 1
    return colors

def plot_predictions(y_true, predictions_dict, ticker, dates=None):
    """
    Reconstructed price predictions vs ground truth for one ticker.
    """
    x = dates if dates is not None else np.arange(len(y_true))
    colors = _color_map(list(predictions_dict.keys()))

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
            line=dict(color=colors[name], width=1.5),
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
    Grouped bar chart: one group per ticker, one bar per model-
    """
    tickers = list(metrics_dict.keys())

    # Preserve insertion order and deduplicate across tickers
    all_models = list(dict.fromkeys(
        m for t in tickers for m in metrics_dict[t]
    ))
    colors = _color_map(all_models)

    fig = go.Figure()
    for model in all_models:
        values = [metrics_dict[t].get(model) for t in tickers]
        fig.add_trace(go.Bar(
            name=model,
            x=tickers,
            y=values,
            marker_color=colors[model],
        ))

    fig.update_layout(
        barmode="group",
        title=f"{metric_name} by Ticker and Model",
        xaxis_title="Ticker",
        yaxis_title=metric_name,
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
    colors = _color_map(model_names)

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
                line=dict(color=colors[name], width=1.2),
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
    """
    rows = []
    for ticker in sorted(metrics_dict.keys()):
        for model in sorted(metrics_dict[ticker].keys()):
            m = metrics_dict[ticker][model]
            rows.append({
                "Ticker": ticker,
                "Model": model,
                "RMSE": m.get("rmse", float("nan")),
                "MAE": m.get("mae", float("nan")),
                "MAPE": m.get("mape", float("nan")),
                "DA": m.get("directional_accuracy", float("nan")),
            })
    
    header_vals = ["Ticker", "Model", "RMSE", "MAE", "MAPE", "DA (%)"]
    n_cols = len(header_vals)
    row_colors = ["#f2f2f2" if i % 2 == 0 else "white" for i in range(len(rows))]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=header_vals,
            fill_color="#2c3e50",
            font=dict(color="white", size=13),
            align="left",
        ),
        cells=dict(
            values=[
                [r["Ticker"] for r in rows],
                [r["Model"] for r in rows],
                [f"{r['RMSE']:.4f}" for r in rows],
                [f"{r['MAE']:.4f}" for r in rows],
                [f"{r['MAPE']:.4f}" for r in rows],
                ["N/A" if r["DA"] != r["DA"] else f"{r['DA']:.1f}" for r in rows]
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
        try:
            import kaleido
            parent_png = os.path.dirname(path_png)
            if parent_png:
                os.makedirs(parent_png, exist_ok=True)
            fig.write_image(path_png)
        except ImportError:
            print(f"Kaleido is not installed. Skipping PNG: {path_png}")