"""
Plotting functions for NeEDS4BigDataPy outputs.

This module provides Python equivalents of the R functions `plot_Beta()` and
`plot_AMSE()` used for visualising subsampling results.

Functions
---------
plot_Beta(object, model=None, save_path=None, show=True)
    Plot distributions of model parameter estimates after subsampling.

plot_AMSE(object, save_path=None, show=True)
    Plot AMSE, variance and bias-squared summaries for model misspecification outputs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.stats import gaussian_kde
except ImportError as exc:
    raise ImportError("plotting.py requires scipy. Install it using: pip install scipy") from exc


# -----------------------------------------------------------------------------
# PUBLIC FUNCTIONS
# -----------------------------------------------------------------------------
def plot_Beta(object, model=None, save_path=None, show=True, figsize=None):
    """
    Plot model parameter estimates after subsampling.

    Parameters
    ----------
    object : dict
        Output object returned by a NeEDS4BigDataPy subsampling function.
    model : str or int, optional
        Required only for model-robust outputs where ``Beta_Estimates`` is a
        dictionary. If None, plots all models and returns a dictionary of figures.
        If str, use the model name, e.g. ``"Model_1"``. If int, use model index.
    save_path : str, optional
        File path to save the plot. Only used when a single figure is returned.
    show : bool, default True
        Whether to display the plot.
    figsize : tuple, optional
        Figure size passed to matplotlib.

    Returns
    -------
    matplotlib.figure.Figure or dict
        A single matplotlib figure, or a dictionary of figures for model-robust outputs.
    """

    if not isinstance(object, dict) or "Beta_Estimates" not in object:
        raise ValueError("object must be a dictionary containing 'Beta_Estimates'.")

    beta_obj = object["Beta_Estimates"]

    # Model-robust case: Beta_Estimates is a dictionary of DataFrames
    if isinstance(beta_obj, dict):
        if model is not None:
            if isinstance(model, int):
                model_name = list(beta_obj.keys())[model]
            else:
                model_name = model

            if model_name not in beta_obj:
                raise ValueError(f"model must be one of {list(beta_obj.keys())}.")

            fig = _plot_beta_dataframe(beta_obj[model_name], title=model_name, figsize=figsize)

            if save_path is not None:
                fig.savefig(save_path, bbox_inches="tight", dpi=300)
            if show:
                plt.show()
            return fig

        figs = {}
        for model_name, beta_df in beta_obj.items():
            figs[model_name] = _plot_beta_dataframe(beta_df, title=model_name, figsize=figsize)
            if show:
                plt.show()
        return figs

    # Standard case: Beta_Estimates is one DataFrame
    fig = _plot_beta_dataframe(beta_obj, title=None, figsize=figsize)

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    if show:
        plt.show()

    return fig


def plot_AMSE(object, save_path=None, show=True, figsize=None):
    """
    Plot AMSE outputs for model misspecification subsampling methods.

    Parameters
    ----------
    object : dict
        Output object returned by ``modelMissLinSub``, ``modelMissLogSub`` or
        ``modelMissPoiSub``.
    save_path : str, optional
        File path to save the plot.
    show : bool, default True
        Whether to display the plot.
    figsize : tuple, optional
        Figure size passed to matplotlib.

    Returns
    -------
    matplotlib.figure.Figure
        Matplotlib figure object.
    """

    if not isinstance(object, dict) or "AMSE_Estimates" not in object:
        raise ValueError("object must be a model misspecification output containing 'AMSE_Estimates'.")

    df = object["AMSE_Estimates"].copy()

    required_cols = {"Method", "rf", "Variance", "Bias.2", "AMSE"}
    if not required_cols.issubset(df.columns):
        raise ValueError("AMSE_Estimates must contain Method, rf, Variance, Bias.2 and AMSE columns.")

    long_df = df.melt(
        id_vars=["Method", "rf"],
        value_vars=["Bias.2", "Variance", "AMSE"],
        var_name="Metric",
        value_name="Values"
    )

    summary_df = (
        long_df
        .groupby(["Method", "rf", "Metric"], as_index=False)["Values"]
        .mean()
    )

    metric_order = ["Bias.2", "Variance", "AMSE"]
    metric_labels = {"Bias.2": r"Bias$^2$", "Variance": "Variance", "AMSE": "AMSE"}
    methods = list(summary_df["Method"].drop_duplicates())

    if figsize is None:
        figsize = (15, 4.5)

    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=False)

    for ax, metric in zip(axes, metric_order):
        temp = summary_df[summary_df["Metric"] == metric]

        for method in methods:
            sub = temp[temp["Method"] == method].sort_values("rf")
            ax.plot(sub["rf"], sub["Values"], marker="o", label=method)

        ax.set_title(metric_labels[metric])
        ax.set_xlabel("Sample size")
        ax.set_ylabel("Mean")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)))
    fig.tight_layout(rect=[0, 0.12, 1, 1])

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    if show:
        plt.show()

    return fig


# -----------------------------------------------------------------------------
# INTERNAL HELPERS
# -----------------------------------------------------------------------------
def _plot_beta_dataframe(beta_df, title=None, figsize=None):
    beta_df = beta_df.copy()

    if not isinstance(beta_df, pd.DataFrame):
        beta_df = pd.DataFrame(beta_df)

    beta_cols = [col for col in beta_df.columns if str(col).startswith("Beta")]

    if len(beta_cols) == 0:
        raise ValueError("Beta_Estimates must contain columns starting with 'Beta'.")

    required_cols = {"Method", "rf"}
    if not required_cols.issubset(beta_df.columns):
        raise ValueError("Beta_Estimates must contain 'Method' and 'rf' columns.")

    long_df = beta_df.melt(
        id_vars=["Method", "rf"],
        value_vars=beta_cols,
        var_name="Beta",
        value_name="Values"
    )

    long_df["Beta"] = pd.Categorical(
        long_df["Beta"],
        categories=_sort_beta_columns(beta_cols),
        ordered=True
    )

    mean_df = (
        long_df
        .groupby(["Method", "rf", "Beta"], as_index=False, observed=True)["Values"]
        .mean()
        .rename(columns={"Values": "Mean"})
    )

    beta_levels = list(long_df["Beta"].cat.categories)
    rf_levels = sorted(long_df["rf"].unique())
    methods = list(long_df["Method"].drop_duplicates())

    n_beta = len(beta_levels)

    if figsize is None:
        figsize = (4.5 * n_beta, 1.4 * len(rf_levels) + 2.5)

    fig, axes = plt.subplots(1, n_beta, figsize=figsize, sharey=True)

    if n_beta == 1:
        axes = [axes]

    y_positions = np.arange(len(rf_levels))
    y_map = {rf: pos for pos, rf in zip(y_positions, rf_levels)}

    for ax, beta in zip(axes, beta_levels):
        beta_data = long_df[long_df["Beta"] == beta]

        for method in methods:
            method_data = beta_data[beta_data["Method"] == method]

            for rf in rf_levels:
                vals = method_data.loc[method_data["rf"] == rf, "Values"].dropna().to_numpy()
                if len(vals) < 2:
                    continue

                y0 = y_map[rf]
                xs, ys = _density_curve(vals)

                if xs is None:
                    continue

                ys = ys / ys.max() * 0.35
                ax.plot(xs, y0 + ys, linewidth=1.2, label=method if rf == rf_levels[0] else None)

                mean_val = mean_df.loc[
                    (mean_df["Method"] == method)
                    & (mean_df["rf"] == rf)
                    & (mean_df["Beta"] == beta),
                    "Mean"
                ]

                if len(mean_val) > 0:
                    ax.plot(mean_val.iloc[0], y0, marker="|", markersize=12, linestyle="None")

        ax.set_title(_format_beta_label(beta))
        ax.set_xlabel(r"$\beta$ values")
        ax.grid(True, axis="x", alpha=0.25)
        ax.tick_params(axis="x", rotation=30)

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels([str(rf) for rf in rf_levels])
    axes[0].set_ylabel("Sample size")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)))
        fig.tight_layout(rect=[0, 0.12, 1, 1])
    else:
        fig.tight_layout()

    if title is not None:
        fig.suptitle(title, y=1.02)

    return fig


def _density_curve(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return None, None

    if np.allclose(values, values[0]):
        xs = np.linspace(values[0] - 0.5, values[0] + 0.5, 100)
        ys = np.exp(-0.5 * ((xs - values[0]) / 0.05) ** 2)
        return xs, ys

    try:
        kde = gaussian_kde(values)
        xs = np.linspace(values.min(), values.max(), 200)
        ys = kde(xs)
        return xs, ys
    except Exception:
        return None, None


def _sort_beta_columns(beta_cols):
    def beta_number(col):
        digits = "".join(ch for ch in str(col) if ch.isdigit())
        return int(digits) if digits else 10**9

    return sorted(beta_cols, key=beta_number)


def _format_beta_label(beta_name):
    digits = "".join(ch for ch in str(beta_name) if ch.isdigit())
    if digits == "":
        return str(beta_name)
    return rf"$\beta_{{{digits}}}$"
