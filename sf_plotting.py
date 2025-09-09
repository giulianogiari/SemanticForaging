"""
Plotting utilities

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import signal, stats

""" load config for default colors """
import sys, json

if sys.platform == "linux":
    with open(
        "/mnt/storage/tier2/ROBBOT-extra/Projects/SemanticForaging/code/analysis/sf_config.json"
    ) as f:
        config = json.load(f)
    config["PATH"] = config["PATH"]["SERVER"]
elif sys.platform == "darwin":
    with open("/Volumes/Projects/SemanticForaging/code/analysis/sf_config.json") as f:
        config = json.load(f)
    config["PATH"] = config["PATH"]["MAC"]

# If running in non-interactive shell (i.e., terminal),
# set the plotting environment to avoid showing figures
if sys.stdout.isatty():
    mpl.use("Agg")


def define_plotting_style(plot_style="paper"):
    """
    Define the plotting style for the figures

    Parameters
    ----------
    plot_style : str
        Style of the plot. It can be 'paper' or 'presentation'
    """
    mpl.rc("savefig", dpi=300)
    mpl.rc("font", family="sans-serif", weight=500)
    mpl.rc({"font.sans-serif": "Arial"})
    mpl.rc("axes.spines", right=False, top=False)
    mpl.rc("figure", frameon=False)
    mpl.rc("ytick", direction="in")
    mpl.rc("xtick", direction="in")
    if plot_style == "paper":
        mpl.rc("axes", linewidth=1)
        mpl.rc("ytick.major", width=1)
        mpl.rc("xtick.major", width=1)
    else:
        mpl.rc("axes", linewidth=3, titleweight="bold", labelweight="bold")
        mpl.rc("ytick.major", width=2)
        mpl.rc("xtick.major", width=2)


def plot_line(
    x,
    y,
    error,
    ax,
    color=np.array([0, 0, 0]),
    label=None,
    sig_x_ind=None,
    smoothing_steps=6,
    pastel=True,
):
    """
    Plot line (usually time series) with shaded error bar
    """

    # Smooth the data if needed
    if smoothing_steps > 0:
        # pad the signal to avoid edge artifacts
        y = np.pad(y, ((0, 0), (smoothing_steps, smoothing_steps)), mode="edge")
        # convolve to smooth
        y = signal.convolve2d(
            y, np.ones((1, smoothing_steps)) / smoothing_steps, mode="same"
        )
        # remove the padding
        y = y[:, smoothing_steps:-smoothing_steps]

    # Calculate mean and error bounds
    y_mean = y.mean(0)

    if isinstance(error, list):
        error_up, error_down = error
    elif isinstance(error, str) and error == "sem":
        error_val = stats.sem(y, 0)
        error_up = y_mean - error_val
        error_down = y_mean + error_val
    elif isinstance(error, str) and error == "std":
        error_val = y.std(0)
        error_up = y_mean - error_val
        error_down = y_mean + error_val
    elif isinstance(error, (int, float)):
        error_up = y_mean - error
        error_down = y_mean + error

    # Adjust color to pastel if requested
    # https://stackoverflow.com/questions/72287305/matplotlib-convert-colormap-to-pastel-colors
    pastel_color = (1.0 - 0.4) * color + 0.4 if pastel else color

    # Plot main line
    ax.plot(x, y_mean, color=pastel_color, label=label, lw=2)

    if error is not None:
        ax.fill_between(
            x, error_down, error_up, facecolor=pastel_color, edgecolor=None, alpha=0.5
        )
    # Plot significant points with NaNs to avoid connections
    if sig_x_ind is not None and len(sig_x_ind) > 0:
        sig_x = np.full_like(x, np.nan)
        sig_x[sig_x_ind] = x[sig_x_ind]
        ax.plot(sig_x, y_mean, color=color, lw=5)

    ax.set_xlim(x[0], x[-1])
    # add xticks every 200 ms rounding the resulting time to 2 decimals
    ax.set_xticks(np.round(np.arange(x[0], x[-1], 0.2), 1))
    # Hide the right and top spines
    ax.spines.right.set_visible(False)
    ax.spines.top.set_visible(False)

    return ax


def plot_image(image, x, y, ax, mask=None, cmap="RdBu_r", log_scale=True, vlims=None):
    """
    Plot 2d image
    """
    # define colormap
    cmap = plt.get_cmap(cmap)

    # define meshgrid for pcolormesh
    X, Y = np.meshgrid(x, y)
    im = ax.pcolormesh(X, Y, image, cmap=cmap)

    if log_scale:
        ax.set_yscale("log")
        ax.minorticks_off()

    if mask is not None:
        ax.contour(
            X,
            Y,
            mask,
            colors=["k"],
            linewidths=[0.75],
            corner_mask=False,
            antialiased=False,
            levels=[0.5],
        )
    if vlims is not None:
        if isinstance(vlims, str):
            if vlims == "abs":
                vlims = np.max(np.abs(image))
            vlims = [-vlims, vlims]
        assert len(vlims) == 2
        assert isinstance(vlims[0], (int, float))
        im.set_clim(vlims)
    # Add labels to axes
    xticks = x[::50]
    yticks = np.r_[y[::5], y[-1]]
    plt.setp(
        ax,
        yticklabels=np.int32(np.round(yticks, 0)),
        yticks=yticks,
        xticks=xticks,
        xticklabels=np.round(xticks, 1),
    )
    # add colorbar and shrink it to be half the size of the axes
    cb = plt.colorbar(im, ax=ax, shrink=0.5)

    # set tick direction inside
    cb.ax.yaxis.set_tick_params(direction="in")

    return ax, cb


def significance_bar(t, p, x, y, ax, lw=1, plot_asterisk=True):
    """
    Plot significance bar
    https://stackoverflow.com/questions/37707406/python-seaborn-how-to-add-significance-bars-and-asterisks-to-boxplots
    """
    # check the procedure went fine
    assert isinstance(t, (int, float))
    assert isinstance(p, (int, float))

    if p <= 0.001:
        sig = "***"
    elif p <= 0.01:
        sig = "**"
    elif p <= 0.05:
        sig = "*"
    else:
        sig = "n.s."

    ax.plot(x, y, "k", lw=lw)
    ax.text(
        np.mean(x),
        y[1],
        sig if plot_asterisk else f"{p:.3f}",
        ha="center",
        va="bottom",
        color="k",
    )
    # Recalculate the limits and update the ticks
    # ax.relim()  # Recalculate limits
    ax.autoscale_view()  # Autoscale the view to include the new line

    # Optionally, reset the y-ticks here if needed
    # ax.set_yticks(np.round(ax.get_yticks(), 3))
    # ax.figure.canvas.draw()  # Update the plot
    return ax


def plot_bar(
    df,
    x,
    y,
    ax,
    hue=None,
    order=None,
    hue_order=None,
    palette="magma",
    width=0.8,
    fill=True,
    x_rotation=0,
    connect_scatter=False,
    set_xlim=False,
):
    """
    Bar plot with error bars and scatter plot on top
    """
    sns.barplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        order=order,
        hue_order=hue_order,
        fill=fill,
        legend=False,
        err_kws={"color": config["COLORS"]["bar"]},
        ax=ax,
        capsize=width * 0.3,
        errorbar="se",
        color=config["COLORS"]["bar"] if hue is None else None,
        palette=(
            [config["COLORS"]["bar"]] * df[hue].nunique() if hue is not None else None
        ),
        width=width,
    )
    # scatter plot on top
    if connect_scatter:
        # plot individual subjects as connected lines
        jitter = np.random.uniform(
            -width * 0.3, width * 0.3, len(df["sub_id"].unique())
        )
        for i, sub_id in enumerate(df["sub_id"].unique()):
            data = df.loc[df["sub_id"] == sub_id]
            ax.plot(
                jitter[i] + np.array([0, 1]),
                data[y].values,
                "-",
                color="k",
                lw=1,
                alpha=0.5,
                zorder=1,
            )
            ax.scatter(
                jitter[i] + np.array([0, 1]), data[y].values, color="r", s=50, zorder=2
            )
    else:
        sns.stripplot(
            data=df,
            x=x,
            y=y,
            hue=hue,
            legend=True,
            order=order,
            hue_order=hue_order,
            ax=ax,
            dodge=False if hue is None else True,
            jitter=width * 0.3,
            palette=palette if isinstance(palette, str) else None,
            color=palette if isinstance(palette, (list, np.ndarray)) else None,
            alpha=None if isinstance(palette, (list, np.ndarray)) else 0.5,
            size=10,
            edgecolor="k",
            linewidth=0,
        )
    if x is not None:
        ax.set_xlabel(x.title())
    ax.set_yticks(np.round(ax.get_yticks(), 3))
    if set_xlim:
        ax.set_xlim(
            -(width / 2 + width * 0.2),
            (
                df[x].nunique() - (width / 2 + width * 0.2)
                if x is not None
                else width / 2 + width * 0.2
            ),
        )
    # rotate x labels
    if x_rotation > 0:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=x_rotation, ha="center")
    if hue_order is not None:
        ax.legend(title=hue.title())

    # remove bottom spine
    ax.spines["bottom"].set_visible(False)
    # remove bottom tick
    ax.tick_params(axis="x", which="both", bottom=False)
    return ax


def create_palette(base_color, n=5, shade="dark"):
    if shade == "dark":

        return [(np.array(base_color) * (1 - i / n)).tolist() for i in range(n)]
    elif shade == "light":
        return [
            (
                np.ones(len(base_color)) * (1 - i / n) + np.array(base_color) * (i / n)
            ).tolist()
            for i in range(n)
        ]


def plot_comodulogram(ax, pac, xvec, yvec, mask, title="", vlims=[-0.05, 0.05]):
    """Plot comodulogram"""
    assert pac.ndim == 2
    ax, cb = plot_image(
        pac,
        x=np.arange(len(xvec)),
        y=np.arange(len(yvec)),
        ax=ax,
        log_scale=False,
        vlims=vlims,
    )
    cb.set_label("Normalized PAC (z-score)")
    ax.set_ylabel("Amplitude frequency (Hz)")
    ax.set_xlabel("Phase frequency (Hz)")
    ax.set_xticks(np.arange(0, pac.shape[1]))
    ax.set_xticklabels(np.round(xvec, 1), rotation=90)
    ax.set_yticks(np.arange(0, pac.shape[0]))
    ax.set_yticklabels(np.round(yvec))
    ax.set_title(title)
    # add significant squares
    if mask is not None:
        for i in range(pac.shape[1]):
            for j in range(pac.shape[0]):
                if mask[j, i]:
                    ax.text(i, j, "*", color="k", ha="center", va="center")
    return ax


def plot_point(df, x, y, ax, color="k", marker="o", label=None, plot_asterisk=True):
    """Plot points and errors"""
    ax.errorbar(
        df[x],
        df[y],
        yerr=[
            df[y].values - df["2.5_ci"].values,  # Lower error (Estimate - Lower CI)
            df["97.5_ci"].values - df[y].values,  # Upper error (Upper CI - Estimate)
        ],
        fmt=marker,
        color=color,
    )
    ax.axhline(0, linestyle="--", color="red")
    ax.set_xlabel("Predictors")
    ax.set_ylabel("Beta Coefficients")
    ax.set_xticks(np.arange(df.shape[0]))
    ax.set_xticklabels(df[x], rotation=90)
    # add margins
    ax.set_xlim(-0.5, df.shape[0] - 0.5)
    # add significance bars
    if "P-val" in df.columns:
        for i, predictor in enumerate(df[x].values):
            df_p = df.loc[df[x] == predictor]
            significance_bar(
                df_p["F-stat"].values[0],
                df_p["P-val"].values[0],
                [i - 0.2, i + 0.2],
                [
                    df["97.5_ci"].max() * 1.1,
                    df["97.5_ci"].max() * 1.1,
                ],
                ax,
                plot_asterisk=plot_asterisk,
            )
    ylims = ax.get_ylim()
    ax.set_ylim(ylims[0] * 1.1, ylims[1] * 1.1)
    # ax.set_yticks(
    #    np.linspace(-(df["97.5_ci"].max() * 1.1), df["97.5_ci"].max() * 1.1, 5)
    # )
    return ax
