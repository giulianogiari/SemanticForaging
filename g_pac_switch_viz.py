"""
Visualization of the switch interaction between time windows

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mne.stats import fdr_correction, permutation_cluster_1samp_test
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

"""
Load settings
"""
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
PATH = config["PATH"]

os.chdir(PATH["code"])

from sf_beh import load_beh_data, match_trials_metadata
from sf_pac import load_pac
from sf_plotting import (
    define_plotting_style,
    plot_bar,
    plot_comodulogram,
    plot_image,
    plot_line,
    significance_bar,
)

"""
Define variables
"""
EVENT_ID = "words"
REFERENCE = "bipolar"
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
PATH = config["PATH"]
FIG_FORMAT = "pdf"
PAC_METHOD = "pac"
SPECTRAL_METHOD = "hilbert"
IDPAC = (2, 1, 4)
N_PERM = 200
OUTPUT_FORMAT = "roi"
FIG_SIZE = (3, 4)

# set plotting style
define_plotting_style("paper")


# %% switch x time window in hip
roi_list = ["Hip"]
time_win_list = ["preonset", "postonset"]
models_list = ["switch"]

# Load data
df_fname = os.path.join(
    PATH["pac"],
    f"{EVENT_ID}_{'-'.join(time_win_list)}_{'-'.join(roi_list)}_{''.join([str(x) for x in IDPAC])}_pac.csv",
)

df = pd.read_csv(df_fname)

df = df.loc[
    (df["relative_order_backward"] == -1) | (df["relative_order_backward"] == 0)
].reset_index(drop=True)

"""Plot"""
fig, ax = plt.subplots(1, 1, figsize=(3, 4))
plot_bar(
    df=df.groupby(["subject", "time_win", "switch"])["pac"].mean().reset_index(),
    x="time_win",
    y="pac",
    hue="switch",
    order=["preonset", "postonset"],
    ax=ax,
)
ax.set_ylabel("Phase-amplitude coupling (z-score)")
ax.set_xlabel("Time window")
fig.tight_layout()
fig.savefig(os.path.join(PATH["fig"], f"pac_switch_time_win.{FIG_FORMAT}"), dpi=300)

# %% temporal distance in LTL
time_win_list = ["preonset"]
roi_list = ["LTL"]
models_list = ["distance_time"]

# Load data
df_fname = os.path.join(
    PATH["pac"],
    f"{EVENT_ID}_{'-'.join(time_win_list)}_{'-'.join(roi_list)}_{''.join([str(x) for x in IDPAC])}_pac.csv",
)

df = pd.read_csv(df_fname)

df = df.loc[
    (df["relative_order_backward"] == -1) | (df["relative_order_backward"] == 0)
].reset_index(drop=True)

""" median split within subject """
metric = "distance_time"
for sub_id in config["EXP_INFO"]["sub_list"]:
    # select the data of this subject
    sub_df = df.loc[df["subject"] == sub_id]
    # compute median of the metric
    median_score = sub_df[metric].median()

    # assign low and high based on position with respect to the median
    df.loc[sub_df.index, "median_split"] = np.where(
        sub_df[metric] >= median_score, "high", "low"
    )


df_avg = df.groupby(["subject", "median_split"])["pac"].mean().reset_index()
fig, ax = plt.subplots(1, 1, figsize=(3, 4))
plot_bar(df_avg, x="median_split", y="pac", ax=ax, palette=["#63686E"])
ax.set_xlabel("Temporal distance")
fig.tight_layout()
fig.savefig(os.path.join(PATH["fig"], f"pac_mediansplit-{metric}_LTL.{FIG_FORMAT}"))
