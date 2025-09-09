"""
Visualization of the distance effects

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

if not os.path.exists(os.path.join(PATH["lme"], "e_lme_pow")):
    os.makedirs(os.path.join(PATH["lme"], "e_lme_pow"))

from sf_lme import fit_lme, save_tables, backward_elimination
from sf_plotting import define_plotting_style, plot_bar
from stats_timefrequency import load_tfrs, get_significant_tfr_points

define_plotting_style("paper")

"""
Collect input
"""
if __name__ == "__main__" and not hasattr(sys, "ps1"):
    parser = argparse.ArgumentParser(
        prog="e_distance_viz",
        description="Visualization of the mixed model effect",
    )
    parser.add_argument(
        "FOI",
        help="the frequency of interest",
        choices=["theta", "alpha", "beta", "gamma"],
    )
    parser.add_argument(
        "ROI",
        help="the region of interest",
        choices=["Hip", "LTL"],
    )
    FOI = parser.parse_args().FOI
    ROI = parser.parse_args().ROI
else:
    FOI = "theta"
    ROI = "Hip"

"""
Define variables
"""
SPECTRAL_DATA = "power"
SPECTRAL_METHOD = "morlet"
REMOVE_APERIODIC = "irasa"
EVENT_ID = "words"
TIME_WIN = "preonset"
CONTRAST_DATA = "postonset"
TFR_STAT = "fdr"
REFERENCE = "bipolar"
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
FIG_FORMAT = "pdf"
AVG_TIME = False
TRANSFORM_DATA = "rank-inverse"
SWITCH = None
OVERLAP_THRESH = 1.5
BOOT_CI = False
PERM = False
MAXIMAL = True  # add random slopes
MODELS_LIST = ["distance_fasttext_300", "distance_time", "switch", "zipf"]
AX_LABELS = {
    "distance_fasttext_300": "semantic\ndistance",
    "distance_time": "temporal\ndistance",
    "switch": "switch",
    "zipf": "linguistic\nfrequency",
}
PLOT_ASTERISK = True

for foi, metric in zip(["theta"], ["distance_fasttext_300"]):
    """
    Load the data
    """
    df_fname = os.path.join(
        PATH["tfr"],
        f"pow_{foi}_desc-{EVENT_ID}-{TIME_WIN}-{SPECTRAL_DATA}-{SPECTRAL_METHOD}-{ROI}-"
        f"{REMOVE_APERIODIC}-{CONTRAST_DATA}-{str(OVERLAP_THRESH).replace('.', '')}-{AVG_TIME}.csv",
    )

    df = pd.read_csv(df_fname)

    """ select only the switch points """
    if SWITCH == "select":
        df = df.loc[
            (df["relative_order_backward"] == -1) | (df["relative_order_backward"] == 0)
        ].reset_index(drop=True)
    elif SWITCH == "remove":
        df = df.loc[df["switch"] != 1].reset_index(drop=True)

    """ median split within subject """
    for sub_id in config["EXP_INFO"]["sub_list"]:
        # select the data of this subject
        sub_df = df.loc[df["subject"] == sub_id]
        # compute median of the metric
        median_score = sub_df[metric].median()

        # assign low and high based on position with respect to the median
        df.loc[sub_df.index, "median_split"] = np.where(
            sub_df[metric] >= median_score, "high", "low"
        )
        # compute z-score of the power values
        df.loc[sub_df.index, "z"] = (sub_df["pow"] - sub_df["pow"].mean()) / sub_df[
            "pow"
        ].std()

    # group by subject and median split and average power

    y = "pow"
    df_avg = df.groupby(["subject", "median_split"])[y].mean().reset_index()
    fig, ax = plt.subplots(1, 1, figsize=(3, 4))
    plot_bar(df_avg, x="median_split", y=y, ax=ax, palette=["#63686E"])
    ax.set_xlabel(
        "Semantic distance"
        if metric == "distance_fasttext_300"
        else "Temporal distance"
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(PATH["fig"], f"pow-{foi}_mediansplit-{metric}_{y}.{FIG_FORMAT}")
    )
