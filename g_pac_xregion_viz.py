"""
Visualize the results of the mixed model across regions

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

sys.path.append(PATH["code"])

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
TIME_WIN = "preonset"
ROI_LIST = ["Hip+LTL", "LTL+Hip"]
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
models_list = ["switch", "combination"]

"""
Load the data
"""
df_fname = os.path.join(
    PATH["pac"],
    f"{EVENT_ID}_{TIME_WIN}_{'-'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_pac.csv",
)
df = pd.read_csv(df_fname)

df = df.loc[
    (df["relative_order_backward"] == -1) | (df["relative_order_backward"] == 0)
].reset_index(drop=True)

# average
df_avg = df.groupby(["subject", "combination", "switch"])["pac"].mean().reset_index()

"""
Plot
"""
fig, ax = plt.subplots(1, 1, figsize=(3, 4))
plot_bar(
    df=df_avg,
    x="combination",
    y="pac",
    hue="switch",
    ax=ax,
)
ax.set_ylabel("Phase-amplitude coupling (z-score)")
ax.set_xlabel("Combination")
fig.tight_layout()
fig.savefig(
    os.path.join(PATH["fig"], f"pac_xregion_switch_combination.{FIG_FORMAT}"), dpi=300
)

fig, ax = plt.subplots(1, 1, figsize=(3, 4))
plot_bar(
    df=df_avg.groupby(["subject", "combination"])["pac"].mean().reset_index(),
    x="combination",
    y="pac",
    ax=ax,
)
ax.set_ylabel("Phase-amplitude coupling (z-score)")
ax.set_xlabel("Combination")
fig.tight_layout()
fig.savefig(os.path.join(PATH["fig"], f"pac_xregion_combination.{FIG_FORMAT}"), dpi=300)
