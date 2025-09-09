"""
Compute descriptive statistics of the behavioral data

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from sf_beh import load_beh_data
from sf_plotting import define_plotting_style, plot_bar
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

if not os.path.exists(PATH["fig"]):
    os.makedirs(PATH["fig"])

"""
Define variables
"""
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
MODELS_LIST = ["distance_time"]
TRANSLATION_DICT = {
    "animali": "animals",
    "citta": "cities",
    "professioni": "professions",
}
EXCLUDE_TRIALS = True
ANOVA_TYPE = 3
FIG_FORMAT = "pdf"
define_plotting_style("paper")

"""
Load the behavioral data of all subjects
"""
df = pd.DataFrame()
for sub_id in SUBJ_LIST:
    events = load_beh_data(
        sub_id, PATH, models_list=MODELS_LIST, exclude_trials=EXCLUDE_TRIALS
    )
    df = pd.concat([df, events], axis=0)
df.reset_index(drop=True, inplace=True)

"""
Compute and plot descriptive statistics of the behavioral data
"""

for variable, color in zip(["word", "distance_time"], [["#63686E"], ["#63686E"]]):
    """Average number of words and irt"""
    if variable == "word":
        word_counts = (
            df.groupby(["sub_id", "category", "repetition"])[variable]
            .count()
            .reset_index()
        )
    else:
        word_counts = (
            df.groupby(["sub_id", "category", "repetition"])[variable]
            .mean()
            .reset_index()
        )
    word_counts = word_counts.groupby("sub_id")[variable].mean().reset_index()
    # plot the average number of words and irt
    fig, ax = plt.subplots(1, 1, figsize=(2, 3))
    plot_bar(word_counts, x=None, y=variable, ax=ax, palette=color)
    ax.set_xticks([])
    ax.set_ylabel("# Words" if variable == "word" else "Inter-word interval (s)")
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"beh_ieeg_{variable}_descriptive_{EXCLUDE_TRIALS}.{FIG_FORMAT}",
        ),
        transparent=True,
    )

    for k in ["category", "repetition"]:
        """Number of words per category"""
        # average number of words per k
        if variable == "word":
            word_counts = (
                df.groupby(["sub_id", "repetition", "category"])[variable]
                .count()
                .reset_index()
            )
            word_counts = (
                word_counts.groupby(["sub_id", k])[variable].mean().reset_index()
            )
        else:
            word_counts = (
                df.groupby(["sub_id", "repetition", "category"])[variable]
                .mean()
                .reset_index()
            )
            word_counts = (
                word_counts.groupby(["sub_id", k])[variable].mean().reset_index()
            )
        # compute anova for the number of words per k
        aov = ols(f"{variable} ~ C({k})", data=word_counts).fit()
        table = anova_lm(aov, typ=ANOVA_TYPE)
        table.to_csv(
            os.path.join(PATH["beh"], f"beh_ieeg_{variable}_{k}_{EXCLUDE_TRIALS}.csv")
        )

        # plot the number of words per category
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        plot_bar(word_counts, x=k, y=variable, ax=ax, palette=color)
        ax.set_ylabel("# Words" if variable == "word" else "Inter-word interval (s)")
        ax.set_xlabel(k.title() if k == "category" else "Run")
        ax.set_xticks(range(len(word_counts[k].unique())))
        if k == "category":
            ax.set_xticklabels(
                [TRANSLATION_DICT[k].title() for k in word_counts["category"].unique()]
            )
        else:
            ax.set_xticklabels(word_counts[k].unique())
        fig.tight_layout()
        # show the results of the post-hoc test
        fig.savefig(
            os.path.join(
                PATH["fig"], f"beh_ieeg_{variable}_{k}_{EXCLUDE_TRIALS}.{FIG_FORMAT}"
            ),
            transparent=True,
        )
