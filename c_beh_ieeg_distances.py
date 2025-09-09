"""
Quantify participants' behavior in the semantic foraging task based on semantic similarity

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import json
import pandas as pd
import sys
from sf_beh import (
    load_beh_data,
    permute_words_order,
)
from sf_plotting import plot_bar, define_plotting_style, significance_bar
from sf_utils import save_test_results
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

"""
Load settings
"""
if sys.platform == "linux":
    config = json.load(
        open(
            "/mnt/storage/tier2/ROBBOT-extra/Projects/SemanticForaging/code/analysis/sf_config.json"
        )
    )
    config["PATH"] = config["PATH"]["SERVER"]
elif sys.platform == "darwin":
    config = json.load(
        open("/Volumes/Projects/SemanticForaging/code/analysis/sf_config.json")
    )
    config["PATH"] = config["PATH"]["MAC"]
PATH = config["PATH"]

"""
Define variables
"""
SWITCH_METHOD = "simdrop"
MODELS_LIST = [
    "distance_fasttext_300",
    "distance_fasttext_1",
    "distance_fasttext_2",
    "distance_fasttext_3",
    "distance_time",
    "distance_subtlex",
    "distance_length",
    "distance_wnpath",
]
EXCLUDE_TRIALS = True
ANOVA_TYPE = 3
FIG_FORMAT = "pdf"
FIG_SIZE = (2, 3)
define_plotting_style("paper")

"""
Load data and compute switches
"""
df = pd.DataFrame()
perm = pd.DataFrame()
for sub_id in config["EXP_INFO"]["sub_list"]:
    # load data and compute switches
    events = load_beh_data(
        sub_id, PATH, models_list=MODELS_LIST, exclude_trials=EXCLUDE_TRIALS
    )
    df = pd.concat([df, events.copy()])
    # permute data
    sub_perm = permute_words_order(
        sub_id,
        PATH=PATH,
        n_perm=1000,
        switch_method=SWITCH_METHOD,
        models_list=MODELS_LIST,
        exclude_trials=EXCLUDE_TRIALS,
    )
    perm = pd.concat([perm, sub_perm])
df.reset_index(drop=True, inplace=True)
perm.reset_index(drop=True, inplace=True)

"""
Which semantic distance correlates better with the inter-trial interval?
"""
columns = {
    "distance_fasttext_300": "SemDist300d",
    "distance_fasttext_1": "SemDist1d",
    "distance_fasttext_2": "SemDist2d",
    "distance_fasttext_3": "SemDist3d",
    "distance_subtlex": "FreqDist",
    "distance_length": "LengthDist",
    "distance_wnpath": "WordnetPathDist",
}
r = pd.DataFrame()
for (sub_id, category, repetition), events in df.groupby(
    ["sub_id", "category", "repetition"]
):
    for column in columns.keys():
        r = pd.concat(
            [
                r,
                pd.DataFrame(
                    {
                        "sub_id": sub_id,
                        "category": category,
                        "distance": events["distance_time"].corr(events[column]),
                        "distance_name": column,
                    },
                    index=[0],
                ),
            ]
        )
r.reset_index(drop=True, inplace=True)
# sort the dataframe by the correlation coefficient (average across subjects)
r_avg = (
    r.groupby("distance_name")["distance"]
    .mean()
    .reset_index()
    .sort_values(by="distance", ascending=False)
)
r_avg.reset_index(drop=True, inplace=True)

# show the results separately for 300d
this_r = (
    r.loc[r["distance_name"] == "distance_fasttext_300"]
    .groupby(["sub_id"])["distance"]
    .mean()
    .reset_index()
)
fig, ax = plt.subplots(1, 1, figsize=(2, 3))
ax = plot_bar(
    this_r,
    x=None,
    y="distance",
    ax=ax,
    palette=["#63686E"],
)
ax.set_ylabel("Correlation with ITI")
t, p = stats.ttest_1samp(this_r["distance"], 0)
significance_bar(t, p, [-0.2, 0.2], [np.max(this_r["distance"]) * 1.1] * 2, ax)
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_r_sem-tem_distance_300d_{EXCLUDE_TRIALS}.{FIG_FORMAT}",
    ),
    transparent=True,
)


# show the results, first overall then separated by category
for category in ["all", "animali", "professioni", "citta"]:
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    if category == "all":
        this_r = r.groupby(["sub_id", "distance_name"])["distance"].mean().reset_index()
    else:
        this_r = (
            r[r["category"] == category]
            .groupby(["sub_id", "distance_name"])["distance"]
            .mean()
            .reset_index()
        )
    ax = plot_bar(
        this_r,
        x="distance_name",
        y="distance",
        ax=ax,
        order=r_avg["distance_name"],
        palette=["#63686E"],
    )
    ax.set_ylabel("Corrleation with ITI")
    ax.set_xlabel("Distance measure")
    ax.set_xticks(range(len(r_avg)))
    ax.set_title(category.title() if category != "all" else None)
    # set as tick names the column values corresponding to the keys
    ax.set_xticklabels(
        [columns[x] for x in r_avg["distance_name"]], rotation=45, ha="center"
    )
    """ compare all against 0"""
    for i, row in r_avg.iterrows():
        these_r = this_r[this_r["distance_name"] == row["distance_name"]][
            "distance"
        ].values
        test_results = stats.ttest_1samp(these_r, 0)
        significance_bar(
            test_results.statistic,
            test_results.pvalue,
            [i - 0.2, i + 0.2],
            [np.max(this_r["distance"]) * 1.1] * 2,
            ax,
        )
        save_test_results(
            these_r.mean(),
            these_r.std(),
            test_results,
            os.path.join(
                PATH["beh"],
                f"beh_ieeg_r_sem-tem_distance_{category}_{row['distance_name']}_{EXCLUDE_TRIALS}.csv",
            ),
        )
    """ compare semdist300d against the others"""
    output = {
        k: [] for k in ["predictor1", "predictor2", "t", "p", "df", "ci_low", "ci_high"]
    }
    for i, row in r_avg.iterrows():
        if row["distance_name"] == "distance_fasttext_300":
            continue
        test_results = stats.ttest_rel(
            this_r[this_r["distance_name"] == "distance_fasttext_300"][
                "distance"
            ].values,
            this_r[this_r["distance_name"] == row["distance_name"]]["distance"].values,
        )
        output["predictor1"].append("distance_fasttext_300")
        output["predictor2"].append(row["distance_name"])
        output["t"].append(test_results.statistic)
        output["p"].append(test_results.pvalue)
        output["df"].append(test_results.df)
        output["ci_low"].append(test_results.confidence_interval(0.975)[0])
        output["ci_high"].append(test_results.confidence_interval(0.975)[1])
    # correct for multiple comparisons
    output["p_corr"] = multipletests(output["p"], method="bonferroni")[1]
    output = pd.DataFrame(output)
    output.to_csv(
        os.path.join(
            PATH["beh"],
            f"beh_ieeg_r_sem-tem_distance_{category}_fasttext_300_{EXCLUDE_TRIALS}.csv",
        ),
        index=False,
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"beh_ieeg_r_sem-tem_distance_{category}_{EXCLUDE_TRIALS}.{FIG_FORMAT}",
        ),
        transparent=True,
    )

"""
Is the similarity of the words sequence said by participants different from chance?
"""
# compute the mean similarity of the words sequence
# for each participant and repetition
distance = (
    df.groupby(["sub_id", "foraging_period"])["distance_fasttext_300"]
    .mean()
    .reset_index()
)
# same for permutations
distance_perm = (
    perm.groupby(["sub_id", "foraging_period", "i_perm"])["distance_fasttext_300"]
    .mean()
    .reset_index()
)
# compute z-score with respect to permutations per participant
for (sub_id, foraging_period), tmp in distance.groupby(["sub_id", "foraging_period"]):
    m = tmp["distance_fasttext_300"].values[0]
    m_perm = distance_perm.loc[
        (distance_perm["sub_id"] == sub_id)
        & (distance_perm["foraging_period"] == foraging_period),
        "distance_fasttext_300",
    ].values
    distance.loc[
        (distance["sub_id"] == sub_id)
        & (distance_perm["foraging_period"] == foraging_period),
        "z",
    ] = (m - m_perm.mean()) / m_perm.std()

# plot the results
fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
plot_bar(
    distance.groupby("sub_id")["z"].mean().reset_index(),
    x=None,
    y="z",
    ax=ax,
    palette=["#63686E"],
)
ax.set_ylabel("Semantic distance (z-score)")
test_results = stats.ttest_1samp(
    distance.groupby("sub_id")["z"].mean().reset_index()["z"], 0
)
significance_bar(
    test_results.statistic,
    test_results.pvalue,
    [-0.2, 0.2],
    [np.max(distance["z"]) * 1.2] * 2,
    ax,
)
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"], f"beh_ieeg_sequence_distance_{EXCLUDE_TRIALS}.{FIG_FORMAT}"
    ),
    transparent=True,
)
# save t test results as table
save_test_results(
    distance.groupby("sub_id")["z"].mean().reset_index()["z"].mean(),
    distance.groupby("sub_id")["z"].mean().reset_index()["z"].std(),
    test_results,
    os.path.join(PATH["beh"], f"beh_ieeg_sequence_distance_{EXCLUDE_TRIALS}.csv"),
)
# does this differ across categories or repetitions?
# add info about category and repetition to the distance dataframe
distance = distance.merge(
    df[["sub_id", "foraging_period", "category", "repetition"]].drop_duplicates(),
    on=["sub_id", "foraging_period"],
    how="left",
)
for variable in ["category", "repetition"]:
    aov = ols(
        f"z ~ C({variable})",
        data=distance.groupby(["sub_id", variable])["z"].mean().reset_index(),
    ).fit()
    table = anova_lm(aov, typ=ANOVA_TYPE)
    table.to_csv(
        os.path.join(
            PATH["beh"], f"beh_ieeg_sequence_distance_{variable}_{EXCLUDE_TRIALS}.csv"
        )
    )
