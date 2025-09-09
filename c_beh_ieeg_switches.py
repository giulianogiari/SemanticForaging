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
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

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

os.chdir(PATH["code"])

from sf_beh import (
    load_beh_data,
    permute_words_order,
    compute_within_across_similarity,
)
from sf_plotting import plot_bar, define_plotting_style, significance_bar, plot_line
from sf_utils import save_test_results


"""
Define variables
"""
SWITCH_METHOD = "simdrop"
MODELS_LIST = [
    "distance_fasttext_300",
    "distance_time",
    "zipf",
    "subtlex",
    f"switch_{SWITCH_METHOD}",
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
df = df.rename(columns={"distance_time": "iti"})
perm = perm.rename(columns={"distance_time": "iti"})
perm.reset_index(drop=True, inplace=True)

"""
Plot one example trial with switches
"""
sub_id = "sub-19"
category = "animali"
repetition = 2
sub_df = df[
    (df["sub_id"] == sub_id)
    & (df["category"] == category)
    & (df["repetition"] == repetition)
]
fig, ax = plt.subplots(1, 1, figsize=(8, 3))
plot_line(
    np.arange(len(sub_df)),
    sub_df["distance_fasttext_300"].values[None, :],
    ax=ax,
    color=np.array([0, 0, 0]),
    error=None,
    label=None,
    smoothing_steps=0,
)
ax.set_xticks(np.arange(len(sub_df))[::5])
ax.set_ylabel("Semantic distance")
ax.set_xlabel("Trial Number")
switch_ind = np.nonzero(sub_df[f"switch_{SWITCH_METHOD}"].values)[0]
ax.scatter(
    switch_ind,
    sub_df["distance_fasttext_300"].values[switch_ind],
    edgecolor=np.array([0, 0, 0]),
    color=np.concatenate(
        [
            np.array(config["COLORS"]["red"][:3]) / 255,
            [np.array(config["COLORS"]["red"][3]) / 100],
        ]
    ),
    label="Switch",
    zorder=2,
)
stay_ind = np.nonzero(sub_df[f"switch_{SWITCH_METHOD}"].values == 0)[0]
ax.scatter(
    stay_ind,
    sub_df["distance_fasttext_300"].values[stay_ind],
    edgecolor=np.array([0, 0, 0]),
    color=np.concatenate(
        [
            np.array(config["COLORS"]["blue"][:3]) / 255,
            [np.array(config["COLORS"]["blue"][3]) / 100],
        ]
    ),
    label="Stay",
    zorder=2,
)
ax.legend()
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_example_trial_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.{FIG_FORMAT}",
    ),
    transparent=True,
)

"""
Plot percentage of switch vs stay trials
"""
fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
y = (
    df.groupby("sub_id")[f"switch_{SWITCH_METHOD}"]
    .mean()
    .reset_index()[f"switch_{SWITCH_METHOD}"]
    .values.mean()
)
ax.bar(
    0,
    y,
    color=np.concatenate(
        [
            np.array(config["COLORS"]["blue"][:3]) / 255,
            [np.array(config["COLORS"]["blue"][3]) / 100],
        ]
    ),
    label="Switch",
    width=1,
)
ax.bar(
    0,
    1 - y,
    bottom=y,
    color=np.concatenate(
        [
            np.array(config["COLORS"]["red"][:3]) / 255,
            [np.array(config["COLORS"]["red"][3]) / 100],
        ]
    ),
    label="Stay",
    width=1,
)
# add text with the percentage
ax.text(0, y / 2, f"{y*100:.1f}%", color="k", ha="center", va="center")
ax.text(0, y + (1 - y) / 2, f"{(1-y)*100:.1f}%", color="k", ha="center", va="center")
ax.set_ylabel("Switch %")
ax.set_xticks([])
ax.spines["top"].set_visible(True)
ax.spines["right"].set_visible(True)
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_switch_percentage_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.{FIG_FORMAT}",
    ),
    transparent=True,
)

"""
Number of switches
"""
n_switches = (
    df.groupby(["sub_id", "repetition", "category"])[f"switch_{SWITCH_METHOD}"]
    .value_counts()
    .reset_index()
)
n_switches = n_switches[n_switches[f"switch_{SWITCH_METHOD}"] == 1].drop(
    columns=[f"switch_{SWITCH_METHOD}"]
)

fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
plot_bar(
    n_switches.groupby("sub_id")["count"].mean().reset_index(),
    x=None,
    y="count",
    ax=ax,
    palette=["#63686E"],
)
ax.set_ylabel("# switches")
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_n_switches_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# does this differ across categories or repetitions?
for variable in ["category", "repetition"]:
    aov = ols(
        f"count ~ C({variable})",
        data=n_switches.groupby(["sub_id", variable])["count"].mean().reset_index(),
    ).fit()
    table = anova_lm(aov, typ=ANOVA_TYPE)
    table.to_csv(
        os.path.join(
            PATH["beh"],
            f"beh_ieeg_n_switches_{variable}_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.csv",
        )
    )

"""
Items per cluster
"""
# count the number of 0s between 1s in the switch column
n_items = pd.DataFrame()
for (sub_id, rep, category), these_events in df.groupby(
    ["sub_id", "repetition", "category"]
):
    cluster_ind = these_events[f"switch_{SWITCH_METHOD}"].eq(0).values
    item_per_cluster = np.array(
        [sum(x) for x in np.split(cluster_ind, np.where(cluster_ind == False)[0])]
    )
    n_items = pd.concat(
        [
            n_items,
            pd.DataFrame(
                {
                    "sub_id": sub_id,
                    "repetition": rep,
                    "category": category,
                    "item": np.mean(item_per_cluster),
                },
                index=[0],
            ),
        ]
    )
n_items = n_items.reset_index(drop=True)
fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
plot_bar(
    n_items.groupby("sub_id")["item"].mean().reset_index(),
    x=None,
    y="item",
    ax=ax,
    palette=["#63686E"],
)
ax.set_ylabel("# items per cluster")
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_items_per_cluster_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# does this differ across categories or repetitions?
for variable in ["category", "repetition"]:
    aov = ols(
        f"item~ C({variable})",
        data=n_items.groupby(["sub_id", variable])["item"].mean().reset_index(),
    ).fit()
    table = anova_lm(aov, typ=2)
    table.to_csv(
        os.path.join(
            PATH["beh"],
            f"beh_ieeg_items_per_cluster_{variable}_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.csv",
        )
    )


"""
Is the distance between words within cluster still correlated with the time between them?
"""
# select either stay or switch trials
tmp = df.loc[df[f"switch_{SWITCH_METHOD}"] == 0]
# compute the correlation between the distance measures
r = (
    tmp.groupby(["sub_id", "category", "repetition"])[["iti", "distance_fasttext_300"]]
    .corr()
    .reset_index()
)
r = r[r["level_3"] == "iti"]
r = r.drop(columns=["level_3", "iti"])
r.rename(columns={"distance_fasttext_300": "r"}, inplace=True)
r["z"] = np.arctanh(r["r"] + 1e-10)

fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
ax = plot_bar(
    r.groupby("sub_id")["z"].mean().reset_index(),
    x=None,
    y="z",
    ax=ax,
    palette=["#63686E"],
)
ax.set_ylabel("Pearson's r")
test_results = stats.ttest_1samp(r.groupby("sub_id")["z"].mean().reset_index()["z"], 0)
ax = significance_bar(
    test_results.statistic,
    test_results.pvalue,
    [-0.2, 0.2],
    [np.max(r.groupby("sub_id")["z"].mean().reset_index()["z"]) * 1.1] * 2,
    ax,
)
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_r_semantic_temporal_distance_stay_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# save t test results as table
save_test_results(
    r.groupby("sub_id")["z"].mean().reset_index()["z"].mean(),
    r.groupby("sub_id")["z"].mean().reset_index()["z"].std(),
    test_results,
    os.path.join(
        PATH["beh"],
        f"beh_ieeg_r_semantic_temporal_distance_stay_{EXCLUDE_TRIALS}_{SWITCH_METHOD}.csv",
    ),
)

"""
Semantic similarity within vs between clusters
"""
# load
similarity = pd.DataFrame()
similarity_perm = pd.DataFrame()
for sub_id in config["EXP_INFO"]["sub_list"]:
    similarity = pd.concat(
        [
            similarity,
            compute_within_across_similarity(
                sub_id,
                is_perm=False,
                switch_method=SWITCH_METHOD,
                exclude_trials=EXCLUDE_TRIALS,
                PATH=PATH,
            ),
        ],
        ignore_index=True,
    )

    similarity_perm = pd.concat(
        [
            similarity_perm,
            compute_within_across_similarity(
                sub_id,
                is_perm=True,
                switch_method=SWITCH_METHOD,
                exclude_trials=EXCLUDE_TRIALS,
                PATH=PATH,
            ),
        ],
        ignore_index=True,
    )


# compute the difference between - within clusters per participant/category/repetition
similarity["repetition"] = similarity["run"] + (similarity["order"] - 1)
similarity_perm["repetition"] = similarity_perm["run"] + (similarity_perm["order"] - 1)
similarity["diff"] = (
    similarity.groupby(["sub_id", "category", "repetition"])["distance"]
    .diff()
    .reset_index()["distance"]
    .values
)
similarity_perm["diff"] = (
    similarity_perm.groupby(["sub_id", "category", "repetition", "i_perm"])["distance"]
    .diff()
    .reset_index()["distance"]
    .values
)

# compute z-score with respect to null distribution per participant/category/repetition
for (sub_id, category, repetition), tmp in similarity.groupby(
    ["sub_id", "category", "repetition"]
):
    # compute z-score for the difference between - within clusters
    m = tmp["diff"].values[1]
    perm_tmp = similarity_perm.loc[
        (similarity_perm["sub_id"] == sub_id)
        & (similarity_perm["category"] == category)
        & (similarity_perm["repetition"] == repetition),
    ]
    similarity.loc[
        tmp.index[1],
        "z_diff",
    ] = (
        m - np.nanmean(perm_tmp["diff"].values)
    ) / np.nanstd(perm_tmp["diff"].values)
    # compute z-score for the distance within and between clusters
    for i, row in tmp.iterrows():
        m_perm = perm_tmp.loc[
            (perm_tmp["is_within"] == row["is_within"]), "distance"
        ].values
        similarity.loc[i, "z_distance"] = (
            row["distance"] - np.nanmean(m_perm)
        ) / np.nanstd(m_perm)

# plot the results of the difference between - within clusters
y = "z_distance"
tmp = similarity.groupby(["sub_id", "is_within"])[y].mean().reset_index()
fig, ax = plt.subplots(1, 1, figsize=(3, 3))
plot_bar(
    tmp,
    x="is_within",
    y=y,
    ax=ax,
    connect_scatter=False,
)
ax.set_xlabel("")
ax.set_ylabel("Semantic distance (z-score)")
test_results = stats.ttest_1samp(
    tmp.loc[tmp["is_within"] == "Within-cluster", y].values
    - tmp.loc[tmp["is_within"] == "Between-cluster", y].values,
    0,
)
significance_bar(
    test_results.statistic,
    test_results.pvalue,
    [0, 1],
    [np.max(tmp[y]) * 1.1] * 2,
    ax,
)
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_distance_between-within_{SWITCH_METHOD}_{EXCLUDE_TRIALS}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# save t test results as table
save_test_results(
    np.mean(
        tmp.loc[tmp["is_within"] == "Within-cluster", y].values
        - tmp.loc[tmp["is_within"] == "Between-cluster", y].values
    ),
    np.std(
        tmp.loc[tmp["is_within"] == "Within-cluster", y].values
        - tmp.loc[tmp["is_within"] == "Between-cluster", y].values
    ),
    test_results,
    os.path.join(
        PATH["beh"],
        f"beh_ieeg_distance_between-within_{SWITCH_METHOD}_{EXCLUDE_TRIALS}.csv",
    ),
)

# plot the results of the difference between - within clusters
y = "z_diff"
tmp = similarity.groupby(["sub_id"])[y].mean().reset_index()
fig, ax = plt.subplots(1, 1, figsize=(3, 3))
plot_bar(
    tmp,
    x=None,
    y=y,
    ax=ax,
    connect_scatter=False,
)
ax.set_xlabel("")
ax.set_ylabel("Semantic distance between - within clusters\n (z-score)")
test_results = stats.ttest_1samp(tmp[y].values, 0)
significance_bar(
    test_results.statistic,
    test_results.pvalue,
    [-0.2, 0.2],
    [np.max(tmp[y]) * 1.1] * 2,
    ax,
)
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"beh_ieeg_distance_between-withinZ_{SWITCH_METHOD}_{EXCLUDE_TRIALS}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# save t test results as table
save_test_results(
    np.mean(tmp[y].values),
    np.std(tmp[y].values),
    test_results,
    os.path.join(
        PATH["beh"],
        f"beh_ieeg_distance_between-withinZ_{SWITCH_METHOD}_{EXCLUDE_TRIALS}.csv",
    ),
)
# does this differ across categories or repetitions?
for variable in ["category", "repetition"]:
    aov = ols(
        f"{y} ~ C({variable})",
        data=similarity.groupby(["sub_id", variable])[y].mean().reset_index(),
    ).fit()
    table = anova_lm(aov, typ=ANOVA_TYPE)
    table.to_csv(
        os.path.join(
            PATH["beh"],
            f"beh_ieeg_similarity_between-withinZ_{variable}_{SWITCH_METHOD}_{EXCLUDE_TRIALS}.csv",
        )
    )


"""
Word frequency as a function of cluster switch
"""

# define here which variable to plot
df_pairwise = pd.DataFrame()
y = "distance_zipf"
# select only the trials around switches
df_tmp = df.copy()
# recode the order
df_tmp["order"] = df_tmp["relative_order_backward"]
df_tmp.loc[df_tmp["relative_order_forward"] == 1, "order"] = 1
df_tmp = df_tmp.loc[
    (df_tmp["order"] == 0)
    | (df_tmp["order"] == -1)
    | (df_tmp["order"] == -2)
    | (df_tmp["order"] == 1)
].reset_index(drop=True)
df_tmp = df_tmp.groupby(["sub_id", "order"])[y].mean().reset_index()
assert len(df_tmp) == 80

# compute anova with factor order
aov = ols(
    f"{y} ~ C(order)",
    data=df_tmp,
).fit()
table = anova_lm(aov, typ=ANOVA_TYPE)
table.to_csv(os.path.join(PATH["beh"], f"beh_ieeg_{y}_anova_{EXCLUDE_TRIALS}.csv"))

fig, ax = plt.subplots(1, 1, figsize=(4, 3))
plot_bar(
    df_tmp,
    x="order",
    y=y,
    ax=ax,
    order=df_tmp["order"].unique(),
    palette=["#63686E"],
)

for i, order in df_tmp.groupby("order"):
    test_results = stats.ttest_1samp(order[y].values, 0)
    significance_bar(
        test_results.statistic,
        test_results.pvalue,
        [i - 0.2 + 2, i + 0.2 + 2],
        [np.max(df_tmp[y].values) * 1.1] * 2,
        ax,
    )
    df_pairwise = pd.concat(
        [
            df_pairwise,
            pd.DataFrame(
                {
                    "order": order.order.values[0],
                    "mean": order[y].mean(),
                    "std": order[y].std(),
                    "t_stat": test_results.statistic,
                    "p_value": test_results.pvalue,
                },
                index=[i],
            ),
        ]
    )
    df_pairwise.to_csv(
        os.path.join(
            PATH["beh"],
            f"beh_ieeg_{y}_pairwise_{EXCLUDE_TRIALS}.csv",
        )
    )

fig.tight_layout()
fig.savefig(
    os.path.join(PATH["fig"], f"frequency_switch_{y}_{EXCLUDE_TRIALS}.{FIG_FORMAT}"),
    transparent=True,
)
