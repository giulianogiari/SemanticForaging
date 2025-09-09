"""
Control analyses on Theta-Gamma Phase amplitude coupling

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
import seaborn as sns
from scipy import stats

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

from sf_plotting import significance_bar
from sf_pac import compute_features
from sf_utils import save_test_results

# %% analysis of oscillatory features

ROI = "Hipp"
FIG_FORMAT = "png"
OVERLAP_THRESH = 1.5
REFERENCE = "bipolar"
EVENT_DICT = {
    "preonset": ["words", [-1, 0], "preonset", "all", []],
    "postonset": ["words", [0, 1], "postonset", "all", []],
}
# load theta waveform features computed using the bycycle package
df = pd.DataFrame()
for sub_id in config["EXP_INFO"]["sub_list"]:
    for event_info in list(EVENT_DICT.values()):
        sub_df = compute_features(
            sub_id,
            event_info[0],
            event_info[2],
            PATH,
            roi=ROI,
            overlap_thresh=OVERLAP_THRESH,
            reference=REFERENCE,
            foi_dict={"theta": [3, 7.2]},
        )
        sub_df["time_win"] = event_info[2]
        df = pd.concat([df, sub_df], axis=0)

# stats and plot
fig, ax = plt.subplots(1, 2, figsize=(4, 3), sharey=True)
for i_f, feature in enumerate(["time_rdsym", "time_ptsym"]):

    df_avg = df.groupby(["sub_id", "time_win"])[feature].mean().reset_index()

    sns.boxplot(data=df_avg, y=feature, x="time_win", ax=ax[i_f])
    sns.stripplot(
        data=df_avg,
        y=feature,
        x="time_win",
        ax=ax[i_f],
        color="black",
        alpha=0.5,
        jitter=0.2,
    )
    ax[i_f].hlines(
        0.5, -0.5, len(EVENT_DICT) - 0.5, color="red", linestyle="--", lw=0.5
    )

    # test against 50
    for i, time_win in enumerate(EVENT_DICT.keys()):
        this_df = df_avg[df_avg["time_win"] == time_win]
        test_results = stats.ttest_1samp(this_df[feature].values, 0.5)
        significance_bar(
            test_results.statistic,
            test_results.pvalue,
            [i - 0.2, i + 0.2],
            [df_avg[feature].max() * 1.005] * 2,
            ax[i_f],
        )
        save_test_results(
            this_df[feature].mean(),
            this_df[feature].std(),
            test_results,
            os.path.join(PATH["pac"], f"bycycle_{ROI}_{feature}_{time_win}.csv"),
        )

    # test between
    if len(EVENT_DICT) > 1:

        test_results = stats.ttest_rel(
            df_avg.loc[
                df_avg["time_win"] == list(EVENT_DICT.keys())[0], feature
            ].values,
            df_avg.loc[
                df_avg["time_win"] == list(EVENT_DICT.keys())[1], feature
            ].values,
        )
        significance_bar(
            test_results.statistic,
            test_results.pvalue,
            [-0.2, 1.2],
            [df_avg[feature].max() * 1.008, df_avg[feature].max() * 1.008],
            ax[i_f],
        )
        save_test_results(
            np.mean(
                df_avg.loc[
                    df_avg["time_win"] == list(EVENT_DICT.keys())[0], feature
                ].values
                - df_avg.loc[
                    df_avg["time_win"] == list(EVENT_DICT.keys())[1], feature
                ].values
            ),
            np.std(
                df_avg.loc[
                    df_avg["time_win"] == list(EVENT_DICT.keys())[0], feature
                ].values
                - df_avg.loc[
                    df_avg["time_win"] == list(EVENT_DICT.keys())[1], feature
                ].values
            ),
            test_results,
            os.path.join(
                PATH["pac"],
                f"bycycle_{ROI}_{feature}_{'+'.join(list(EVENT_DICT.keys()))}.csv",
            ),
        )
    ax[i_f].set_ylabel("asymmetry score")
    ax[i_f].set_title("rise-decay\nasymmetry" if i_f == 0 else "peak-trough\nasymmetry")
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"bycycle_theta_{ROI}.{FIG_FORMAT}",
    ),
    dpi=300,
)

# %% correlate theta power with pac
# load pac df
EVENT_ID = "words"
TIME_WIN_LIST = ["preonset"]
REFERENCE = "bipolar"
ROI_LIST = ["Hip"]
PAC_METHOD = "pac"
IDPAC = (2, 1, 4)
df_fname = os.path.join(
    PATH["pac"],
    f"{EVENT_ID}_{'-'.join(TIME_WIN_LIST)}_{'-'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_pac.csv",
)
df_pac = pd.read_csv(df_fname)
df_pac.rename({"name": "channel"}, inplace=True, axis=1)

# load power df
ROI = "Hip"
TIME_WIN = "preonset"
CONTRAST_DATA = "postonset"
SPECTRAL_DATA = "power"
SPECTRAL_METHOD = "morlet"
REMOVE_APERIODIC = "irasa"
CONTRAST_TYPE = "subtraction"
REFERENCE = "bipolar"
AVG_TIME = False
OVERLAP_THRESH = 1.5

for FOI in ["theta", "gamma"]:
    df_fname = os.path.join(
        PATH["tfr"],
        f"pow_{FOI}_desc-{EVENT_ID}-{TIME_WIN}-{SPECTRAL_DATA}-{SPECTRAL_METHOD}-{ROI}-"
        f"{REMOVE_APERIODIC}-{CONTRAST_DATA}-{str(OVERLAP_THRESH).replace('.', '')}-{AVG_TIME}.csv",
    )
    if FOI == "theta":
        df_pow = pd.read_csv(df_fname).rename({"pow": "pow_theta"}, axis=1)
    else:
        df_pow["pow_gamma"] = pd.read_csv(df_fname, usecols=["pow"]).values

if "+" in ROI_LIST[0]:
    df = df_pac.copy()
    # replicate the channel power for all the instances of that same channel in the pac df
    for i, row in df_pow.iterrows():
        ind = df.loc[
            (df["name_seed"] == row.channel) & (df["i_trl"] == row.i_trl)
        ].index
        for k in ["pow_theta", "pow_gamma"]:
            df.loc[ind, k] = row[k]
else:

    # check correspondance between dataframes
    assert all(
        [all(df_pow[k] == df_pac[k]) for k in ["subject", "i_trl", "trl_id", "channel"]]
    )
    # merge the dfs
    df = df_pow.copy()
    df["pac"] = df_pac["pac"]


for foi in ["theta", "gamma"]:
    # correlation using all data points
    r, p = stats.pearsonr(df[f"pow_{foi}"].values, df["pac"].values)

    fig, ax = plt.subplots(figsize=(6, 6))
    sns.regplot(data=df, x=f"pow_{foi}", y="pac", ax=ax)
    # ax.scatter(df_pow["pow"], df_pow["pac"], alpha=0.5)
    ax.set_xlabel(f"{foi} power (dB)")
    ax.set_ylabel("PAC (zscore)")
    ax.set_title(f"Pearson r={r:.2f}, p={p:.3f}")
    fig.savefig(
        os.path.join(PATH["fig"], f"pow-{foi}-{ROI}_pac_scatter.{FIG_FORMAT}"), dpi=300
    )

    # correlation using average per subject
    df_avg = df.groupby("subject").agg({f"pow_{foi}": "mean", "pac": "mean"})
    r, p = stats.pearsonr(df_avg[f"pow_{foi}"].values, df_avg["pac"].values)
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.regplot(
        data=df_avg,
        x=f"pow_{foi}",
        y="pac",
        ax=ax,
    )
    ax.set_xlabel(f"{foi} power (dB)")
    ax.set_ylabel("PAC (zscore)")
    ax.set_title(f"Pearson r={r:.2f}, p={p:.3f}")
    fig.savefig(
        os.path.join(PATH["fig"], f"pow-{foi}-{ROI}_pac_scatter_subj.{FIG_FORMAT}"),
        dpi=300,
    )
