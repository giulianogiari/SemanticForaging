"""
Statistical analysis of frequency representations of the iEEG data.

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
from copy import deepcopy
from scipy import stats
from sf_plotting import define_plotting_style, plot_bar, significance_bar
from sf_utils import save_test_results
from stats_timefrequency import compute_contrast, get_significant_tfr_points
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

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


"""
Collect input
"""
if __name__ == "__main__" and not hasattr(sys, "ps1"):
    parser = argparse.ArgumentParser(
        prog="d_fband",
        description="Statistical analysis of frequency representations of the iEEG data",
    )
    parser.add_argument(
        "FOI",
        help="the frequency of interest",
        choices=["theta", "gamma", "alpha", "beta"],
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
EVENT_ID = "words"
TIME_WIN = "preonset"
SPECTRAL_DATA = "power"
SPECTRAL_METHOD = "morlet"
REMOVE_APERIODIC = "irasa"
CONTRAST_TYPE = "subtraction"
OUTPUT_FORMAT = "roi"
CONTRAST_DATA = "postonset"
OVERLAP_THRESH = 1.5
REFERENCE = "bipolar"
KEEPTRIALS = "yes"
CATEGORY = "all"
REPETITION = "all"
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
AVG_TIME = True
FIG_FORMAT = "png"
FIG_SIZE = (2, 3)
ANOVA_TYPE = 3
# set plotting style
define_plotting_style("paper")


"""
Load data
"""
df_fname = os.path.join(
    PATH["tfr"],
    f"data_{FOI}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.csv",
)

if os.path.exists(df_fname):
    df = pd.read_csv(df_fname)
else:
    spctrm, _, times, freqs = compute_contrast(
        contrast=CONTRAST_DATA,
        event_id=EVENT_ID,
        time_win=TIME_WIN,
        category=CATEGORY,
        PATH=PATH,
        spectral_data=SPECTRAL_DATA,
        output_format=OUTPUT_FORMAT,
        roi=ROI,
        repetition=REPETITION,
        keeptrials=KEEPTRIALS,
        avg_time=False,
        subj_list=SUBJ_LIST,
        reference=REFERENCE,
        spectral_method=SPECTRAL_METHOD,
        remove_aperiodic=REMOVE_APERIODIC,
        contrast_type=CONTRAST_TYPE,
    )

    """
    select frequency band and time window from tfr
    """
    cluster_kwargs = {
        "foi": FOI,
        "event_id": EVENT_ID,
        "time_win": TIME_WIN,
        "contrast_data": CONTRAST_DATA,
        "overlap_thresh": OVERLAP_THRESH,
        "spectral_method": SPECTRAL_METHOD,
        "spectral_data": SPECTRAL_DATA,
        "remove_aperiodic": REMOVE_APERIODIC,
        "tfr_stat": "fdr",
        "freqs": freqs,
        "times": times,
        "PATH": PATH,
    }
    time_inds, freq_inds = get_significant_tfr_points(
        roi=ROI,
        **cluster_kwargs,
    )

    """
    Test frequency band power against baseline
    Compute stats and plot
    """
    df = pd.DataFrame.from_dict(
        {
            SPECTRAL_DATA: np.nanmean(
                spctrm.squeeze()[..., time_inds][:, freq_inds, :], axis=(1, 2)
            ),
            "subject": SUBJ_LIST,
        }
    )
    df.reset_index(drop=True, inplace=True)
    df.to_csv(
        df_fname,
        index=False,
    )

fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
ax = plot_bar(df, None, SPECTRAL_DATA, ax, palette=["#63686E"])
ax.set_ylabel(
    f"Baseline-corrected power ({'dB' if CONTRAST_TYPE == 'subtraction' else 'z-score'})"
)
# ttest between the two time windows
test_results = stats.ttest_1samp(df[SPECTRAL_DATA], 0, alternative="two-sided")
ax = significance_bar(
    test_results.statistic,
    test_results.pvalue,
    [-0.2, 0.2],
    [np.max(df[SPECTRAL_DATA]) * 1.1] * 2,
    ax,
    lw=1,
    plot_asterisk=True,
)
fig.tight_layout()
# Set the figure's background transparency
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"{FOI}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# save
save_test_results(
    df[SPECTRAL_DATA].mean(),
    df[SPECTRAL_DATA].std(),
    test_results,
    os.path.join(
        PATH["tfr"],
        f"ttest_{FOI}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.csv",
    ),
)

"""
Does the observed effect depend on the block/category/baseline?
"""

for data in ["category", "repetition", "roi", "baseline"]:

    if data == "category":
        iteration_dict = {
            "citta": "Cities",
            "animali": "Animals",
            "professioni": "Professions",
        }
    elif data == "baseline":
        iteration_dict = {
            "postonset": "post-onset",
            "postoffset": "post-offset",
            "resting": "rest",
            "silence": "silence",
        }
    elif data == "repetition":
        iteration_dict = {1: "1", 2: "2", 3: "3"}
    elif data == "roi":
        iteration_dict = {
            "Hip": "Hippocampus",
            "LTL": "Lateral Temporal Cortex",
            "precentral": "precentral",
        }

    """ load data """
    df_fname = os.path.join(
        PATH["tfr"],
        f"data_{FOI}_{data}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.csv",
    )
    if os.path.exists(df_fname):
        df = pd.read_csv(df_fname)
    else:
        df = pd.DataFrame()
        for k, v in iteration_dict.items():
            # load data
            spctrm, _, times, freqs = compute_contrast(
                category=k if data == "category" else "all",
                contrast=k if data == "baseline" else CONTRAST_DATA,
                repetition=k if data == "repetition" else "all",
                roi=k if data == "roi" else ROI,
                event_id=EVENT_ID,
                time_win=TIME_WIN,
                PATH=PATH,
                spectral_method=SPECTRAL_METHOD,
                spectral_data=SPECTRAL_DATA,
                output_format=OUTPUT_FORMAT,
                keeptrials=KEEPTRIALS,
                avg_time=False,
                subj_list=SUBJ_LIST,
                reference=REFERENCE,
                remove_aperiodic=REMOVE_APERIODIC,
            )

            # correct subject list
            if k == "citta":
                subj_list = SUBJ_LIST[1:]
            elif k == "precentral":
                subj_list = deepcopy(SUBJ_LIST)
                for x in [
                    "sub-04",
                    "sub-07",
                    "sub-10",
                    "sub-11",
                    "sub-15",
                    "sub-16",
                    "sub-17",
                    "sub-18",
                    "sub-20",
                ]:
                    subj_list.remove(x)
            else:
                subj_list = SUBJ_LIST
            # get the data in the specified frequency bands and time windows
            # select frequency band and average
            foi_power = np.nanmean(
                spctrm.squeeze()[..., time_inds][:, freq_inds, :], axis=(1, 2)
            )
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        {
                            data: [k] * len(foi_power),
                            "frequency": [FOI] * len(foi_power),
                            SPECTRAL_DATA: foi_power,
                            "subject": subj_list,
                        }
                    ),
                ]
            )
        df.reset_index(drop=True, inplace=True)
        df.to_csv(df_fname, index=False)

    # plot the data
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    plot_bar(
        df=df,
        x=data,
        y=SPECTRAL_DATA,
        ax=ax,
        order=list(iteration_dict.keys()),
        palette=["#63686E"],
    )
    ax.set_ylabel(
        f"Baseline-corrected power ({'dB' if CONTRAST_TYPE == 'subtraction' else 'z-score'})"
    )
    if data != "repetition" and data != "roi":
        ax.set_xticklabels([iteration_dict[cat._text] for cat in ax.get_xticklabels()])
    fig.tight_layout()

    if data == "roi":
        # ttest between the rois
        for i, r in enumerate(["LTL", "precentral"]):
            if r == "precentral":
                df_tmp = df.loc[(df["roi"] == "precentral") | (df["roi"] == "Hip")]
                # select only the subjects that have values in both roi
                df_tmp = df_tmp.groupby("subject").filter(lambda x: len(x) == 2)
            else:
                df_tmp = df.loc[(df["roi"] == r) | (df["roi"] == "Hip")]
            test_results = stats.ttest_rel(
                df_tmp.loc[df_tmp["roi"] == "Hip", SPECTRAL_DATA],
                df_tmp.loc[df_tmp["roi"] == r, SPECTRAL_DATA],
                alternative="two-sided",
            )
            significance_bar(
                test_results.statistic,
                test_results.pvalue,
                [0, i + 1],
                [np.max(df[SPECTRAL_DATA]) * (i + 1.2)] * 2,
                ax,
                lw=1,
                plot_asterisk=True,
            )
            save_test_results(
                np.mean(
                    df_tmp.loc[df_tmp["roi"] == "Hip", SPECTRAL_DATA].values
                    - df_tmp.loc[df_tmp["roi"] == r, SPECTRAL_DATA].values
                ),
                np.std(
                    df_tmp.loc[df_tmp["roi"] == "Hip", SPECTRAL_DATA].values
                    - df_tmp.loc[df_tmp["roi"] == r, SPECTRAL_DATA].values
                ),
                test_results,
                os.path.join(
                    PATH["tfr"],
                    f"{FOI}_ttest_roi_Hip{r}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.csv",
                ),
            )
    else:
        """anova"""
        df[data] = df[data].astype("category")
        formula = f"{SPECTRAL_DATA} ~ C({data})"
        model = ols(formula, data=df).fit()
        aov_table = anova_lm(model, typ=ANOVA_TYPE)
        aov_table.to_csv(
            os.path.join(
                PATH["tfr"],
                f"anova_{FOI}_{data}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.csv",
            )
        )
        f = aov_table.loc[aov_table.index == f"C({data})", "F"].values[0]
        p = aov_table.loc[aov_table.index == f"C({data})", "PR(>F)"].values[0]
        significance_bar(
            f,
            p,
            [0 - 0.2, len(iteration_dict) - 1 + 0.2],
            [np.max(df[SPECTRAL_DATA]) * 1.1] * 2,
            ax,
            lw=1,
            plot_asterisk=True,
        )
        if aov_table["PR(>F)"].values[0] < 0.05:
            # post-hoc Tukey HSD
            mc = pairwise_tukeyhsd(df[SPECTRAL_DATA], df[data])
            pd.DataFrame(data=mc.summary()[1:], columns=mc.summary()[0]).to_csv(
                os.path.join(
                    PATH["tfr"],
                    f"pairwise_{FOI}_{data}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}_anovamc.csv",
                )
            )

    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"{FOI}_{data}_{ROI}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{CONTRAST_DATA}_{CONTRAST_TYPE}_{OUTPUT_FORMAT}.{FIG_FORMAT}",
        ),
        transparent=True,
    )
