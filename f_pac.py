"""
Statistical analysis of Phase-amplitude coupling of the iEEG data.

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
from mne.stats import permutation_cluster_1samp_test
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
from sf_pac import load_pac, compute_features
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
ROI_LIST = ["Hip", "precentral"]
REFERENCE = "bipolar"
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
if "precentral" in ROI_LIST:
    SUBJ_LIST.remove("sub-04")
    SUBJ_LIST.remove("sub-07")
    SUBJ_LIST.remove("sub-10")
    SUBJ_LIST.remove("sub-11")
    SUBJ_LIST.remove("sub-15")
    SUBJ_LIST.remove("sub-16")
    SUBJ_LIST.remove("sub-17")
    SUBJ_LIST.remove("sub-18")
    SUBJ_LIST.remove("sub-20")
PATH = config["PATH"]
FIG_FORMAT = "png"
PAC_METHOD = "pac"
SPECTRAL_METHOD = "hilbert"
OVERLAP_THRESH = 1.5
CATEGORY = "all"
IDPAC = (2, 1, 4)
N_PERM = 200
OUTPUT_FORMAT = "roi"
FIG_SIZE = (3, 4)
M_COMP = "cluster"

# set plotting style
define_plotting_style("paper")

"""
Load data
"""
EVENT_DICT = {
    "preonset": ["words", [-1, 0], "preonset", "all", []],
    "postonset": ["words", [0, 1], "postonset", "all", []],
}


df = pd.DataFrame()
z = []
for event, (event_id, toi, time_win, select_trials, models_list) in EVENT_DICT.items():
    print(f"Loading data for {event}...")
    for sub_id in SUBJ_LIST:
        electrodes, pac, f_pha, f_amp, metadata = load_pac(
            sub_id,
            event_id,
            toi=toi,
            time_win=time_win,
            roi_list=ROI_LIST,
            output_format="roi",
            reference=REFERENCE,
            PATH=PATH,
            pac_method=PAC_METHOD,
            idpac=IDPAC,
            n_perm=N_PERM,
            spectral_method=SPECTRAL_METHOD,
            select_trials=select_trials,
            models_list=models_list,
            overlap_thresh=OVERLAP_THRESH,
        )
        # average over trials
        pac = pac.mean(-1)
        z.append(pac)
        # in cases where event and event_id are the same these wont have any effect
        # otherwise it will be used to identify the event
        electrodes["event_name"] = event
        df = pd.concat([df, electrodes])
df.reset_index(drop=True, inplace=True)
z = np.array(z).squeeze()


"""
statistical test and plot
"""
for i, event_name in enumerate(df["event_name"].unique()):
    # get the data
    ind = df[df["event_name"] == event_name].index.values
    this_z = z[ind, ...]
    toi = EVENT_DICT[event_name][1]
    # stats and correction

    t_obs, clusters, clusters_pv, H0 = permutation_cluster_1samp_test(
        this_z,
        n_permutations=10_000,
        t_power=1,
        tail=0,
        n_jobs=-1,
        seed=427391028,
        out_type="mask",
    )
    mask = np.zeros_like(t_obs)
    if any(clusters_pv <= 0.05):
        for c, p_val in zip(clusters, clusters_pv):
            if p_val <= 0.05:
                mask[c] = 1
    pd.DataFrame(
        {"cluster": np.arange(len(clusters_pv)), "p_value": clusters_pv},
        index=np.arange(len(clusters_pv)),
    ).to_csv(
        os.path.join(
            PATH["pac"],
            f"pac_clusters_{event_name}-{REFERENCE}-{'+'.join(ROI_LIST)}-"
            f"{str(OVERLAP_THRESH).replace('.', '')}-{''.join([str(x) for x in IDPAC])}"
            f"-{toi[0]}to{toi[1]}"
            f"-{N_PERM}-{SPECTRAL_METHOD}-{PAC_METHOD}.csv",
        ),
        index=False,
    )

    # plot
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    ax = plot_comodulogram(
        ax,
        this_z.mean(0).squeeze(),
        f_pha,
        f_amp,
        mask.squeeze(),
        f"{'+'.join(ROI_LIST)}: {event_name}",
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"pac_comodulogram_{'+'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_{event_name}_{M_COMP}_{SPECTRAL_METHOD}.{FIG_FORMAT}",
        ),
        transparent=True,
    )
    # save mask for further analysis
    np.savez_compressed(
        os.path.join(
            config["PATH"]["pac"],
            f"{event_name}-{REFERENCE}-{'+'.join(ROI_LIST)}-{str(OVERLAP_THRESH).replace('.', '')}-"
            f"{''.join([str(x) for x in IDPAC])}-{toi[0]}to{toi[1]}"
            f"-{N_PERM}-{SPECTRAL_METHOD}-{PAC_METHOD}",
        ),
        mask=mask,
        f_pha=f_pha,
        f_amp=f_amp,
    )

""" pairwise comparison """
if len(list(EVENT_DICT.keys())) > 1:
    # get the data
    ind = df[df["event_name"] == list(EVENT_DICT.keys())[0]].index.values
    this_z = z[ind, ...]
    for i, time_win in enumerate(list(EVENT_DICT.keys())[1:]):
        ind = df[df["event_name"] == time_win].index.values
        other_z = z[ind, ...]
        # stats and correction
        t_obs, clusters, clusters_pv, H0 = permutation_cluster_1samp_test(
            this_z - other_z,
            n_permutations=1_000,
            t_power=1,
            tail=0,
            n_jobs=-1,
            seed=427391028,
            out_type="mask",
        )
        mask = np.zeros_like(t_obs)
        if any(clusters_pv < 0.05):
            for c, p_val in zip(clusters, clusters_pv):
                if p_val < 0.05:
                    mask[c] = 1
            pd.DataFrame(
                {
                    f"cluster_{i}": clusters_pv[i]
                    for i in range(len(clusters_pv))
                    if clusters_pv[i] <= 0.05
                },
                index=np.arange(sum(clusters_pv <= 0.05)),
            ).to_csv(
                os.path.join(
                    PATH["pac"],
                    f"pac_clusters_{event_name}-{REFERENCE}-{'+'.join(ROI_LIST)}-"
                    f"{str(OVERLAP_THRESH).replace('.', '')}-{''.join([str(x) for x in IDPAC])}"
                    f"-{toi[0]}to{toi[1]}"
                    f"-{N_PERM}-{SPECTRAL_METHOD}-{PAC_METHOD}.csv",
                ),
                index=False,
            )
        # plot
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        ax = plot_comodulogram(
            ax,
            np.mean(this_z - other_z, 0).squeeze(),
            f_pha,
            f_amp,
            mask.squeeze(),
            f"{'+'.join(ROI_LIST)}: {list(EVENT_DICT.keys())[0]} > {time_win}",
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                PATH["fig"],
                f"pac_comodulogram_vs{time_win}_{'+'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_{event_id}_{SPECTRAL_METHOD}.{FIG_FORMAT}",
            ),
            transparent=True,
        )
