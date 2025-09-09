"""
Statistical analysis of time-frequency representations (TFRs) of the data.

Author: Giuliano Giari
        @giulianogiari
        github.com/giulianogiari
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import signal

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
sys.path.append(PATH["code"])

from sf_plotting import define_plotting_style, plot_image, plot_line
from stats_timefrequency import compute_tfr_stats, get_significant_tfr_points

if __name__ == "__main__" and not hasattr(sys, "ps1"):

    # Parse input arguments
    args = argparse.ArgumentParser()
    args.add_argument(
        "--roi", type=str, default="Hip", help="Region of interest (Hip or LTL)"
    )
    args = args.parse_args()
    ROI = args.roi
else:
    ROI = "Hip"

"""
Define variables
"""
EVENT_ID = "words"
TIME_WIN = "preonset"
CONTRAST_DATA = "postonset"
SPECTRAL_DATA = "power"
SPECTRAL_METHOD = "morlet"
CONTRAST_TYPE = "subtraction"
OUTPUT_FORMAT = "roi"
STAT_TEST = "fdr"
REFERENCE = "bipolar"
NORMALIZATION = None
KEEPTRIALS = "yes"
CATEGORY = "all"
REPETITION = "all"
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
PATH = config["PATH"]
AVG_TIME = False
OVERLAP_THRESH = 1.5
FIG_FORMAT = "pdf"
REMOVE_APERIODIC = "irasa"
# set plotting style
define_plotting_style("paper")

"""
Compute stats
"""
t_obs, mask, p, times, freqs, tfr_array = compute_tfr_stats(
    EVENT_ID,
    TIME_WIN,
    subj_list=SUBJ_LIST,
    contrast=CONTRAST_DATA,
    stat_test=STAT_TEST,
    PATH=PATH,
    output_format=OUTPUT_FORMAT,
    roi=ROI,
    category=CATEGORY,
    repetition=REPETITION,
    spectral_data=SPECTRAL_DATA,
    overlap_thresh=OVERLAP_THRESH,
    spectral_method=SPECTRAL_METHOD,
    contrast_type=CONTRAST_TYPE,
    keeptrials=KEEPTRIALS,
    reference=REFERENCE,
    avg_time=AVG_TIME,
    remove_aperiodic=REMOVE_APERIODIC,
    normalization=NORMALIZATION,
)

"""
Plot stats
"""
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax, cb = plot_image(
    t_obs,
    times,
    freqs,
    mask=mask,
    ax=ax,
    cmap="RdBu_r",
    vlims=[-10, 10],
    log_scale=True if SPECTRAL_METHOD == "morlet" else False,
)
cb.set_label("t-score")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title(f"{ROI}: {TIME_WIN} - {CONTRAST_DATA}")
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"tfr_stats_{EVENT_ID}_{TIME_WIN}_{ROI}_{CONTRAST_DATA}_{CONTRAST_TYPE}_"
        f"{CATEGORY}_{REPETITION}_{str(OVERLAP_THRESH).replace('.', '')}_"
        f"{SPECTRAL_METHOD}_{SPECTRAL_DATA}_{REMOVE_APERIODIC}_{STAT_TEST}.{FIG_FORMAT}",
    ),
    transparent=True,
)
# plt.close(fig)

"""
Plot time course in the frequency band of interest
"""


def jackknife(data, times, negative_peak=False):
    assert data.ndim == 2
    n_subjects = data.shape[0]
    peak_distribution = []
    for i in range(n_subjects):
        # get the bootstrapped data
        jack_data = data[np.arange(n_subjects) != i, ...]
        if negative_peak:
            jack_data *= -1
        # get the peak power
        peak_ind = signal.find_peaks(jack_data.mean(0))[0]
        if len(peak_ind) > 1:
            peak_ind = peak_ind[np.argmax(jack_data.mean(0)[peak_ind])]
        peak_distribution.append(times[peak_ind])
    return np.array(peak_distribution)


foi_list = ["theta", "gamma", "alpha", "beta"]

palette = sns.color_palette("husl", len(foi_list))

peaks_dict = {k: [] for k in ["frequency", "peak", "sd", "ci_low", "ci_high"]}
fig, ax = plt.subplots(1, 1, figsize=(8, 3))
for i_foi, foi_name in enumerate(foi_list):
    # get the data of this frequency band
    _, foi_ind = get_significant_tfr_points(
        foi_name,
        EVENT_ID,
        TIME_WIN,
        ROI,
        CONTRAST_DATA,
        OVERLAP_THRESH,
        SPECTRAL_METHOD,
        SPECTRAL_DATA,
        REMOVE_APERIODIC,
        STAT_TEST,
        PATH,
        stat_results=(mask, t_obs),
        freqs=freqs,
        times=times,
        direction="negative" if ROI == "LTL" and foi_name == "gamma" else None,
    )
    f_power = tfr_array[:, foi_ind, :].mean(1)
    # save array for later
    # np.save(os.path.join(PATH['tfr'], f'{ROI}_{foi_name}_power.npy'), to_plot)
    # plot
    plot_line(
        times,
        f_power,
        error="sem",
        ax=ax,
        color=np.array(palette[i_foi]),
        label=foi_name,
        smoothing_steps=0,
    )
    # use jackknife to find the peak
    peaks = jackknife(
        f_power,
        times,
        negative_peak=True if (foi_name == "alpha" or foi_name == "beta") else False,
    )
    ci = np.percentile(peaks, [2.5, 97.5])
    # plot peak power
    peak_ind = np.argmin(abs(abs(times) - abs(np.mean(peaks))))
    ax.plot(
        times[peak_ind],
        f_power[:, peak_ind].mean(0),
        "o",
        color=np.array(palette[i_foi]),
    )
    # plot error bar horizontally
    ax.errorbar(
        times[peak_ind],
        f_power[:, peak_ind].mean(0),
        xerr=np.array([[abs(times[peak_ind] - ci[0]), abs(times[peak_ind] - ci[1])]]).T,
        color=np.array(palette[i_foi]),
        capsize=5,
    )
    # store data
    peaks_dict["frequency"].append(foi_name)
    peaks_dict["peak"].append(times[peak_ind])
    peaks_dict["sd"].append(np.std(peaks))
    peaks_dict["ci_low"].append(ci[0])
    peaks_dict["ci_high"].append(ci[1])
ax.legend()
ax.set_xlim(-1, 0)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Baseline-corrected power (dB)")
ax.hlines(0, -1, 0, linestyle="--", color="gray")
fig.tight_layout()
fig.savefig(
    os.path.join(
        PATH["fig"],
        f"tfr_stats_{EVENT_ID}_{TIME_WIN}_{str(OVERLAP_THRESH).replace('.', '')}_{ROI}_"
        f"{CONTRAST_DATA}_{SPECTRAL_METHOD}_{SPECTRAL_DATA}_{CONTRAST_TYPE}_{STAT_TEST}_timeseries.{FIG_FORMAT}",
    ),
    transparent=True,
)

peaks_df = pd.DataFrame(peaks_dict)
peaks_df.to_csv(
    os.path.join(
        PATH["tfr"],
        f"tfr_stats_{EVENT_ID}_{TIME_WIN}_{str(OVERLAP_THRESH).replace('.', '')}_{ROI}_"
        f"{CONTRAST_DATA}_{SPECTRAL_METHOD}_{SPECTRAL_DATA}_{CONTRAST_TYPE}_{STAT_TEST}_"
        f"{REMOVE_APERIODIC}_{KEEPTRIALS}_timeseries_bandpeaks.csv",
    ),
    index=False,
)
