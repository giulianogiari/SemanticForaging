"""
Get the percentage of rejected trials based on ied detection using different thresholds.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys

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

import mne
import numpy as np
import pandas as pd
import tqdm
from scipy import signal
from sf_plotting import plot_bar, define_plotting_style


def _detect_ied(raw_env, raw_filt_env, sfreq, threshold=3):
    """
    Detect interictal epileptiform discharges (IEDs) based on Gelinas et al., 2016 Nature Medicine.
    The method consists of:
    i) filtering the data between 25 and 80 Hz, envelope extracting and rectifying it

    Parameters
    ----------
    x: np.ndarray
        Data.
    sfreq: int
        Sampling frequency.

    Returns
    -------

    """

    def _find_events(x, threshold):
        baseline = np.median(x, axis=1, keepdims=True) * threshold
        return x > baseline

    # iii) define events above threshold in filtered and unfiltered signal
    filtered_mask = _find_events(raw_filt_env, threshold)
    unfiltered_mask = _find_events(raw_env, threshold)

    # iv) keep only events that are above threshold in both filtered and unfiltered data
    ied_mask = np.int32(filtered_mask) + np.int32(unfiltered_mask) == 2

    # collapse across channels, defining with ied events even if only one channel has the event
    ied_events = np.nonzero(np.any(ied_mask, axis=0))[0]

    if len(ied_events) == 0:
        return pd.DataFrame(columns=["onset", "duration", "trial_type", "category"])
    else:
        # group consecutive samples
        ied_groups = np.split(ied_events, np.where(np.diff(ied_events) != 1)[0] + 1)

        # make table with starting time and end of the ied events
        onsets = np.array([g[0] / sfreq for g in ied_groups])
        offsets = np.array([g[-1] / sfreq for g in ied_groups])

        return pd.DataFrame.from_dict(
            {
                "onset": onsets,
                "duration": offsets - onsets,
                "trial_type": "artifact",
                "category": "IED",
            }
        )


N_RUNS = 2
LPFREQ = 150
THRESHOLDS = np.arange(3, 6 + 1, 1)

out_fname = os.path.join(PATH["code"], "utils", "ied_percentage.csv")

if os.path.exists(out_fname):
    df = pd.read_csv(out_fname)
else:
    df = pd.DataFrame(
        columns=[
            "sub_id",
            "run",
            "type",
            "threshold",
            "ied_percentage",
            "percentage_overlap",
        ]
    )

    for sub_id in config["EXP_INFO"]["sub_list"]:

        # Define paths
        bids_path = os.path.join(PATH["bids"], sub_id, "ieeg")

        for run in range(1, N_RUNS + 1):
            # Define output filename
            raw_fname = os.path.join(
                PATH["pre"], f"{sub_id}_task-foraging_run-0{run}_raw.fif.gz"
            )

            # LOAD and PREPROCESS DATA
            print(f"\nProcessing {raw_fname}...")
            print(f"Applying low pass filter at {LPFREQ} Hz...")
            print("Keeping only good channels based on artifact inspection.")

            # Load info about channels
            channels = pd.read_csv(
                os.path.join(
                    bids_path, f"{sub_id}_task-foraging_run-0{run}_channels.tsv"
                ),
                delimiter="\t",
            )
            electrodes = pd.read_csv(
                os.path.join(bids_path, f"{sub_id}_electrodes.tsv"), delimiter="\t"
            )

            # Read raw data
            raw = mne.io.read_raw_brainvision(
                os.path.join(bids_path, f"{sub_id}_task-foraging_run-0{run}_ieeg.vhdr"),
                preload=True,
            )

            # Check order consistency between channels and electrodes table
            assert np.array_equal(raw.ch_names, channels.name)
            assert np.array_equal(raw.ch_names, electrodes.name)

            # Select good channels
            good_indices = channels.status == "good"
            raw.pick(list(channels.name[good_indices].values))
            channels = channels.loc[good_indices]
            electrodes = electrodes.loc[good_indices]

            # Apply filters
            raw.filter(l_freq=None, h_freq=LPFREQ)
            # notch filter at freqs+-0.5 Hz
            # https://github.com/mne-tools/mne-python/blob/maint/1.6/mne/filter.py#L1634
            raw.notch_filter(freqs=np.arange(50, LPFREQ + 1, 50), notch_widths=1)

            # adding annotations about bad data segments, if present
            events = pd.read_csv(
                os.path.join(
                    PATH["bids"],
                    sub_id,
                    "ieeg",
                    f"{sub_id}_task-foraging_run-0{run}_events.tsv",
                ),
                delimiter="\t",
            )

            total_time = raw.times[-1]

            if "artifact" in events["trial_type"].unique():
                print("\nAdding annotations based on previously defined artifacts.")
                artifacts = events[events["trial_type"] == "artifact"]

                # compute percentage of bad data
                bad_duration = np.sum([row.duration for i, row in artifacts.iterrows()])
                bad_perc = bad_duration / total_time

                df = pd.concat(
                    [
                        df,
                        pd.DataFrame(
                            {
                                "sub_id": sub_id,
                                "run": run,
                                "type": "manual",
                                "threshold": np.nan,
                                "ied_percentage": bad_perc,
                                "percentage_overlap": 1,
                            },
                            index=[0],
                        ),
                    ],
                )
            else:
                df = pd.concat(
                    [
                        df,
                        pd.DataFrame(
                            {
                                "sub_id": sub_id,
                                "run": run,
                                "type": "manual",
                                "threshold": np.nan,
                                "ied_percentage": 0,
                                "percentage_overlap": 1,
                            },
                            index=[0],
                        ),
                    ],
                )

            """
            run automatic detection with different thresholds
            """
            # i) get the raw data as array, compute envelope and rectify
            raw_env = abs(signal.hilbert(raw.get_data()))

            # ii) filter, envelope and rectify the raw data
            data_filt = mne.filter.filter_data(
                raw.get_data(), raw.info["sfreq"], 25, 80
            )
            raw_filt_env = abs(signal.hilbert(data_filt))

            for threshold in tqdm.tqdm(THRESHOLDS):
                ied_df = _detect_ied(
                    raw_env, raw_filt_env, raw.info["sfreq"], threshold=threshold
                )

                # compute percentage of bad data
                bad_duration = np.sum(ied_df["duration"])
                bad_perc = bad_duration / total_time

                # compute percentage of overlap with manual annotations
                if "artifact" in events["trial_type"].unique():
                    artifacts = events[events["trial_type"] == "artifact"]
                    overlap = 0
                    for i, row in ied_df.iterrows():
                        for j, row_art in artifacts.iterrows():
                            if row.onset < row_art.onset < row.onset + row.duration:
                                overlap += (row.onset + row.duration) - row_art.onset
                    overlap_perc = overlap / total_time
                else:
                    overlap_perc = 0

                df = pd.concat(
                    [
                        df,
                        pd.DataFrame(
                            {
                                "sub_id": sub_id,
                                "run": run,
                                "type": "automatic",
                                "threshold": threshold,
                                "ied_percentage": bad_perc,
                                "percentage_overlap": overlap_perc,
                            },
                            index=[0],
                        ),
                    ],
                )

    df.to_csv(out_fname, index=False)

# replace na in theshold column with 0
df["threshold"] = df["threshold"].fillna(0)

df_avg = (
    df.drop(["type", "run"], axis=1)
    .groupby(["sub_id", "threshold"])
    .mean()
    .reset_index()
)

df_select = df_avg.loc[
    np.any([df_avg["threshold"].values == x for x in [0, 3, 4, 5, 6]], axis=0)
].reset_index(drop=True)

import seaborn as sns
import matplotlib.pyplot as plt

define_plotting_style()

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
plot_bar(df=df_select, x="threshold", y="ied_percentage", ax=ax)
# # plot the mean
# df_avg.groupby("threshold")["ied_percentage"].mean().reset_index().plot(
#     x="threshold", y="ied_percentage", ax=ax, color="k", lw=2, legend=False
# )
# ax.set_title("IED percentage as a function of threshold")
ax.set_xticks(np.arange(0, len(df_select.threshold.unique()), 1))
ax.set_xticklabels(["RM", *df_select.threshold.unique()[1:]])
ax.set_xlabel("Threshold")
ax.set_ylabel("IED Percentage")
fig.savefig(os.path.join(PATH["fig"], "ied_percentage.pdf"))

# compute difference with respect to threshold RM
df_rm = df_select[df_select["threshold"] == 0]
df_rm = df_rm.rename(columns={"ied_percentage": "ied_percentage_rm"})
# replicate the rm row for each threshold
df_select = df_select.merge(df_rm[["sub_id", "ied_percentage_rm"]], on="sub_id")
df_select["ied_percentage_diff"] = (
    df_select["ied_percentage"] - df_select["ied_percentage_rm"]
)

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
plot_bar(df=df_select, x="threshold", y="ied_percentage_diff", ax=ax)
ax.set_title("IED percentage difference with respect to RM as a function of threshold")
ax.set_xticks(np.arange(0, len(df_select.threshold.unique()), 1))
ax.set_xticklabels(["RM", *df_select.threshold.unique()[1:]])
ax.set_xlabel("Threshold")
ax.set_ylabel("IED Percentage Difference")
fig.savefig(os.path.join(PATH["fig"], "ied_percentage_diff.pdf"))
