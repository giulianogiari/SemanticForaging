"""
Preprocessing functions for iEEG data.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import glob
import json
import os
import re
import sys

import mne
import numpy as np
import pandas as pd
from sf_beh import _exclude_overlap, load_beh_data, match_trials_metadata
from typing import Union


def preprocessing(sub_id, PATH={}, lpfreq=150, n_runs=2) -> None:
    """
    Preprocess the iEEG data.

    Parameters
    ----------
    sub_id: str
        Subject ID.
    PATH: dict
        Dictionary containing file paths. Defaults to {}.
    lpfreq: int
        Low pass filter frequency in Hz. Defaults to 249.
    n_runs: int
        Number of runs. Defaults to 2.

    Returns
    -------
    None
        Saves the data in the preprocessed folder.

    """

    # Define paths
    bids_path = os.path.join(PATH["bids"], sub_id, "ieeg")

    for run in range(1, n_runs + 1):
        # Define output filename
        raw_fname = os.path.join(
            PATH["pre"], f"{sub_id}_task-foraging_run-0{run}_raw.fif.gz"
        )

        if not os.path.exists(PATH["pre"]):
            os.makedirs(PATH["pre"])

        if not os.path.exists(raw_fname):
            # LOAD and PREPROCESS DATA
            print(f"\nProcessing {raw_fname}...")
            print(f"Applying low pass filter at {lpfreq} Hz...")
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
            raw.filter(l_freq=None, h_freq=lpfreq)
            # notch filter at freqs+-0.5 Hz
            # https://github.com/mne-tools/mne-python/blob/maint/1.6/mne/filter.py#L1634
            raw.notch_filter(freqs=np.arange(50, lpfreq + 1, 50), notch_widths=1)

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
            if "artifact" in events["trial_type"].unique():
                print("\nAdding annotations based on previously defined artifacts.")
                artifacts = events[events["trial_type"] == "artifact"]
                annotations = mne.Annotations(
                    onset=artifacts["onset"].values,
                    duration=artifacts["duration"].values,
                    description="bad",
                )
                raw.set_annotations(annotations)

            # add participant info
            raw.info["subject_info"] = {"his_id": sub_id}
            # Save data
            raw.save(raw_fname, overwrite=True)
            channels.to_csv(
                os.path.join(
                    PATH["pre"], f"{sub_id}_task-foraging_run-0{run}_channels.tsv"
                ),
                sep="\t",
                index=False,
            )
            electrodes.to_csv(
                os.path.join(PATH["pre"], f"{sub_id}_electrodes.tsv"),
                sep="\t",
                index=False,
            )

        else:
            print(f"\n{raw_fname} already exists. Skipping.")


def rereference(epochs, electrodes, reference="bipolar") -> tuple:
    """
    Re-reference the iEEG data based on selected reference scheme.

    Parameters
    ----------
    epochs: mne.Epochs
        Epochs object containing the data.
    electrodes: pd.DataFrame
        DataFrame containing information about the electrodes.
    reference: str, optional
        Reference type. One of 'unipolar', 'bipolar'. Defaults to 'bipolar'.

    Returns
    -------
    epochs: mne.Epochs
        Epochs object containing the re-referenced data.
    electrodes: pd.DataFrame
        DataFrame containing information about the electrodes.

    """
    assert reference == "bipolar"
    # Re-reference
    electrodes_bipolar = {
        k: []
        for k in [
            "name",
            "custom_region",
            "region",
            "hemisphere",
            "group",
        ]
    }
    anode, catode = [], []
    for ch_name in epochs.info["ch_names"]:
        # use regular expression to separate the channel name from the number
        shaft, number = [x for x in re.split(r"(\d+)", ch_name) if not x == ""]
        # check if there is a channel in the same shaft but a higher number
        if f"{shaft}{int(number) + 1}" in epochs.info["ch_names"]:
            # define other channel name
            other_name = f"{shaft}{int(number) + 1}"

            # check if the other channel is labeled as a different brain region, if so, skip
            if (
                electrodes.loc[electrodes.name == ch_name, "region"].values[0]
                != electrodes.loc[electrodes.name == other_name, "region"].values[0]
            ) and (
                electrodes.loc[electrodes.name == other_name, "region"].values[0]
                != "Wm"
            ):
                continue
            else:
                # append the bipolar channel name
                electrodes_bipolar["name"].append(f"{ch_name}-{other_name}")
                electrodes_bipolar["custom_region"].append(
                    electrodes.loc[electrodes.name == ch_name, "custom_region"].values[
                        0
                    ]
                )
                electrodes_bipolar["region"].append(
                    electrodes.loc[electrodes.name == ch_name, "region"].values[0]
                )
                electrodes_bipolar["hemisphere"].append(
                    electrodes.loc[electrodes.name == ch_name, "hemisphere"].values[0]
                )
                electrodes_bipolar["group"].append(
                    electrodes.loc[electrodes.name == ch_name, "group"].values[0]
                )
                # append the anode and catode
                anode.append(ch_name)
                catode.append(other_name)
    # re-reference the data
    epochs = mne.set_bipolar_reference(
        epochs.load_data(), anode=anode, cathode=catode, drop_refs=True
    )
    # drop channels that are not bipolar
    epochs.drop_channels(
        [ch_name for ch_name in epochs.info["ch_names"] if "-" not in ch_name]
    )
    assert epochs.ch_names == electrodes_bipolar["name"]
    electrodes = pd.DataFrame.from_dict(electrodes_bipolar)

    return epochs, electrodes


def create_epochs(
    sub_id,
    event_id,
    time_win,
    edge_time=0.5,
    PATH={},
    n_runs=2,
    resamplefs=500,
    overlap_thresh=1.5,
    epochs_kwargs={
        "baseline": None,
        "decim": 1,
        "reject_by_annotation": False,
        "preload": False,
        "proj": False,
        "detrend": None,
        "reject": None,
    },
) -> None:
    """
    Create epochs from the raw data.

    Parameters
    ----------
    sub_id: str or np.str_
        Subject ID.
    event_id: str or np.str_
        Event ID, one of 'words', 'resting', 'silence'
    time_win: str or np.str_
        Time reference. one of 'onset', 'offset'
    edge_time: float
        Time to include at the edge of the epochs. Defaults to .5.
    PATH: dict, optional
        Dictionary containing file paths. Defaults to {}.
    n_runs: int, optional
        Number of runs. Defaults to 2.
    resamplefs: int, optional
        Sampling frequency for resampling. Defaults to 500 Hz

    """

    # Assert input
    assert isinstance(sub_id, (str, np.str_))
    assert isinstance(event_id, (str, np.str_))
    assert isinstance(time_win, (str, np.str_))
    assert isinstance(edge_time, float)

    # Define file names and check for existence
    out_fname = os.path.join(
        PATH["epo"], f"{sub_id}_task-foraging_desc-{event_id}-{time_win}"
    )

    if not os.path.exists(PATH["epo"]):
        os.makedirs(PATH["epo"])

    if os.path.exists(f"{out_fname}_epo.fif.gz"):
        print(f"\n{out_fname}_epo.fif.gz already exists. Skipping.")
        return None

    # define time limits based on the event and time_win
    if event_id == "words":
        tlim = [-1, 0] if "pre" in time_win else [0, 1]
    else:
        tlim = [0.5, 1.5]
    tlim = [tlim[0] - edge_time, tlim[1] + edge_time]

    # Process the data
    epochs_list, events_tbl_list = [], []
    for run in range(1, n_runs + 1):
        # Load data
        raw = mne.io.read_raw_fif(
            f"{PATH['pre']}{sub_id}_task-foraging_run-0{run}_raw.fif.gz",
            preload=True,
        )

        # Read events
        print(f"\nReading {event_id} events.")
        if event_id == "resting":
            event_fname = os.path.join(
                PATH["bids"],
                sub_id,
                "ieeg",
                f"{sub_id}_task-foraging_run-0{run}_events.tsv",
            )
            events_tbl = pd.read_table(event_fname, delimiter="\t")
            events_tbl = events_tbl[events_tbl["trial_type"] == "resting"].reset_index(
                drop=True
            )
            events_tbl["run"] = run
            events_tbl["order"] = np.arange(1, len(events_tbl) + 1)
            events_tbl["repetition"] = events_tbl["run"]
            events_tbl["isgood"] = 1
        elif event_id == "silence":
            event_fname = os.path.join(
                PATH["beh"],
                f"{sub_id}_task-foraging_run-0{run}_desc-silence_events.csv",
            )
            events_tbl = pd.read_table(event_fname, sep=",")
            events_tbl["isgood"] = 1
        else:
            events_tbl = load_beh_data(sub_id, PATH, exclude_trials=False)
            # select the trials of this run
            events_tbl = events_tbl[events_tbl["run"] == run]

        # Cut silence periods in segments of length "tlim"
        if event_id != "words":
            t_dur = 1 + edge_time * 2
            orig_events_tbl = events_tbl.copy()
            events_tbl = pd.DataFrame(
                columns=[
                    "run",
                    "order",
                    "category",
                    "onset",
                    "duration",
                    "repetition",
                    "isgood",
                ]
            )
            for i, row in orig_events_tbl.iterrows():
                # Get the windows
                segments_onsets = np.arange(row.onset, row.onset + row.duration, t_dur)
                segments_times = np.column_stack(
                    (segments_onsets, segments_onsets + t_dur)
                )
                # Keep only the complete segments
                to_keep = np.all(segments_times <= row.onset + row.duration, axis=1)
                segments_times = segments_times[to_keep, :]
                # Keep only the amount possible. This is to double-check
                # that the last one is not going over the limit
                events_tbl = pd.concat(
                    [
                        events_tbl,
                        pd.DataFrame(
                            {
                                "run": row.run,
                                "order": row.order,
                                "category": row.category,
                                "onset": segments_times[:, 0],
                                "duration": np.diff(segments_times, axis=1)[:, 0],
                                "repetition": row.run + (row.order - 1),
                                "isgood": row.isgood,
                            }
                        ),
                    ]
                )
            events_tbl.reset_index(drop=True, inplace=True)
            events_tbl["trl_id"] = np.arange(1, len(events_tbl) + 1)

        # Cut trials
        print(f"\nDefine epochs between {tlim[0]} and {tlim[1]} s in {time_win}.")
        onset = (
            events_tbl["onset"].values
            if "onset" in time_win
            else events_tbl["onset"].values + events_tbl["duration"].values
        )
        events = np.column_stack(
            [
                np.round(onset * raw.info["sfreq"]),
                np.zeros(len(events_tbl), dtype=int),
                events_tbl["category"].astype("category").cat.codes,
            ]
        )
        # remove trials that, based on our time limits, would be outside the recording
        # to_keep = np.logical_and(raw.times[0] < onset, onset + 1.5 < raw.times[-1])
        if sub_id == "sub-05" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 92  # preonset
        elif sub_id == "sub-09" and event_id == "words":
            to_remove = np.any(
                [events_tbl.i_trl.values == x for x in [179, 180]], axis=0
            )  # postoffset, postonset
        elif sub_id == "sub-11" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 362  # postonset
        elif sub_id == "sub-12" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 250  # postonset
        elif sub_id == "sub-18" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 264  # postonset
        elif sub_id == "sub-20" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 258  # postonset
        elif sub_id == "sub-03" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 265  # postoffset
        elif sub_id == "sub-21" and event_id == "words":
            to_remove = events_tbl.i_trl.values == 189  # postoffset
        else:
            to_remove = np.zeros(len(events_tbl), dtype=bool)
        events = events[~to_remove]
        events_tbl = events_tbl.loc[~to_remove].reset_index(drop=True)
        events_tbl_list.append(events_tbl)

        # create epochs from the raw object
        epochs = mne.Epochs(
            raw,
            tmin=tlim[0],
            tmax=tlim[1],
            events=np.int32(events),
            event_id={
                k: v
                for k, v in zip(
                    events_tbl["category"],
                    events_tbl["category"].astype("category").cat.codes,
                )
            },
            **epochs_kwargs,
        )
        assert np.min(epochs.times) == np.min(tlim)
        assert np.max(epochs.times) == np.max(tlim)
        # Add trial info
        epochs.metadata = events_tbl

        if len(raw.annotations) > 0:
            # check wheter the times defined in the annotations are within the epochs
            # and set them to be rejected based on
            # https://github.com/mne-tools/mne-python/blob/maint/1.6/mne/io/base.py#L525
            sfreq = epochs._raw.info["sfreq"]
            for ind in range(len(epochs.events)):
                event_samp = epochs.events[ind, 0]
                # here we define the start and stop of the segment to check
                # we set it to 1.5 seconds before the event and 1.5 seconds after
                # to make sure that we include the event for both pre- and post- onset
                start = int(round(event_samp - overlap_thresh * sfreq))
                start -= raw.first_samp
                stop = start + overlap_thresh * sfreq
                # reject_tmin and tmax correspond to start and stop
                reject = epochs._raw._check_bad_segment(
                    int(start),
                    int(stop),
                    epochs.picks,
                    int(start),
                    int(stop),
                    reject_by_annotation=True,
                )
                if isinstance(reject, str):
                    epochs.metadata.loc[ind, "isgood"] = 0
                    print(
                        f"\nExcluding epoch {ind} because of overlapping annotations."
                    )
        epochs_list.append(epochs)

    # Combine epochs
    epochs = mne.concatenate_epochs(epochs_list, add_offset=True)

    # Downsample the data
    epochs = epochs.decimate(epochs.info["sfreq"] / resamplefs)

    # Save the trialinfo table as a separate file
    epochs.metadata.reset_index(drop=True, inplace=True)
    if event_id != "words":
        epochs.metadata["i_trl"] = np.arange(1, len(epochs.metadata) + 1)
    epochs.metadata.to_csv(f"{out_fname}_trialinfo.csv", index=False)
    # Save the update events table
    events_tbl = pd.concat(events_tbl_list).reset_index(drop=True)
    events_tbl.to_csv(
        os.path.join(PATH["beh"], f"{sub_id}_task-foraging_desc-{event_id}_beh.csv"),
        index=False,
    )
    # Save epochs object
    epochs.save(f"{out_fname}_epo.fif.gz", overwrite=True)


def load_epochs(
    sub_id: str,
    event_id: str,
    time_win: str,
    PATH: dict = {},
    overlap_thresh: float = 1.5,
    edge_time: float = 0.5,
    reference: str = "bipolar",
    roi_list: list = ["Hip"],
    seed: int = 427391028,
    keep_good_trials: bool = False,
    select_trials: Union[dict, str] = "all",
) -> tuple:
    """
    Load epochs from the preprocessed data.

    Parameters
    ----------
    sub_id: str or np.str_
        Subject ID.
    event_id: str or np.str_
        Event ID, one of 'words', 'resting', 'silence'
    time_win: str or np.str_
        Time reference. one of 'onset', 'offset'
    PATH: dict, optional
        Dictionary containing file paths. Defaults to {}.
    overlap_thresh: float, optional
        Threshold for excluding events with overlap. Defaults to 1.5.
    reference: str, optional
        Reference type. One of 'unipolar', 'bipolar'. Defaults to 'bipolar'.
    roi_list: [], optional
        List of regions of interest. Defaults to [], which returns all electrodes.
    seed: int, optional
        Seed for random stream initialization. Defaults to 427391028.

    Returns
    -------
    epochs: mne.Epochs
        Epochs object containing the data.
    electrodes: pd.DataFrame
        DataFrame containing information about the electrodes.

    """

    # Initialize random stream
    seed = np.random.seed(seed)

    # Define file names and check for existence
    epochs_fname = os.path.join(
        PATH["epo"], f"{sub_id}_task-foraging_desc-{event_id}-{time_win}"
    )

    # Load it
    epochs = mne.read_epochs(f"{epochs_fname}_epo.fif.gz", preload=True)

    # If it is silence, randomly select a subset of trials
    if event_id != "words":
        # Select a random subsample of events from the silence period to match
        # the category/run of the words events (only good trials)
        print("\nSelecting epochs to match the number of words\n")
        words_csv = pd.read_csv(
            glob.glob(
                os.path.join(
                    PATH["epo"], f"{sub_id}_task-foraging_desc-words-*_trialinfo.csv"
                )
            )[0]
        )
        # words_csv = _exclude_overlap(words_csv, overlap_thresh)
        trl_ind = np.random.permutation(len(epochs.metadata))[
            : words_csv["isgood"].sum()
        ]
        epochs = epochs[trl_ind]

    # load electrodes info
    electrodes = pd.read_csv(
        os.path.join(
            PATH["pre"], f"{epochs.info['subject_info']['his_id']}_electrodes.tsv"
        ),
        delimiter="\t",
    )
    # keep only one definition of the region
    # if electrical_region is not available, use dkRegion
    electrodes["region"] = electrodes["electrical_region"].fillna(
        electrodes["dkRegion"]
    )
    # remove cases in which an hippocampal contact is defined as Hip but not according to electrical_region
    if not all(
        electrodes.loc[electrodes["region"] == "Hip", "electrical_region"] == "Hip"
    ):
        inds = electrodes.loc[electrodes["region"] == "Hip"].index
        inds = inds[
            np.nonzero(electrodes.iloc[inds]["electrical_region"].values != "Hip")[0]
        ]
        electrodes.loc[inds, "region"] = "NaN"
    electrodes.drop(columns=["electrical_region", "dkRegion"], inplace=True)

    # Re-define LTL as the contacts only on the same shaft as Hip
    shaft_label = electrodes.loc[electrodes.region == "Hip"].group.unique()
    electrodes.loc[
        (electrodes.custom_region == "LTL")
        & np.all([electrodes.group.values != x for x in shaft_label], axis=0),
        "custom_region",
    ] = np.nan

    # Re-reference
    epochs, electrodes = rereference(epochs, electrodes=electrodes, reference=reference)

    # Keep only the contacts in the regions of interest
    if roi_list:
        to_keep = np.any(
            [
                electrodes["custom_region"].isin(roi_list).values,
                electrodes["region"].isin(roi_list).values,
            ],
            axis=0,
        )
        # Skip this iteration if there are no channels, this should happen
        # only for few participants
        if not np.any(to_keep) and "precentral" in roi_list:
            print(f"\nSkipping {sub_id} precentral...")
            return None, None
        elif not np.any(to_keep):
            raise ValueError("\nNo channels available for this selection.")
        epochs.pick([epochs.ch_names[i] for i in np.where(to_keep)[0]])
        electrodes = electrodes.loc[to_keep, :].reset_index(drop=True)

    # If it is subject-01, remove the 'nazioni' category
    if sub_id == "sub-01":
        print("\nRemoving nazioni from the categories.\n")
        epochs = epochs[epochs.metadata["category"] != "nazioni"]
        epochs.metadata.reset_index(drop=True, inplace=True)

    # Set as bad trials with overlap < overlap_thresh s
    if event_id == "words":
        epochs.metadata = _exclude_overlap(epochs.metadata, overlap_thresh)

    # define time limits based on the event and time_win
    if event_id == "words":
        tlim = [-1, 0] if "pre" in time_win else [0, 1]
    else:
        tlim = [0.5, 1.5]
    tlim = [tlim[0] - edge_time, tlim[1] + edge_time]
    # remove time points if they are outside the limits
    if tlim[0] != epochs.times[0] or tlim[1] != epochs.times[-1]:
        epochs.crop(tlim[0], tlim[1])

    # select only the good trials
    if keep_good_trials:
        epochs = epochs[epochs.metadata.isgood.values == 1]
        epochs.metadata.reset_index(drop=True, inplace=True)

    # select trials based on user input
    if isinstance(select_trials, dict):
        if list(select_trials.keys())[0] not in epochs.metadata.columns:
            print("\nLoading list(select_trials.keys())[0] information.")
            if "relative_order" in list(select_trials.keys())[0]:
                models_list = ["switch"]
            else:
                models_list = list(select_trials.keys())
            switch_info = load_beh_data(
                sub_id, PATH, models_list=models_list, exclude_trials=keep_good_trials
            )
            epochs.metadata = match_trials_metadata(
                switch_info,
                epochs.metadata,
            )
        inds = select_trials_inds(epochs.metadata, select_trials)
        epochs = epochs[inds]
        epochs.metadata.reset_index(drop=True, inplace=True)

    return epochs, electrodes


def select_trials_inds(metadata, select_dict):
    """returns indices of selected trials"""
    inds = np.zeros((len(metadata), len(select_dict)), dtype=bool)
    for i, (k, v) in enumerate(select_dict.items()):
        print(f"\nSelecting only {k}: {v} trials.")
        inds[metadata[k].values == v, i] = True
    inds = np.any(inds, axis=1)
    return inds


if __name__ == "__main__":

    from joblib import Parallel, delayed

    if sys.platform == "linux":
        with open(
            "/mnt/storage/tier2/ROBBOT-extra/Projects/SemanticForaging/code/analysis/sf_config.json"
        ) as f:
            config = json.load(f)
        config["PATH"] = config["PATH"]["SERVER"]
    elif sys.platform == "darwin":
        with open(
            "/Volumes/Projects/SemanticForaging/code/analysis/sf_config.json"
        ) as f:
            config = json.load(f)
        config["PATH"] = config["PATH"]["MAC"]
    PATH = config["PATH"]

    os.chdir(PATH["code"])

    Parallel(n_jobs=-1)(
        delayed(preprocessing)(sub_id, PATH=config["PATH"])
        for sub_id in config["EXP_INFO"]["sub_list"]
    )

    overlap_thresh = 1.5
    edge_time = 0.5
    resamplefs = 500

    for event_id in ["words", "resting", "silence"]:

        if event_id == "words":
            time_win_list = ["preonset", "postonset", "postoffset"]
        else:
            time_win_list = ["onset"]

        for time_win in time_win_list:
            Parallel(n_jobs=-1)(
                delayed(create_epochs)(
                    sub_id,
                    event_id=event_id,
                    time_win=time_win,
                    edge_time=edge_time,
                    resamplefs=resamplefs,
                    PATH=config["PATH"],
                )
                for sub_id in config["EXP_INFO"]["sub_list"]
            )
