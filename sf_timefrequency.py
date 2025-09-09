"""
Time-frequency analysis of iEEG data.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys
from typing import Union

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal
from sf_beh import load_beh_data, match_trials_metadata
from sf_utils import circular_shift
from sf_preprocessing import load_epochs


def get_tfr_parameters(spectral_method, foilim, n_freq, width, edge_time):
    # define the frequencies in output
    freqs = np.logspace(*np.log10(foilim), num=n_freq)
    # define the width of the wavelet
    if isinstance(width, int):
        width = [width, width]
    width = np.int32(np.round(np.linspace(*width, n_freq)))
    # Check that the expected times are enough to remove the edge effects caused by time-frequency analysis.
    # here we compute the time-domain length of the wavelet and check that
    # the slowest frequency's wavelet is shorter than edge_time ms
    assert (1 / (2 * np.pi * foilim[0] / width[0])) < edge_time
    # check that the frequencies are not too close to the line noise
    assert all([x in freqs for x in np.arange(50, foilim[1], 50)]) is False
    return freqs, width


def timefrequency(
    sub_id,
    event_id,
    time_win,
    PATH={},
    overlap_thresh=1.5,
    reference="bipolar",
    roi_list=["Hip"],
    spectral_data="power",
    keeptrials="yes",
    foilim=[3, 145],
    n_freq=50,
    width=[3, 5],
    category="all",
    repetition="all",
    edge_time=0.5,
    spectral_method="morlet",
) -> None:
    """
    Compute time-frequency analysis on the iEEG data.

    Parameters
    ----------
    sub_id : str
        The subject id to process.
    event_id : str
        The event id to process.
    time_win : str
        The time reference to use for the epochs. Can be 'onset' or 'offset'.
    PATH : dict
        The dictionary containing the paths to the data. Default is {}.
    overlap_thresh : float
        The threshold for the overlap between epochs. Default is 1.5.
    reference : str
        The reference to use for the epochs. Default is 'bipolar'.
    roi_list : list
        The list of ROIs to process. Default is ['MTL'].
    output : str
        The output of the time-frequency analysis. Can be 'power' or 'phase'.
        Default is 'power'.
    keeptrials : str
        Whether to keep the trials or average them. Can be 'yes' or 'no'.
        Default is 'yes'.
    foilim : list
        The frequency limits to use for the analysis. Default is [3, 145].
    n_freq : int
        The number of frequencies to use for the analysis. Default is 50.
    width : list
        The width of the wavelet to use for the analysis. Default is [3, 5].
    edge_time : float
        The time (in s) to remove from the edges of the epochs to avoid edge artifacts.
        Default is .500.

    Returns
    -------
    None
        Saves the time-frequency analysis in a .h5 file.

    """
    # Assert required input
    assert isinstance(sub_id, (str, np.str_))
    assert isinstance(event_id, (str, np.str_))
    assert isinstance(time_win, (str, np.str_))
    assert isinstance(category, (str, np.str_))
    assert isinstance(repetition, (str, np.str_))

    if keeptrials == "yes":
        assert category == "all", "category should be all if keeptrials is yes"
        assert repetition == "all", "repetition should be all if keeptrials is yes"

    # get the parameters for the frequency analysis
    freqs, width = get_tfr_parameters(spectral_method, foilim, n_freq, width, edge_time)

    # create tfr path if it doesnt exist already
    if not os.path.exists(PATH["tfr"]):
        os.makedirs(PATH["tfr"])

    # Compute time-frequency analysis
    for roi in roi_list:
        # Define output file name
        tfr_fname = os.path.join(
            PATH["tfr"],
            f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{str(overlap_thresh).replace('.', '')}"
            f"-{spectral_method}-{spectral_data}-{reference}-{keeptrials}-{category}-{repetition}-{roi}-tfr.h5",
        )

        # Check if it exists
        if os.path.exists(tfr_fname):
            print(f"\n{sub_id} already exists. skipping\n")
            continue

        epochs, electrodes = load_epochs(
            sub_id,
            event_id,
            time_win,
            PATH=PATH,
            overlap_thresh=overlap_thresh,
            reference=reference,
            edge_time=edge_time,
            roi_list=[roi],
            keep_good_trials=True,
        )
        if epochs is None and roi == "precentral":
            print(f"No epochs for {sub_id} {roi}")
            continue
        elif epochs is None:
            raise ValueError(f"No epochs for {sub_id} {roi}")
        else:
            print(f"\nProcessing {roi}...")

        # Frequency analysis
        kwargs = {
            "average": False,
            "return_itc": False,
            "method": spectral_method,
            "output": spectral_data,
            "freqs": freqs,
            "n_jobs": -1,
            "n_cycles": width,
        }

        print(f"Computing {spectral_data}")
        tfr = epochs.compute_tfr(
            **kwargs,
            use_fft=True,
        )

        # remove edges to avoid edge artifacts
        print(f"Removing {edge_time} s before/after requested onset/offset")
        tfr.crop(np.min(tfr.times) + edge_time, np.max(tfr.times) - edge_time)
        # save the metadata
        tfr.metadata.reset_index(drop=True, inplace=True)
        tfr.metadata.to_csv(
            os.path.join(
                PATH["tfr"],
                f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-"
                f"{str(overlap_thresh).replace('.', '')}_metadata.csv",
            ),
            index=False,
        )
        # Save file
        tfr.save(tfr_fname)
        # save electrodes file
        electrodes.to_csv(
            os.path.join(
                PATH["tfr"],
                f"{sub_id}_task-foraging_desc-{roi}-{reference}_electrodes.csv",
            ),
            index=False,
        )


def load_tfr(
    sub_id: str,
    event_id: str,
    time_win: str,
    roi: str,
    PATH: dict,
    spectral_data: str,
    spectral_method: str,
    overlap_thresh: float = 1.5,
    reference: str = "bipolar",
    models_list: list = [],
    category: str = "all",
    repetition: Union[str, int] = "all",
    output_format: str = "contacts-3D",
    keeptrials: str = "yes",
    remove_aperiodic: Union[str, None] = None,
    log_transform: bool = True,
) -> tuple:
    """
    Load the TFR of a single participant
    """
    assert isinstance(category, (str, np.str_))
    assert isinstance(repetition, (str, np.str_, int, np.int_))

    category_to_load = "all"
    repetition_to_load = "all"

    if sub_id == "sub-01" and category == "citta":
        print('sub-01 did not do "citta" category')
        return (None, None, None, None)
    # Skip known participants
    if (
        any(
            [
                sub_id == x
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
                ]
            ]
        )
        and roi == "precentral"
    ):
        print(f"Skipping {sub_id} {roi}...")
        return (None, None, None, None)

    # load tfr of this participant
    tfr_fname = os.path.join(
        PATH["tfr"],
        f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{str(overlap_thresh).replace('.', '')}"
        f"-{spectral_method}-{spectral_data}-{reference}-{keeptrials}-{category_to_load}-{repetition_to_load}-{roi}-tfr.h5",
    )
    tfr = mne.time_frequency.read_tfrs(tfr_fname)
    electrodes = pd.read_csv(
        os.path.join(
            PATH["tfr"], f"{sub_id}_task-foraging_desc-{roi}-{reference}_electrodes.csv"
        )
    )
    if remove_aperiodic:
        assert spectral_data == "power"
        # load the aperiodic fit
        ap_fname = os.path.join(
            PATH["tfr"],
            f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{str(overlap_thresh).replace('.', '')}-"
            f"{spectral_method}-{remove_aperiodic}-{reference}-{keeptrials}-{category_to_load}-{repetition_to_load}-{roi}-tfr.h5",
        )
        ap = mne.time_frequency.read_tfrs(ap_fname)
        if event_id == "words":
            assert all(tfr.metadata.i_trl.values == ap.metadata.i_trl.values)

    if category != "all":
        print(f"Selecting {category} trials for {sub_id}")
        # select the category
        tfr = tfr[tfr.metadata.category == category]
        tfr.metadata.reset_index(drop=True, inplace=True)
        assert len(tfr) > 0, f"No trials in {category} for {sub_id}"
        if remove_aperiodic:
            ap = ap[ap.metadata.category == category]
            ap.metadata.reset_index(drop=True, inplace=True)

    if repetition != "all":
        print(f"Selecting {repetition} runs for {sub_id}")
        tfr = tfr[tfr.metadata.repetition == repetition]
        tfr.metadata.reset_index(drop=True, inplace=True)
        assert len(tfr) > 0, f"No trials in {repetition} for {sub_id}"
        if remove_aperiodic:
            ap = ap[ap.metadata.repetition == repetition]
            ap.metadata.reset_index(drop=True, inplace=True)

    assert all(tfr.metadata.isgood.values == 1)

    # define the distance between consecutive words.
    # this is done here to include all the words in the sequence, selection is done later
    if models_list and any(
        [False if x in tfr.metadata.columns else True for x in models_list]
    ):
        # load events and their predictors
        events = load_beh_data(
            sub_id,
            PATH,
            models_list=models_list,
            exclude_trials=True,
            overlap_thresh=overlap_thresh,
        )
        if sub_id == "sub-01" and overlap_thresh == 1.16:
            # this trial gets excluded in the behavioral data but not in the tfr.
            # havent figured out why gg 25/04/24
            tfr = tfr[tfr.metadata.i_trl != 124]
            ap = ap[ap.metadata.i_trl != 124]
        # remove trials that are not present in metadata, but are present in events
        # this is the case for trials that were excluded during ieeg preprocessing
        events = match_trials_metadata(events, tfr.metadata)
        # merge dataframes based on i_trl column
        cols_to_merge = events.columns.difference(tfr.metadata.columns)
        cols_to_merge = cols_to_merge.append(pd.Index(["i_trl"]))
        tfr.metadata = tfr.metadata.merge(events[cols_to_merge], on="i_trl", how="left")

    # log-transform the data
    if log_transform and remove_aperiodic:
        assert spectral_data == "power"
        assert np.all(ap.data >= 0)
        print(f"removing aperiodic fit based on {remove_aperiodic}")
        tfr.data = np.log10(tfr.data) - np.log10(ap.data)
    elif log_transform:
        assert spectral_data == "power"
        print("log-transforming data")
        tfr.data = np.log10(tfr.data)

    if output_format == "contacts-3D":
        print("returning contact-level data (stacked in 3D)")
        # Pre-calculate values that don't depend on the loop variable
        n_words = tfr.data.shape[0]

        # Initialize the dictionary with pre-calculated values
        out_dict = {
            "subject": np.tile(np.repeat(sub_id, n_words), len(tfr.ch_names)),
            "category": np.tile(
                tfr.metadata.category.astype(str).values, len(tfr.ch_names)
            ),
            "run": np.tile(tfr.metadata.run.astype(str).values, len(tfr.ch_names)),
            "order": np.tile(tfr.metadata.order.values, len(tfr.ch_names)),
            "repetition": np.tile(
                tfr.metadata.repetition.astype(str).values, len(tfr.ch_names)
            ),
            "trl_id": np.tile(tfr.metadata.trl_id.values, len(tfr.ch_names)),
            "i_trl": np.tile(tfr.metadata.i_trl.values, len(tfr.ch_names)),
            "channel": np.concatenate(
                [np.repeat(tfr.ch_names[i], n_words) for i in range(len(tfr.ch_names))]
            ),
            "custom_region": np.tile(electrodes.custom_region.values, n_words),
            "region": np.tile(electrodes.region.values, n_words),
        }
        if event_id == "words":
            word = tfr.metadata.word.astype(str).values
            out_dict["word"] = np.tile(word, len(tfr.ch_names))
            # add the predictors
            out_dict = out_dict | {
                k: np.tile(tfr.metadata[k].values, len(tfr.ch_names))
                for k in tfr.metadata.columns
            }
        # Vectorized hemisphere calculation
        out_dict["hemisphere"] = np.where(
            np.char.find(out_dict["channel"], "'") >= 0, "L", "R"
        )

        spctrm = np.concatenate(
            [tfr.data[:, i, :, :] for i in range(len(tfr.ch_names))], axis=0
        )
        assert n_words * len(tfr.ch_names) == spctrm.shape[0]
        # Create and return the DataFrame
        return spctrm, pd.DataFrame(out_dict), tfr.freqs, tfr.times

    elif output_format == "contacts-4D":
        print("returning contact-level data (stacked in 4D)")
        metadata = tfr.metadata
        metadata["subject"] = sub_id
        metadata["channel"] = [tfr.ch_names] * len(metadata)
        metadata["custom_region"] = electrodes["custom_region"].values[0]
        metadata["region"] = roi
        return tfr.data, metadata, tfr.freqs, tfr.times

    elif output_format == "roi":
        print("averaging contacts within ROI")
        # average across channels
        spctrm = tfr.data.mean(axis=1)
        # add metadata
        metadata = tfr.metadata
        metadata["subject"] = sub_id
        metadata["channel"] = roi
        metadata["custom_region"] = electrodes["custom_region"].values[0]
        metadata["region"] = roi
        metadata["hemisphere"] = ""

        return spctrm, metadata.reset_index(drop=True), tfr.freqs, tfr.times
    else:
        raise ValueError("output_format not recognized")


if __name__ == "__main__":

    import argparse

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

    parser = argparse.ArgumentParser(description="Time-frequency analysis")
    parser.add_argument(
        "--n_jobs", type=int, default=1, help="Number of jobs to run in parallel"
    )
    args = parser.parse_args()

    for event_id in ["words", "resting", "silence"]:

        if event_id == "words":
            time_win_list = ["preonset", "postonset", "postoffset"]
        else:
            time_win_list = ["onset"]

        for time_win in time_win_list:

            for category in ["all"]:
                for repetition in ["all"]:
                    for spectral_data in ["power"]:
                        Parallel(n_jobs=args.n_jobs)(
                            delayed(timefrequency)(
                                sub_id,
                                event_id,
                                time_win,
                                PATH=config["PATH"],
                                spectral_data=spectral_data,
                                category=category,
                                repetition=repetition,
                                width=[3, 5],
                                roi_list=(
                                    ["Hip", "LTL", "precentral"]
                                    if time_win == "preonset" or time_win == "postonset"
                                    else ["Hip"]
                                ),
                                keeptrials="yes",
                            )
                            for sub_id in config["EXP_INFO"]["sub_list"]
                        )
