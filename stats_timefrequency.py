"""
Statistical analysis of time-frequency data.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.stats import fdr_correction
from scipy import stats
from sf_timefrequency import load_tfr
from typing import Union


def load_tfrs(
    event_id,
    time_win,
    reference: str = "bipolar",
    keeptrials: str = "yes",
    repetition: Union[str, int] = "all",
    roi: str = "Hip",
    spectral_data: str = "power",
    spectral_method: str = "morlet",
    category: str = "all",
    PATH: dict = {},
    subj_list: list = ["all"],
    output_format: str = "contacts-3D",
    overlap_thresh: float = 1.5,
    remove_aperiodic: Union[str, None] = None,
    models_list: Union[list, None] = None,
    avg_trls: bool = True,
    avg_time: bool = False,
    n_jobs: int = -1,
) -> tuple:
    """
    Load the group-level time-frequency data

    Parameters
    ----------
    event_id : str
        The event id to load.
    time_win : str
        The time point to use as reference.
    reference : str
        The reference to use. Default is bipolar.
    keeptrials : str
        Whether to keep the trials or average them. Default is yes.
    roi : str
        The ROI to load. Default is Hip.
    spectral_data : str
        The output of the time-frequency transform. Default is power.
    category : str
        The category to load. Default is all.
    PATH : dict
        The path dictionary. Default is {}.
    subj_list : list
        The list of subjects to load. Default is ['all'].
    output_format: str
        The output format. Default is contacts-3D.

    Returns
    -------
    tfr : mne.time_frequency.EpochsTFR
        The group-level time-frequency data.

    """
    # assert input
    assert isinstance(event_id, (str, np.str_))
    assert isinstance(time_win, (str, np.str_))
    assert isinstance(PATH, dict)
    assert (
        output_format != "contacts-4D"
    ), "this will throw an error during concatenation"

    if subj_list[0] == "all":
        # load config dictionary
        with open(os.path.join(PATH["code"], "sf_config.json")) as f:
            config = json.load(f)
        subj_list = config["EXP_INFO"]["sub_list"]

    # read the data through parallization
    tfrs = Parallel(n_jobs=n_jobs)(
        delayed(load_tfr)(
            sub_id=sub_id,
            event_id=event_id,
            time_win=time_win,
            roi=roi,
            PATH=PATH,
            spectral_data=spectral_data,
            spectral_method=spectral_method,
            overlap_thresh=overlap_thresh,
            repetition=repetition,
            reference=reference,
            category=category,
            models_list=models_list,
            output_format=output_format,
            keeptrials=keeptrials,
            remove_aperiodic=remove_aperiodic,
            log_transform=True,
        )
        for sub_id in subj_list
    )
    assert len(tfrs) == len(subj_list)
    # check if there are any None in tfrs and remove them
    tfrs = [tfr for tfr in tfrs if tfr[0] is not None]
    print(f"Loaded {len(tfrs)} subjects in {roi} for {category} category.")
    # Check that all the frequencies and times are the same across participats
    assert np.all(
        np.diff(
            np.stack([np.round(tfrs[i][2], 10) for i in range(len(tfrs))], 0), axis=0
        )
        == 0
    )
    assert np.all(
        np.diff(np.stack([tfrs[i][3] for i in range(len(tfrs))], 0), axis=0) == 0
    )
    freqs = tfrs[0][2]
    times = tfrs[0][3]
    # concatenate metadata and spctrm
    metadata = pd.concat([tfr[1] for tfr in tfrs], axis=0).reset_index(drop=True)
    spctrm = np.concatenate([tfr[0] for tfr in tfrs], axis=0)
    assert spctrm.ndim == 3
    assert spctrm.shape[0] == len(metadata)

    if avg_trls and keeptrials == "yes":
        print("averaging trials")
        # group the data by subject and channel and average the trials
        inds = metadata.groupby(["subject", "channel"]).indices
        spctrm = np.stack(
            [np.nanmean(spctrm[inds[sub_id, ch], :, :], axis=0) for sub_id, ch in inds]
        )
        # generate the new metadata from inds
        metadata = pd.DataFrame(
            {
                "subject": [sub_id for sub_id, _ in inds],
                "channel": [ch for _, ch in inds],
            }
        )

    if avg_time:
        print("averaging times")
        # average the time points
        spctrm = np.nanmean(spctrm, axis=2, keepdims=True)
        times = np.array([np.mean(times)])

    return spctrm, metadata, freqs, times


def compute_contrast(
    event_id,
    time_win,
    contrast: Union[str, None] = "postonset",
    PATH={},
    roi="Hip",
    repetition: Union[str, int] = "all",
    category: str = "all",
    spectral_data: str = "power",
    spectral_method: str = "morlet",
    overlap_thresh: float = 1.5,
    reference: str = "bipolar",
    keeptrials: str = "yes",
    subj_list: list = ["all"],
    contrast_type: str = "subtraction",
    output_format: str = "contacts-4D",
    avg_time: bool = True,
    avg_trls: bool = True,
    remove_aperiodic: Union[str, None] = None,
    models_list: list = [],
) -> tuple:

    assert remove_aperiodic is not None if contrast is None else True

    # load data
    spctrm, metadata, freqs, times = load_tfrs(
        event_id=event_id,
        time_win=time_win,
        PATH=PATH,
        repetition=repetition,
        spectral_data=spectral_data,
        spectral_method=spectral_method,
        overlap_thresh=overlap_thresh,
        roi=roi,
        category=category,
        keeptrials=keeptrials,
        subj_list=subj_list,
        reference=reference,
        output_format=output_format,
        remove_aperiodic=remove_aperiodic,
        models_list=models_list,
        avg_time=avg_time,
        avg_trls=avg_trls,
    )
    # load the contrast data
    if contrast == "silence" or contrast == "resting":
        event_id = contrast
        time_win = "onset"
    else:
        event_id = "words"
        time_win = contrast

    print(f"Using {contrast} as contrast condition.")
    spctrm_contrast, _, _, _ = load_tfrs(
        event_id=event_id,
        time_win=time_win,
        PATH=PATH,
        repetition=repetition,
        spectral_data=spectral_data,
        spectral_method=spectral_method,
        overlap_thresh=overlap_thresh,
        roi=roi,
        category=category,
        keeptrials=keeptrials,
        subj_list=subj_list,
        reference=reference,
        output_format=output_format,
        remove_aperiodic=remove_aperiodic,
        avg_time=False,
        avg_trls=avg_trls,
    )
    # avoid checking for the last dimension
    assert spctrm.ndim == 3 and spctrm_contrast.ndim == 3
    assert (
        spctrm.shape[0] == spctrm_contrast.shape[0]
    ), f"{spctrm.shape[0]} != {spctrm_contrast.shape[0]}"
    assert (
        spctrm.shape[1] == spctrm_contrast.shape[1]
    ), f"{spctrm.shape[1]} != {spctrm_contrast.shape[1]}"
    # compute the contrast
    if contrast_type == "subtraction":
        # 'baseline correct' the data
        spctrm -= np.nanmean(spctrm_contrast, axis=2, keepdims=True)
    elif contrast_type == "zscore":
        spctrm = (
            spctrm - np.nanmean(spctrm_contrast, axis=2, keepdims=True)
        ) / np.nanstd(spctrm_contrast, axis=2, keepdims=True)

    return spctrm, metadata, times, freqs


def compute_tfr_stats(
    event_id,
    time_win,
    contrast="postonset",
    p_thresh=0.05,
    stat_test="fdr",
    PATH={},
    roi="Hip",
    category="all",
    repetition="all",
    spectral_data="power",
    spectral_method="morlet",
    reference="bipolar",
    overlap_thresh=1.5,
    keeptrials="yes",
    seed=427391028,
    subj_list=["all"],
    contrast_type="subtraction",
    output_format="contacts-4D",
    avg_time=True,
    remove_aperiodic=None,
    avg_trls=True,
) -> tuple:
    """
    Compute cluster permutation test on time-frequency data.

    Parameters
    ----------
    event_id : str
        The event id to load.
    time_win : str
        The time point to use as reference.
    contrast : str
        The data to use as contrast. One of 'foraging', 'foraging-other',
        'resting', 'silence'. Default is foraging.
    p_thresh : float
        The p-value threshold to use for the cluster permutation test. Default is 0.05.
    stat_test : str
        The statistical test to use. One of 'cluster', 'ttest', 'fdr'.
        Default is cluster.
    PATH : dict
        The path dictionary. Default is {}.
    roi : str
        The ROI to load. Default is Hip.
    category : str
        The category to load. One of 'professioni', 'animali', 'citta', 'all'.
        Default is all.
    spectral_data : str
        The output of the time-frequency transform. Default is power.
    reference : str
        The reference to use. Default is bipolar.
    cmap : str
        The colormap to use. Default is RdBu_r.
    plot : bool
        Whether to plot the results. Default is True.
    keeptrials : str
        Whether to keep the trials or average them. Default is yes.
    subj_list : list
        The list of subjects to load. Default is ['all'].

    Returns
    -------
    t_obs : np.array
        The t-values.
    mask : np.array
        The mask of significant values.
    p : np.array
        The p-values.
    times : np.array
        The time points.
    freqs : np.array
        The frequencies.
    tfr_array : np.array
        The time-frequency data, baseline-corrected

    """

    # assert input
    assert isinstance(event_id, (str, np.str_))
    assert isinstance(time_win, (str, np.str_))
    assert isinstance(PATH, dict)
    assert (
        keeptrials == "yes" if spectral_data == "itc" else keeptrials in ["yes", "no"]
    )

    if subj_list[0] == "all":
        # load config dictionary
        with open(os.path.join(PATH["code"], "sf_config.json")) as f:
            config = json.load(f)
        subj_list = config["EXP_INFO"]["sub_list"]

    """Compute or load the statistical results"""
    stat_fname = os.path.join(
        PATH["tfr"],
        f"{stat_test}_desc-{event_id}-{time_win}-{str(overlap_thresh).replace('.', '')}-{spectral_method}-"
        f"{spectral_data}-{remove_aperiodic}-{reference}-{keeptrials}-{roi}-{category}-"
        f"{repetition}-{p_thresh}-{contrast}-"
        f"{contrast_type}-{output_format}-{avg_time}-tfr.h5",
    )

    if os.path.exists(stat_fname):
        print(f"Loading {stat_fname}")
        with h5py.File(stat_fname, "r") as f:
            t_obs = f["t_obs"][:]
            mask = f["mask"][:]
            times = f["times"][:]
            freqs = f["freqs"][:]
            p = np.array(f.get("p"))
            tfr_array = f["tfr_array"][:]
    else:
        # load data and compute contrast
        tfr_array, _, times, freqs = compute_contrast(
            event_id,
            time_win,
            contrast=contrast,
            PATH=PATH,
            roi=roi,
            category=category,
            repetition=repetition,
            overlap_thresh=overlap_thresh,
            spectral_method=spectral_method,
            spectral_data=spectral_data,
            reference=reference,
            keeptrials=keeptrials,
            subj_list=subj_list,
            contrast_type=contrast_type,
            output_format=output_format,
            avg_time=avg_time,
            remove_aperiodic=remove_aperiodic,
            avg_trls=avg_trls,
        )

        print(f"Creating {stat_fname}")

        print(f"Computing {stat_test}.")

        t_obs, p = stats.ttest_1samp(
            tfr_array, 0, alternative="two-sided", nan_policy="omit"
        )
        if stat_test == "fdr":
            p = fdr_correction(p.flatten())[1].reshape(p.shape)
        # define the mask to plot
        mask = p < p_thresh

        # save stat results as h5 file
        with h5py.File(stat_fname, "a") as f:
            f.create_dataset("t_obs", data=t_obs)
            f.create_dataset("mask", data=mask)
            f.create_dataset("times", data=times)
            f.create_dataset("freqs", data=freqs)
            f.create_dataset("p", data=p)
            f.create_dataset("tfr_array", data=tfr_array)

    return t_obs, mask, p, times, freqs, tfr_array


def get_significant_tfr_points(
    foi,
    event_id,
    time_win,
    roi,
    contrast_data,
    overlap_thresh,
    spectral_method,
    spectral_data,
    remove_aperiodic,
    tfr_stat,
    PATH,
    stat_results=None,
    freqs=None,
    times=None,
    direction=None,
    return_inds=True,
):
    """
    Get the significant time-frequency points from the dataframe.
    """
    print("loading significant time-frequency regions")
    # load the dataframe with significant clusters
    sig_fname = os.path.join(
        PATH["tfr"],
        f"tfr_stats_{event_id}_{time_win}_{roi}_{contrast_data}_subtraction_"
        f"all_all_{str(overlap_thresh).replace('.', '')}_"
        f"{spectral_method}_{spectral_data}_{remove_aperiodic}_{tfr_stat}_tfrSig.csv",
    )
    if os.path.exists(sig_fname):
        sig_df = pd.read_csv(sig_fname)
    else:
        # group mask by consecutive frequencies
        # here they need to be significant in just one time point to be included
        assert isinstance(stat_results, tuple)
        mask = stat_results[0]
        t_obs = stat_results[1]
        freq_mask = np.nonzero(mask)[0]
        sig_f_list = []
        if len(freq_mask) == 0:
            print("No significant frequency ranges found")
            sig_x_ind = None
        else:
            """get frequency ranges with significant power"""
            split_ind = np.nonzero(np.diff(freq_mask) > 1)[0]
            sig_x_ind = np.split(freq_mask, split_ind + 1)
            for i, sig_inds in enumerate(sig_x_ind):
                sig_freqs = np.unique(freqs[sig_inds])
                sig_f_list.append([np.min(sig_freqs), np.max(sig_freqs)])
                print(
                    f"Significant frequency range: {np.min(sig_freqs)}-{np.max(sig_freqs)} Hz"
                )

            """ get time ranges with significant power """
            foi = {
                "theta": [3, 8],
                "alpha": [9, 12],
                "beta": [14, 40],
                "gamma": [40, 145],
            }

            sig_df = pd.DataFrame()
            for lims in sig_f_list:
                f_mean = np.mean(lims)
                # find indices of significant frequencies
                f_ind = np.logical_and(freqs >= lims[0], freqs <= lims[1])
                time_ind = np.nonzero(mask[f_ind, :].any(0))[0]
                split_ind = np.nonzero(np.diff(time_ind) > 10)[0]
                sig_x_ind = np.split(time_ind, split_ind + 1)
                for x in sig_x_ind:
                    mean_t = np.mean(t_obs[f_ind, :][:, x])
                    print(f"Significant time range: {times[x[0]]}-{times[x[-1]]} s")
                    sig_df = pd.concat(
                        [
                            sig_df,
                            pd.DataFrame(
                                {
                                    "t_start": np.min(times[x]),
                                    "t_stop": np.max(times[x]),
                                    "f_start": lims[0],
                                    "f_stop": lims[1],
                                    "f_band": [
                                        k
                                        for k, v in foi.items()
                                        if f_mean >= v[0] and f_mean <= v[1]
                                    ][0],
                                    "direction": (
                                        "positive" if mean_t > 0 else "negative"
                                    ),
                                },
                                index=[0],
                            ),
                        ]
                    )
            sig_df.reset_index(drop=True, inplace=True)
            sig_df.to_csv(sig_fname, index=False)

    # load the freqs and times, if not provided
    if any([freqs is None, times is None]):
        _, _, freqs, times = load_tfr(
            "sub-01",
            event_id,
            time_win,
            roi,
            PATH,
            spectral_data,
            spectral_method,
            overlap_thresh,
            reference="bipolar",
        )
    # select frequency band and positive cluster
    if direction is None:
        direction = "positive" if foi == "theta" or foi == "gamma" else "negative"
    if roi == "LTL" and foi == "theta":
        foi = "alpha"
    sig_df = sig_df.loc[(sig_df.f_band == foi) & (sig_df.direction == direction)]

    freq_ind, time_ind = [], []
    for i, row in sig_df.iterrows():
        freq_ind.append(
            np.logical_and(
                np.round(freqs, 3) <= np.round(row["f_stop"], 3),
                np.round(freqs, 3) >= np.round(row["f_start"], 3),
            )
        )
        time_ind.append(
            np.logical_and(
                np.round(times, 3) <= np.round(row["t_stop"], 3),
                np.round(times, 3) >= np.round(row["t_start"], 3),
            )
        )
    time_ind = np.any(np.array(time_ind), axis=0)
    freq_ind = np.any(np.array(freq_ind), axis=0)

    if return_inds:
        return time_ind, freq_ind
    else:
        return np.round(times[time_ind], 3), np.round(freqs[freq_ind], 3)


if __name__ == "__main__":

    # load config dictionary
    with open("sf_config.json") as f:
        config = json.load(f)

    if sys.platform == "linux":
        config["PATH"] = config["PATH"]["SERVER"]
    elif sys.platform == "darwin":
        config["PATH"] = config["PATH"]["MAC"]

    # get arguments
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("event_id", help="The event id to load.", type=str)
    parser.add_argument(
        "time_win", help="The time point to use as reference.", type=str
    )
    parser.add_argument(
        "--contrast", help="The data to use as contrast.", default="foraging", type=str
    )
    parser.add_argument(
        "--p_thresh",
        help="The p-value threshold to use for the cluster permutation test.",
        default=0.05,
        type=float,
    )
    parser.add_argument(
        "--stat_test", help="The statistical test to use.", default="fdr", type=str
    )
    parser.add_argument("--roi", help="The ROI to load.", default="Hip", type=str)
    parser.add_argument(
        "--category", help="The category to load.", default="all", type=str
    )
    parser.add_argument(
        "--tfr_data",
        help="The output of the time-frequency transform.",
        default="power",
        type=str,
    )
    parser.add_argument(
        "--reference", help="The reference to use.", default="bipolar", type=str
    )
    parser.add_argument(
        "--cmap", help="The colormap to use.", default="RdBu_r", type=str
    )
    parser.add_argument(
        "--keeptrials",
        help="Whether to keep the trials or average them.",
        default="yes",
        type=str,
    )
    parser.add_argument(
        "--subj_list",
        nargs="+",
        help="The list of subjects to load.",
        default=["all"],
        type=str,
    )
    args = vars(parser.parse_args())

    compute_tfr_stats(PATH=config["PATH"], **args)
