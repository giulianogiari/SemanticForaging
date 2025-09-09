"""
Phase-amplitude coupling of iEEG data.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import os

import numpy as np
import pandas as pd
from bycycle import BycycleGroup
from scipy import stats
from sf_beh import load_beh_data, match_trials_metadata
from sf_connectivity import get_elec_pairs
from sf_preprocessing import load_epochs, select_trials_inds
from sf_timefrequency import find_peaks, get_tfr_parameters, load_tfr
from stats_timefrequency import get_significant_tfr_points
from tensorpac import EventRelatedPac, Pac
from tensorpac.methods.meth_pac import _kl_hr
from tensorpac.methods.meth_surrogates import compute_surrogates


def get_f_parameters(f_pha, f_amp, edge_time=0.5) -> tuple:
    """Get the parameters for the frequency analysis"""
    freqs, _ = get_tfr_parameters(
        "morlet", foilim=[3, 145], n_freq=50, width=[3, 5], edge_time=edge_time
    )
    f_pha = freqs[
        np.logical_and(
            np.round(freqs, 3) >= np.round(f_pha[0], 3),
            np.round(freqs, 3) <= np.round(f_pha[-1], 3),
        )
    ]
    f_amp = freqs[
        np.logical_and(
            np.round(freqs, 3) >= np.round(f_amp[0], 3),
            np.round(freqs, 3) <= np.round(f_amp[-1], 3),
        )
    ]
    # define frequecy dependent passband based on Bharamsharif 2013
    f_pha = np.array([f_pha - f_pha / 4, f_pha + f_pha / 4]).T
    f_amp = np.array([f_amp - f_amp / 8, f_amp + f_amp / 8]).T
    return f_pha, f_amp


def _prepare_phase_amplitude(
    sub_id,
    event_id,
    time_win,
    PATH,
    overlap_thresh=1.5,
    reference="bipolar",
    roi_list=["Hip"],
    pac_method="pac",
    spectral_method="hilbert",
    edge_time=0.5,
    range_pha=[3, 7.2],
    range_amp=[44, 145],
    idpac=2,
    n_perm=200,
    toi=None,
    select_trials="all",
    seed=427391028,
) -> tuple:
    """Compute the phase and amplitude data for PAC analysis."""
    # check input
    assert pac_method in ["pac", "erpac"]
    assert n_perm == 0 if idpac == "circular" else True
    assert isinstance(idpac, str) if pac_method == "erpac" else True
    assert isinstance(idpac, tuple) if pac_method == "pac" else True
    assert toi is not None

    f_pha, f_amp = get_f_parameters(range_pha, range_amp, edge_time)

    # load epochs
    epochs, electrodes = load_epochs(
        sub_id,
        event_id,
        time_win,
        PATH=PATH,
        overlap_thresh=overlap_thresh,
        reference=reference,
        roi_list=roi_list,
        keep_good_trials=True,
        select_trials=select_trials,
    )
    if epochs is None and "IFG" in roi_list:
        print(f"No epochs for {sub_id} IFG")
        return None, None, None, None, None, None, None
    elif epochs is None:
        raise ValueError(f"No epochs for {sub_id} {'+'.join(roi_list)}")

    # define the number of samples that correspond to the edge time
    edge_samples = int(edge_time * epochs.info["sfreq"])
    if any(
        [
            toi[0] - edge_time != epochs.times[0],
            toi[1] + edge_time != epochs.times[-1],
        ]
    ):
        raise RuntimeError(f"toi: {toi[0]} to {toi[1]} dont match the data")
        epochs.crop(toi[0] - edge_time, toi[1] + edge_time)

    metadata = epochs.metadata
    times = epochs.times

    # if across regions, define the pairs
    if len(roi_list) > 1:
        _, electrodes = get_elec_pairs(electrodes, roi_list)
        electrodes["name"] = [
            row.name_seed + "+" + row.name_target for i, row in electrodes.iterrows()
        ]

    # compute phases and amplitudes per channel
    phases, amplitudes, p = [], [], []
    for channel in electrodes.name:

        # define the pac object
        p_ = Pac(
            idpac=idpac,
            f_pha=f_pha,
            f_amp=f_amp,
            dcomplex=(spectral_method if spectral_method == "hilbert" else "wavelet"),
            cycle=(3, 6),
            n_bins=18,  # 20 bins for the phase, Kragel et al., 2019
            # 18 bins for the phase, Saint-Amour di Chanaz et al., 2023
        )

        # filter the data and compute hilbert transform
        ch = channel.split("+")
        phases_ = p_.filter(
            epochs.info["sfreq"],
            epochs.copy().pick([ch[0]]).get_data(copy=True).squeeze(),
            ftype="phase",
            n_jobs=8,
            edges=edge_samples,
        )
        amplitudes_ = p_.filter(
            epochs.info["sfreq"],
            epochs.copy().pick([ch[len(ch) - 1]]).get_data(copy=True).squeeze(),
            ftype="amplitude",
            n_jobs=8,
            edges=edge_samples,
        )

        # store
        phases.append(phases_)
        amplitudes.append(amplitudes_)
        p.append(p_)

    # convert to numpy array
    phases = np.array(phases)
    amplitudes = np.array(amplitudes)

    # force the phase to be in [-pi, pi]
    # https://github.com/EtienneCmb/tensorpac/blob/master/tensorpac/pac.py#L136
    phases = (phases + np.pi) % (2.0 * np.pi) - np.pi

    # check the shape of the data
    assert phases.shape[1] == len(p_.xvec)  # phase frequencies
    assert amplitudes.shape[1] == len(p_.yvec)  # amplitude frequencies
    assert phases.shape[2] == amplitudes.shape[2]  # trials
    assert phases.shape[0] == amplitudes.shape[0]  # electrodes
    assert phases.shape[0] == len(electrodes)  # electrodes
    assert phases.shape[3] == amplitudes.shape[3]  # time points

    # invert to have a mne-style shape
    phases = np.transpose(phases, (2, 0, 1, 3))
    amplitudes = np.transpose(amplitudes, (2, 0, 1, 3))

    return phases, amplitudes, p, electrodes, p_.xvec, p_.yvec, metadata, times


def compute_pac(
    sub_id,
    event_id,
    time_win,
    PATH,
    overlap_thresh=1.5,
    reference="bipolar",
    roi_list=["Hip"],
    pac_method="pac",
    spectral_method="hilbert",
    edge_time=0.5,
    range_pha=[3, 7.2],
    range_amp=[44, 145],
    idpac=2,
    n_perm=200,
    toi=None,
    select_trials="all",
    seed=427391028,
):
    """
    Compute event-related phase-amplitude coupling (ERPAC) for a given subject.

    Parameters
    ----------
    sub_id : str
        Subject ID.
    event_id : str
        Event ID.
    time_win:
        Time window.
    PATH : dict
        Path dictionary.
    overlap_thresh : float
        Overlap threshold.
    reference : str
        Reference type.
    roi : str
        Name of the ROI to compute PAC.
    pac_method : str
        Method to compute PAC.
    edge_time : float
        Edge time.
    f_pha : list
        Phase frequencies.
    f_amp : list
        Amplitude frequencies.
    idpac : str, tuple
        Method to compute PAC.
    n_perm : int
        Number of permutations.
    toi : list
        Time of interest.
    seed : int
        Random seed.

    Returns
    -------
    None

    """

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
        and "precentral" in roi_list
    ):
        print(sub_id, "does not have contacts in insula")
        return

    # define time of interest, if not provided
    if toi is None:
        if time_win == "preonset":
            toi = [-1, 0]
        elif time_win == "onset":
            toi = [0.5, 1.5]
        else:
            toi = [0, 1]

    # define permutation setting according to method
    if idpac == 2:
        idpac = (2, 1, 4)  # Tort et al., 2010

    if not os.path.exists(PATH["pac"]):
        os.makedirs(PATH["pac"])

    if isinstance(select_trials, dict):
        select_trials_name = "-".join(
            ["".join([str(k), str(v)]) for k, v in select_trials.items()]
        )
    else:
        assert select_trials == "all"
        select_trials_name = select_trials

    pac_fname = os.path.join(
        PATH["pac"],
        f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{reference}-{str(overlap_thresh).replace('.', '')}-"
        f"{'+'.join(roi_list)}-{''.join([str(x) for x in idpac])}-{toi[0]}to{toi[1]}"
        f"-{n_perm}-{spectral_method}-{select_trials_name}-{pac_method}.npz",
    )

    if not os.path.exists(pac_fname):

        # get the phase, amplitudes and the pac object
        phases, amplitudes, p, electrodes, f_pha, f_amp, metadata, times = (
            _prepare_phase_amplitude(
                sub_id,
                event_id,
                time_win,
                PATH,
                overlap_thresh=overlap_thresh,
                reference=reference,
                roi_list=roi_list,
                pac_method=pac_method,
                spectral_method=spectral_method,
                edge_time=edge_time,
                range_pha=range_pha,
                range_amp=range_amp,
                idpac=idpac,
                n_perm=n_perm,
                toi=toi,
                select_trials=select_trials,
            )
        )
        # adjust time output
        times = np.mean(times)

        # loop over channels to compute PAC
        pac = []
        for ch_phases, ch_amplitudes, ch_p in zip(
            phases.swapaxes(1, 0), amplitudes.swapaxes(1, 0), p
        ):
            # fit the pac object

            pac_ch = ch_p.fit(
                ch_phases.swapaxes(1, 0),
                ch_amplitudes.swapaxes(1, 0),
                verbose=False,
                random_state=seed,
                n_perm=n_perm,
            )

            # get the pac scores
            pac_ch = pac_ch.squeeze()

            pac.append(pac_ch)

        pac = np.array(pac)

        # retrieve the actual frequencies used in the analysis
        yvec = ch_p.yvec
        xvec = ch_p.xvec
        # save the results
        np.savez_compressed(
            pac_fname,
            pac=pac,
            f_amp=yvec,
            f_pha=xvec,
            times=times,
        )
        metadata.to_csv(pac_fname.replace("-pac.npz", "-metadata.csv"), index=False)
        electrodes.to_csv(pac_fname.replace("-pac.npz", "-electrodes.csv"), index=False)


def load_pac(
    sub_id,
    event_id,
    time_win,
    toi,
    PATH,
    reference="bipolar",
    overlap_thresh=1.5,
    roi_list=["Hip"],
    idpac=(2, 1, 4),
    n_perm=200,
    pac_method="pac",
    spectral_method="hilbert",
    output_format="roi",
    select_trials="all",
    models_list=[],
):
    """
    Load PAC data.
    """
    if output_format not in ["roi", "contacts"]:
        raise ValueError("output_format must be 'roi' or 'contacts'")

    if isinstance(select_trials, dict) and pac_method == "erpac":
        select_trials_name = "-".join(
            ["".join([str(k), str(v)]) for k, v in select_trials.items()]
        )
    else:
        select_trials_name = "all"

    pac_fname = os.path.join(
        PATH["pac"],
        f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{reference}-{str(overlap_thresh).replace('.', '')}-"
        f"{'+'.join(roi_list)}-{''.join([str(x) for x in idpac])}-{toi[0]}to{toi[1]}"
        f"-{n_perm}-{spectral_method}-{select_trials_name}-{pac_method}.npz",
    )
    print(f"loading {pac_fname}")
    sub_pac = np.load(pac_fname, allow_pickle=True)
    electrodes = pd.read_csv(pac_fname.replace("-pac.npz", "-electrodes.csv"))
    metadata = pd.read_csv(pac_fname.replace("-pac.npz", "-metadata.csv"))
    # select metadata
    if "channel" in metadata.columns:
        metadata = metadata.loc[metadata["channel"] == metadata["channel"][0]].drop(
            ["channel", "custom_region", "region"], axis=1
        )
    # load pac
    pac = sub_pac["pac"]
    # check first dimension is electrodes
    assert pac.shape[0] == len(electrodes)

    if models_list:
        # load events and their predictors
        events = load_beh_data(
            sub_id,
            PATH,
            models_list=models_list,
            exclude_trials=True,
        )
        # remove trials that are not present in metadata, but are present in events
        # this is the case for trials that were excluded during ieeg preprocessing
        events = match_trials_metadata(events, metadata)
        # merge dataframes based on i_trl column
        cols_to_merge = events.columns.difference(metadata.columns)
        cols_to_merge = cols_to_merge.append(pd.Index(["i_trl"]))
        metadata = metadata.merge(events[cols_to_merge], on="i_trl", how="left")

    if select_trials != select_trials_name:
        assert isinstance(select_trials, dict)
        inds = select_trials_inds(metadata, select_trials)
        metadata = metadata.iloc[inds]
        pac = pac[..., inds]

    if output_format == "roi":
        pac = pac.mean(axis=0, keepdims=True)
        electrodes = pd.DataFrame()

    electrodes["sub_id"] = [sub_id] * max(len(electrodes), 1)
    electrodes["event_id"] = [event_id] * max(len(electrodes), 1)
    electrodes["time_win"] = [time_win] * max(len(electrodes), 1)
    electrodes["toi"] = [toi] * max(len(electrodes), 1)

    f_pha = sub_pac["f_pha"]
    f_amp = sub_pac["f_amp"]

    assert len(metadata) == pac.shape[-1]
    assert len(f_pha) == pac.shape[2]
    assert len(f_amp) == pac.shape[1]
    assert len(electrodes) == pac.shape[0]

    return electrodes, pac, f_pha, f_amp, metadata


def compute_features(
    sub_id,
    event_id,
    time_win,
    PATH,
    roi: str = "Hip",
    overlap_thresh: float = 1.5,
    reference: str = "bipolar",
    thresholds=None,
    foi_dict: dict = None,
):
    """
    Compute time-domain oscillatory features using bycycle.
    """

    if thresholds is None:
        # Set parameters for defining oscillatory bursts
        thresholds = {
            "min_n_cycles": 2,
        }

    if foi_dict is None:
        foi = "theta"
        cluster_kwargs = {
            "foi": "theta",
            "event_id": event_id,
            "time_win": time_win,
            "contrast_data": "postonset",
            "overlap_thresh": overlap_thresh,
            "spectral_method": "morlet",
            "spectral_data": "power",
            "remove_aperiodic": "irasa",
            "tfr_stat": "fdr",
            "PATH": PATH,
            "return_inds": False,
        }
        _, f_range = get_significant_tfr_points(
            roi=roi,
            **cluster_kwargs,
        )
    else:
        foi = list(foi_dict.keys())[0]
        f_range = foi_dict[foi]

    out_fname = os.path.join(
        PATH["pac"],
        f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{reference}-"
        f"{str(overlap_thresh).replace('.', '')}-{roi}_{foi}-features.csv",
    )

    if os.path.exists(out_fname):
        metadata = pd.read_csv(out_fname, index_col=0)
    else:
        # load epochs data
        epochs, electrodes = load_epochs(
            sub_id,
            event_id,
            time_win,
            PATH=PATH,
            overlap_thresh=overlap_thresh,
            reference=reference,
            roi_list=[roi],
            keep_good_trials=True,
        )
        #

        # based on
        # https://bycycle-tools.github.io/bycycle/auto_examples/plot_1_theta_feature_distributions.html#sphx-glr-auto-examples-plot-1-theta-feature-distributions-py
        sigs = epochs.get_data()
        fs = epochs.info["sfreq"]

        bg = BycycleGroup(
            center_extrema="trough", thresholds=thresholds, return_samples=False
        )
        bg.fit(sigs, fs, [np.min(f_range), np.max(f_range)])

        # bg.df_features contains the dataframe with the features for each epoch/channel
        # it is a list of len(n_epochs), within each list there is a list of len(n_channels)
        # bg.df_features[0][0] contains the features for the first epoch and first channel

        # from daume et al., 2024
        # https://www.nature.com/articles/s41586-024-07309-z#Sec9
        # features to look at:
        # - rise-to-decay asymmetries --> 'time_rdsym'
        # - peak-to-trough asymmetries --> 'time_ptsym'

        # get the features for each channel/trial
        metadata = []
        for i_trl, (_, metadata_row) in enumerate(epochs.metadata.iterrows()):
            channels_list = []
            for i_ch, (_, ch_row) in enumerate(electrodes.iterrows()):
                n = len(bg.df_features[i_trl][i_ch])
                repeated = pd.concat([ch_row] * n, axis=1).T.reset_index(drop=True)
                channels_list.append(
                    pd.concat([repeated, bg.df_features[i_trl][i_ch]], axis=1)
                )
            ch = pd.concat(channels_list, axis=0).reset_index()
            metadata_ch = pd.concat([metadata_row] * len(ch), axis=1).T.reset_index(
                drop=True
            )
            metadata.append(pd.concat([metadata_ch, ch], axis=1))
        metadata = pd.concat(metadata, axis=0).reset_index(drop=True)

        metadata["sub_id"] = sub_id
        metadata["time_win"] = time_win
        metadata["event_id"] = event_id
        metadata["overlap_thresh"] = overlap_thresh

        metadata.to_csv(out_fname, index=False)

    return metadata


if __name__ == "__main__":

    import json
    import sys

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

    # define parameters for the pac analysis
    pac_method = "pac"
    spectral_method = "hilbert"
    n_perm = 200
    overlap_thresh = 1.5
    idpac = (2, 1, 4)

    ROI_LISTS = [
        ["Hip"],
        ["LTL"],
        ["precentral"],
        ["Hip", "LTL"],
        ["LTL", "Hip"],
        ["Hip", "precentral"],
        ["precentral", "Hip"],
    ]
    # load the range of frequencies from  the tfr results
    cluster_kwargs = {
        "roi": "Hip",
        "event_id": "words",
        "time_win": "preonset",
        "contrast_data": "postonset",
        "overlap_thresh": overlap_thresh,
        "spectral_method": "morlet",
        "spectral_data": "power",
        "remove_aperiodic": "irasa",
        "tfr_stat": "fdr",
        "PATH": PATH,
        "return_inds": False,
    }
    _, pha_freqs = get_significant_tfr_points(
        foi="theta",
        **cluster_kwargs,
    )
    _, amp_freqs = get_significant_tfr_points(
        foi="gamma",
        **cluster_kwargs,
    )

    event_id = "words"
    time_win_list = ["preonset", "postonset"]  # , "postoffset"]

    for time_win in time_win_list:
        # compute oscillatory features
        Parallel(n_jobs=-1)(
            delayed(compute_features)(
                sub_id,
                event_id,
                time_win,
                PATH,
                roi="Hip",
                overlap_thresh=overlap_thresh,
                foi_dict={"theta": pha_freqs},
            )
            for sub_id in config["EXP_INFO"]["sub_list"]
        )

        # compute phase amplitude coupling

        for roi_list in ROI_LISTS:
            Parallel(n_jobs=1)(
                delayed(compute_pac)(
                    sub_id,
                    event_id,
                    time_win,
                    PATH,
                    roi_list=roi_list,
                    n_perm=n_perm,
                    pac_method=pac_method,
                    spectral_method=spectral_method,
                    idpac=idpac,
                    range_pha=[np.min(pha_freqs), np.max(pha_freqs)],
                    range_amp=[np.min(amp_freqs), np.max(amp_freqs)],
                    overlap_thresh=overlap_thresh,
                )
                for sub_id in config["EXP_INFO"]["sub_list"]
            )
