"""
Aperiodic fit of iEEG data.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import fractions
import os

import mne
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from mne.time_frequency.tfr import EpochsTFRArray
from scipy import signal
from sf_preprocessing import load_epochs
from sf_timefrequency import get_tfr_parameters
from specparam import Bands, SpectralTimeEventModel


def _compute_irasa(sig, fs, freqs, n_cycles=None, hset=None, thresh=None):
    """Separate aperiodic and periodic components using IRASA.
    this is a modified version of https://github.com/neurodsp-tools/neurodsp/blob/main/neurodsp/aperiodic/irasa.py#L69
    Parameters
    ----------
    sig : array
        Time series.
    fs : float
        The sampling frequency of sig.
    freqs : tuple, optional
        Frequency range to restrict the analysis to.
    hset : 1d array, optional
        Resampling factors used in IRASA calculation.
        If not provided, defaults to values from 1.1 to 1.9 with an increment of 0.05.

    Returns
    -------
    psd_aperiodic : array
        The aperiodic component of the power spectrum.

    Notes
    -----
    Irregular-Resampling Auto-Spectral Analysis (IRASA) is an algorithm ([1]_) that aims to
    separate 1/f and periodic components by resampling time series and computing power spectra,
    averaging away any activity that is frequency specific to isolate the aperiodic component.

    References
    ----------
    .. [1] Wen, H., & Liu, Z. (2016). Separating Fractal and Oscillatory Components in
           the Power Spectrum of Neurophysiological Signal. Brain Topography, 29(1), 13–26.
           DOI: https://doi.org/10.1007/s10548-015-0448-0

    """

    # Check & get the resampling factors, with rounding to avoid floating point precision errors
    hset = np.arange(1.1, 1.95, 0.05) if hset is None else hset
    hset = np.round(hset, 4)

    # Do the IRASA resampling procedure
    psds = []
    for ind, h_val in enumerate(hset):

        # Get the up-sampling / down-sampling (h, 1/h) factors as integers
        rat = fractions.Fraction(str(h_val))
        up, dn = rat.numerator, rat.denominator

        # Resample signal
        sig_up = signal.resample_poly(sig, up, dn, axis=-1)
        sig_dn = signal.resample_poly(sig, dn, up, axis=-1)

        psd_up = mne.time_frequency.tfr_array_morlet(
            sig_up[None, None, :],
            fs * h_val,
            freqs,
            output="power",
            n_cycles=n_cycles,
            zero_mean=True,
        )
        psd_up = psd_up.mean(-1)  # average time
        psd_dn = mne.time_frequency.tfr_array_morlet(
            sig_dn[None, None, :],
            fs / h_val,
            freqs,
            output="power",
            n_cycles=n_cycles,
            zero_mean=True,
        )
        psd_dn = psd_dn.mean(-1)  # average time

        # Calculate the geometric mean of h and 1/h
        psds.append(np.sqrt(psd_up * psd_dn))

    # Take the median resampled spectra, as an estimate of the aperiodic component
    psd_aperiodic = np.median(psds, axis=0).squeeze()

    return psd_aperiodic


def aperiodic_fit(
    sub_id,
    event_id,
    time_win,
    PATH,
    ap_method,
    spectral_method="morlet",
    reference="bipolar",
    category="all",
    repetition="all",
    overlap_thresh=1.5,
    edge_time=0.5,
    roi_list=["Hip"],
    keeptrials="yes",
):
    """
    Fit and remove the aperiodic component from the power spectrum
    """

    for roi in roi_list:
        ap_fname = os.path.join(
            PATH["tfr"],
            f"{sub_id}_task-foraging_desc-{event_id}-{time_win}-{str(overlap_thresh).replace('.', '')}"
            f"-{spectral_method}-{ap_method}-{reference}-"
            f"{keeptrials}-{category}-{repetition}-{roi}-tfr.h5",
        )

        if not os.path.exists(ap_fname):

            assert spectral_method == "morlet"
            epochs, electrodes = load_epochs(
                sub_id,
                event_id,
                time_win,
                PATH=PATH,
                overlap_thresh=overlap_thresh,
                edge_time=edge_time,
                reference=reference,
                roi_list=[roi],
                keep_good_trials=True,
            )
            # skip if the participant does not have contacts in roi
            if epochs is None and roi == "precentral":
                print(f"No epochs for {sub_id} {roi}")
                continue

            freqs, width = get_tfr_parameters(
                spectral_method, [3, 145], 50, [3, 5], edge_time=edge_time
            )

            metadata = epochs.metadata
            drop_log = epochs.drop_log

            print("Computing irasa")
            # compute the power spectrum
            ts = epochs.get_data()

            spctrm = [
                [
                    _compute_irasa(
                        ts[i_trl, i_ch, :],
                        epochs.info["sfreq"],
                        freqs=freqs,
                        hset=np.arange(1.1, 1.75, 0.05),
                        n_cycles=width,
                    )
                    for i_ch in range(len(epochs.ch_names))
                ]
                for i_trl in range(ts.shape[0])
            ]
            # create tfr epochs object
            # add here the drop_log, otherwise it will throw an error when subselecting trials
            tfr = mne.time_frequency.EpochsTFRArray(
                epochs.info,
                np.array(spctrm)[..., None],
                [epochs.times[0]],
                freqs,
                metadata=metadata,
                drop_log=drop_log,
            )

            # save the data
            tfr.save(ap_fname)


if __name__ == "__main__":

    import json
    import sys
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

    parser = argparse.ArgumentParser(description="Aperiodic fit")
    parser.add_argument(
        "--n_jobs", type=int, default=1, help="Number of jobs to run in parallel"
    )
    args = parser.parse_args()

    spectral_data = "power"

    for event_id in ["words", "resting", "silence"]:

        if event_id == "words":
            time_win_list = ["preonset", "postonset", "postoffset"]
        else:
            time_win_list = ["onset"]

        for time_win in time_win_list:
            Parallel(n_jobs=args.n_jobs)(
                delayed(aperiodic_fit)(
                    sub_id,
                    event_id,
                    time_win,
                    PATH,
                    "irasa",
                    spectral_method="morlet",
                    reference="bipolar",
                    category="all",
                    repetition="all",
                    overlap_thresh=1.5,
                    roi_list=(
                        ["Hip", "LTL", "precentral"]
                        if time_win == "preonset" or time_win == "postonset"
                        else ["Hip"]
                    ),
                    keeptrials="yes",
                )
                for sub_id in config["EXP_INFO"]["sub_list"]
            )
