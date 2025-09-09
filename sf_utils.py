"""
Utility functions

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import os
import mne
import numpy as np
import pandas as pd
import scipy
from sf_preprocessing import load_epochs


def save_test_results(
    m: float, sd: float, test_results: scipy.stats._stats_py.TtestResult, fname: str
) -> None:
    """
    Save t test results as table

    Parameters
    ----------
    m : float
        mean of the sample
    sd : float
        standard deviation of the sample
    test_results : scipy.stats._stats_py.TtestResult
        t test results
    fname : str
        file name to save the table

    Returns
    -------
    None

    """
    # save t test results as table
    pd.DataFrame(
        {
            "t": test_results.statistic,
            "p": test_results.pvalue,
            "df": test_results.df,
            "mean": m,
            "sd": sd,
            "ci_low": test_results.confidence_interval(0.975)[0],
            "ci_high": test_results.confidence_interval(0.975)[1],
        },
        index=[0],
    ).to_csv(
        fname,
        index=False,
    )


def get_consecutive_points(mask: np.ndarray) -> np.ndarray:
    # TODO: this is implemented only for 1d arrays
    # group mask by consecutive frequencies
    mask = np.nonzero(mask)[0]
    if len(mask) == 0:
        print("No significant points found")
        sig_x_ind = None
    else:
        split_ind = np.nonzero(np.diff(mask) > 1)[0]
        sig_x_ind = np.split(mask, split_ind + 1)
    return sig_x_ind
