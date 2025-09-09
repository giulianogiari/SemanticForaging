"""
Linear mixed effects analysis on time-averaged time-frequency data.
This is a replication of e_lme_pow.py, but focused on comparing the dimensionality of
semantic predictor (i.e., distance in 1D, 2D, 3D, and 300D space).

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import argparse
import json
import os
import sys

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymer4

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

sys.path.append(PATH["code"])

if not os.path.exists(os.path.join(PATH["lme"], "e_lme_distance")):
    os.makedirs(os.path.join(PATH["lme"], "e_lme_distance"))

from sf_lme import fit_lme, save_tables, backward_elimination
from sf_plotting import define_plotting_style, plot_point
from stats_timefrequency import compute_contrast, get_significant_tfr_points

define_plotting_style("paper")

"""
Collect input
"""
if __name__ == "__main__" and not hasattr(sys, "ps1"):
    parser = argparse.ArgumentParser(
        prog="e_lme_pow",
        description="linear mixed model on frequency band power",
    )
    parser.add_argument(
        "FOI",
        help="the frequency of interest",
        choices=["theta", "alpha", "beta", "gamma"],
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

print("Fitting lmm on ", FOI, "in", ROI)

"""
Define variables
"""
EVENT_ID = "words"
TIME_WIN = "preonset"
CONTRAST_DATA = "postonset"
SPECTRAL_DATA = "power"
SPECTRAL_METHOD = "morlet"
REMOVE_APERIODIC = "irasa"
CONTRAST_TYPE = "subtraction"
REFERENCE = "bipolar"
AVG_TIME = False
OVERLAP_THRESH = 1.5
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
# data selection
TFR_STAT = "fdr"
SWITCH = None  # "remove"
# models
MAXIMAL = True  # add random slopes
MODELS_LIST = [
    "distance_fasttext_300",
    "distance_fasttext_1",
    "distance_fasttext_2",
    "distance_fasttext_3",
]
# figures
AX_LABELS = {
    "distance_fasttext_300": "semantic\ndistance-300D",
    "distance_fasttext_1": "semantic\ndistance-1D",
    "distance_fasttext_2": "semantic\ndistance-2D",
    "distance_fasttext_3": "semantic\ndistance-3D",
}
FIG_FORMAT = "pdf"
PLOT_ASTERISK = True

"""
Load the data
"""
df_fname = os.path.join(
    PATH["tfr"],
    f"pow_{FOI}_desc-{EVENT_ID}-{TIME_WIN}-{SPECTRAL_DATA}-{SPECTRAL_METHOD}-{ROI}-"
    f"{REMOVE_APERIODIC}-{CONTRAST_DATA}-{str(OVERLAP_THRESH).replace('.', '')}-{AVG_TIME}.csv",
)
if os.path.exists(df_fname):
    df = pd.read_csv(df_fname)
else:
    # read the data through parallization
    spctrm, df, times, freqs = compute_contrast(
        contrast=CONTRAST_DATA,
        event_id=EVENT_ID,
        time_win=TIME_WIN,
        category="all",
        PATH=PATH,
        spectral_data=SPECTRAL_DATA,
        output_format="contacts-3D",
        roi=ROI,
        repetition="all",
        keeptrials="yes",
        avg_time=False,
        subj_list=SUBJ_LIST,
        reference=REFERENCE,
        spectral_method=SPECTRAL_METHOD,
        remove_aperiodic=REMOVE_APERIODIC,
        contrast_type=CONTRAST_TYPE,
        avg_trls=False,
        models_list=MODELS_LIST,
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
        "tfr_stat": TFR_STAT,
        "freqs": freqs,
        "times": times,
        "PATH": PATH,
    }
    time_inds, freq_inds = get_significant_tfr_points(
        roi=ROI,
        **cluster_kwargs,
    )
    if ROI == "LTL" and FOI == "theta":
        # intersect theta with alpha and retain only theta range common between hip and ltl
        _, freq_inds_hip = get_significant_tfr_points(
            roi="Hip",
            **cluster_kwargs,
        )
        freq_inds = np.all([freq_inds, freq_inds_hip], axis=0)
    df["pow"] = spctrm[:, freq_inds, :][..., time_inds].mean(axis=(1, 2))

    if FOI == "theta" or FOI == "gamma":
        assert df["pow"].mean() > 0

    """ save """
    df.to_csv(df_fname, index=False)


""" select only the switch points """
if SWITCH == "remove":
    df = df.loc[df["switch"] != 1].reset_index(drop=True)


"""
define the columns as categorical
"""
for k in [
    "subject",
    "category",
    "run",
    "repetition",
    "order",
    "word",
    "contacts",
    "hemisphere",
    "switch",
]:
    if k in df.columns:
        df[k] = df[k].astype(str).astype("category")

"""
Based on lme_viz we know that some of our predictors are correlated
we thus fit several models for model comparison
we will use dummy coding for the categorical predictor, where one level is set as the
reference (coded 0), and the other level is coded as 1. This will make the coefficient
reflect the difference between the two levels directly.
"""

for method in ["bambi", "pymer4"]:

    if method == "pymer4":
        kwargs_fit = {
            "factors": {"switch": ["0", "1"]},
            "ordered": True,
            "REML": True,
            "control": "optimizer='optimx', optCtrl=list(method='bobyqa', maxit=100000000)",
        }
        TRANSFORM_DATA = "rank-inverse"
        suffix = "_model.joblib"
    else:
        kwargs_fit = {}
        TRANSFORM_DATA = None  # no need to transform data for bambi
        suffix = ".nc"

    lme_fname = os.path.join(
        PATH["lme"],
        "e_lme_distance",
        f"lme_full_{method}_desc-{EVENT_ID}_{TIME_WIN}_{ROI}_{TRANSFORM_DATA}_{AVG_TIME}_"
        f"{str(OVERLAP_THRESH).replace('.', '')}_{CONTRAST_DATA}_"
        f"switch{SWITCH}_max{MAXIMAL}_pow{FOI}",
    )

    """
    Approach 1: Fit the full model
    """
    lmes = []
    lme_formula = f"pow ~ {' + '.join(MODELS_LIST)} + (1|subject)"
    if MAXIMAL:
        lme_formula = (
            f"pow ~ {' + '.join(MODELS_LIST)} + (1 + {' + '.join(MODELS_LIST)}|subject)"
        )

    normalize_predictors = MODELS_LIST

    if os.path.exists(lme_fname + suffix):
        print(f"loading lme: {lme_formula}")
        if method == "pymer4":
            fm = pymer4.io.load_model(lme_fname + suffix)
            tables = [pd.read_csv(lme_fname + "_anova_coefs.csv")]
            tables[0] = (
                tables[0].set_index("Predictor").reindex(MODELS_LIST).reset_index()
            )
        else:
            fm = az.from_netcdf(lme_fname + ".nc")
            tables = pd.read_csv(lme_fname + ".csv")
    else:
        fm = fit_lme(
            lme_formula,
            df.copy(),
            method=method,
            transform_data=TRANSFORM_DATA,
            normalize_predictors=normalize_predictors,
            kwargs_fit=kwargs_fit,
        )
        # save outputs from this iteration
        if method == "pymer4":
            tables = list(
                save_tables(
                    fm,
                    lme_fname,
                )
            )
            tables[0] = (
                tables[0].set_index("Predictor").reindex(MODELS_LIST).reset_index()
            )
        else:
            az.to_netcdf(fm, lme_fname + suffix)
            tables = az.summary(fm, var_names=MODELS_LIST)
            tables.to_csv(lme_fname + ".csv")
    lmes.append(fm)

    """ Plot model coefs """
    fig, ax = plt.subplots(1, 1, figsize=(3, 4) if method == "pymer4" else (4, 3))
    if method == "pymer4":
        ax = plot_point(
            tables[0], "Predictor", "Estimate", ax=ax, plot_asterisk=PLOT_ASTERISK
        )
        ax.set_xticklabels(
            [AX_LABELS[x.get_text()] for x in ax.get_xticklabels()], rotation=90
        )
        ax.set_xticks(range(len(MODELS_LIST)))
    else:
        az.plot_forest(
            fm,
            var_names=MODELS_LIST,
            combined=True,  # combine chains
            ax=ax,
            colors="k",
            show=False,
        )
        ax.set_yticklabels([AX_LABELS[x.get_text()] for x in ax.get_yticklabels()])
        ax.axvline(0, linestyle="--", color="red")
        ax.set_xlabel("Posterior Estimate (β)", fontsize=13)
    ax.set_title(FOI)
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"lme_full_{method}_desc-{EVENT_ID}_{TIME_WIN}_{ROI}_{str(OVERLAP_THRESH).replace('.', '')}_{CONTRAST_DATA}_"
            f"{TRANSFORM_DATA}_switch{SWITCH}_pow{FOI}_coefs.{FIG_FORMAT}",
        ),
        dpi=300,
    )

    """
    Approach 2:
    Individual predictors model
    """
    lmes_single = []
    for p in MODELS_LIST:
        lme_s_fname = os.path.join(
            PATH["lme"],
            "e_lme_distance",
            f"lme_{p}_{method}_desc-{EVENT_ID}_{TIME_WIN}_{ROI}_"
            f"{TRANSFORM_DATA}_{AVG_TIME}_{str(OVERLAP_THRESH).replace('.', '')}_{CONTRAST_DATA}_"
            f"switch{SWITCH}_max{MAXIMAL}_pow{FOI}",
        )
        if os.path.exists(lme_s_fname + suffix):
            if method == "pymer4":
                lme_s = pymer4.io.load_model(lme_s_fname + "_model.joblib")
            else:
                lme_s = az.from_netcdf(lme_s_fname + suffix)
        else:
            if MAXIMAL:
                lme_formula = f"pow ~ {p} + (1 + {p} | subject)"
            else:
                lme_formula = f"pow ~ {p} + (1 | subject)"
            # fit the model
            lme_s = fit_lme(
                lme_formula,
                df.copy(),
                method=method,
                transform_data=TRANSFORM_DATA,
                normalize_predictors=[p] if p != "switch" else [],
                kwargs_fit=kwargs_fit,
            )
            if method == "pymer4":
                save_tables(lme_s, lme_s_fname)
            else:
                az.to_netcdf(lme_s, lme_s_fname + suffix)
                az.summary(lme_s, var_names=p).to_csv(lme_s_fname + ".csv")

        lmes_single.append(lme_s)

    """ plot single model coefs together """
    fig, ax = plt.subplots(1, 1, figsize=(3, 4) if method == "pymer4" else (4, 3))
    if method == "pymer4":
        bics = {
            k: []
            for k in [
                "model",
                "BIC",
                "AIC",
                "Predictor",
                "Estimate",
                "2.5_ci",
                "97.5_ci",
                "F-stat",
                "P-val",
            ]
        }
        for lme in lmes_single:
            bics["model"].append(lme.formula)
            bics["BIC"].append(lme.BIC)
            bics["AIC"].append(lme.AIC)
            bics["Estimate"].append(lme.coefs.iloc[1]["Estimate"])
            bics["Predictor"].append(lme.anova().iloc[0].reset_index().columns[1])
            bics["2.5_ci"].append(lme.coefs.iloc[1]["2.5_ci"])
            bics["97.5_ci"].append(lme.coefs.iloc[1]["97.5_ci"])
            bics["F-stat"].append(lme.anova().iloc[0]["F-stat"])
            bics["P-val"].append(lme.anova().iloc[0]["P-val"])
        bics = pd.DataFrame(bics)
        # reorder
        bics = bics.set_index("Predictor").reindex(MODELS_LIST).reset_index()

        ax = plot_point(
            bics, "Predictor", "Estimate", ax=ax, plot_asterisk=PLOT_ASTERISK
        )
        ax.set_xticks(range(len(MODELS_LIST)))
        ax.set_xticklabels(
            [AX_LABELS[x.get_text()] for x in ax.get_xticklabels()], rotation=90
        )
    else:
        az.plot_forest(
            az.convert_to_inference_data(
                obj={p: m.posterior[p] for p, m in zip(MODELS_LIST, lmes_single)}
            ),
            var_names=MODELS_LIST,
            combined=True,  # combine chains
            colors="k",
            ax=ax,
        )
        ax.axvline(0, linestyle="--", color="red")
        ax.set_yticklabels([AX_LABELS[x.get_text()] for x in ax.get_yticklabels()])
        ax.set_xlabel("Posterior Estimate (β)", fontsize=13)

    ax.set_title(FOI)

    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"lme_individual_{method}_desc-{EVENT_ID}_{TIME_WIN}_{ROI}_{str(OVERLAP_THRESH).replace('.', '')}_{CONTRAST_DATA}_"
            f"{TRANSFORM_DATA}_switch{SWITCH}_pow{FOI}_coefs.{FIG_FORMAT}",
        ),
        dpi=300,
    )
