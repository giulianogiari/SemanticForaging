"""
Test modulation of PAC by different predictors using linear mixed-effects models
Both within and between regions

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymer4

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

if not os.path.exists(os.path.join(PATH["lme"], "g_lme_pac")):
    os.makedirs(os.path.join(PATH["lme"], "g_lme_pac"))

from sf_beh import load_beh_data, match_trials_metadata
from sf_lme import backward_elimination, fit_lme, io_lme, save_tables
from sf_pac import load_pac
from sf_plotting import define_plotting_style, plot_point

define_plotting_style("paper")

"""
Define the variables of interest
"""
EVENT_ID = "words"
TIME_WIN_LIST = ["preonset"]
REFERENCE = "bipolar"
ROI_LIST = ["Hip+LTL", "LTL+Hip"]
PAC_METHOD = "pac"
IDPAC = (2, 1, 4)
OVERLAP_THRESH = 1.5
N_PERM = 200
SUBJ_LIST = config["EXP_INFO"]["sub_list"]
if any(["precentral" in x for x in ROI_LIST]):
    SUBJ_LIST.remove("sub-04")
    SUBJ_LIST.remove("sub-07")
    SUBJ_LIST.remove("sub-10")
    SUBJ_LIST.remove("sub-11")
    SUBJ_LIST.remove("sub-15")
    SUBJ_LIST.remove("sub-16")
    SUBJ_LIST.remove("sub-17")
    SUBJ_LIST.remove("sub-18")
    SUBJ_LIST.remove("sub-20")
# mixed model
SELECT_SWITCH = False
MAXIMAL = True
MODELS_LIST = [
    "distance_fasttext_300",
    "distance_time",
    "switch_simdrop",
    "zipf",
]
# plotting
FIG_FORMAT = "png"
AX_LABELS = {
    "distance_fasttext_300": "semantic\ndistance",
    "distance_time": "temporal\ndistance",
    "switch_simdrop": "switch",
    "zipf": "linguistic\nfrequency",
}
PLOT_ASTERISK = True

"""
Load the data
"""
df_fname = os.path.join(
    PATH["pac"],
    f"{EVENT_ID}_{'-'.join(TIME_WIN_LIST)}_{'-'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_pac.csv",
)

if os.path.exists(df_fname):
    df = pd.read_csv(df_fname)
else:
    df = pd.DataFrame()
    for i_roi, roi in enumerate(ROI_LIST):
        for time_win in TIME_WIN_LIST:

            TOI = [-1, 0] if time_win == "preonset" else [0, 1]

            # select the phase*amplitude frequencies within the significant cluster
            npz = np.load(
                os.path.join(
                    config["PATH"]["pac"],
                    f"{time_win}-{REFERENCE}-{roi}-{str(OVERLAP_THRESH).replace('.', '')}-"
                    f"{''.join([str(x) for x in IDPAC])}-{TOI[0]}to{TOI[1]}-False"
                    f"-{N_PERM}-hilbert-{PAC_METHOD}.npz",
                ),
            )
            mask = npz["mask"].squeeze()
            f_pha_mask = npz["f_pha"]
            f_amp_mask = npz["f_amp"]
            assert len(f_pha_mask) == mask.shape[1]
            assert len(f_amp_mask) == mask.shape[0]
            amp_inds, pha_inds = np.nonzero(mask)

            """load the pac values"""
            for i_sub, sub_id in enumerate(SUBJ_LIST):

                electrodes, pac, f_pha, f_amp, metadata = load_pac(
                    sub_id,
                    EVENT_ID,
                    toi=TOI,
                    time_win=time_win,
                    roi_list=[roi],
                    output_format="contacts",
                    reference=REFERENCE,
                    overlap_thresh=OVERLAP_THRESH,
                    PATH=PATH,
                    pac_method=PAC_METHOD,
                    idpac=IDPAC,
                    n_perm=N_PERM,
                    spectral_method="hilbert",
                    models_list=MODELS_LIST,
                )
                assert len(f_amp_mask) == pac.shape[1]
                assert len(f_pha_mask) == pac.shape[2]
                # select the phase*amplitude values within the significant cluster
                pac = pac[:, amp_inds, pha_inds, :].mean(1, keepdims=True)

                electrodes.drop("sub_id", axis=1, inplace=True)
                sub_df = pd.DataFrame()
                for i_elec, row_elec in electrodes.iterrows():
                    tmp = pd.concat(
                        [
                            pd.concat([row_elec] * len(metadata), axis=1).T.reset_index(
                                drop=True
                            ),
                            metadata,
                        ],
                        axis=1,
                    )
                    tmp["pac"] = pac[i_elec, ...].squeeze()
                    sub_df = pd.concat([sub_df, tmp])
                sub_df.reset_index(drop=True, inplace=True)
                sub_df["subject"] = sub_id

                assert len(sub_df) == len(metadata) * len(electrodes)

                # add info about the roi combination for cross region pac
                if len(ROI_LIST) > 1:
                    sub_df["combination"] = roi
                if len(TIME_WIN_LIST) > 1:
                    sub_df["time_win"] = time_win

                df = pd.concat([df, sub_df], ignore_index=True, axis=0)

    df.reset_index(drop=True, inplace=True)

    df.to_csv(
        df_fname,
        index=False,
    )

# remove columns
df.drop("toi", axis=1, inplace=True)

# define the columns as categorical
for k in [
    "subject",
    "category",
    "run",
    "repetition",
    "order",
    "word",
    "contacts",
    "hemisphere",
    "switch_simdrop",
    "combination",
    "time_win",
]:
    if k in df.columns:
        df[k] = df[k].astype(str).astype("category")

""" select only the switch points """
if SELECT_SWITCH:
    df = df.loc[
        (df["relative_order_backward_simdrop"] == -1)
        | (df["relative_order_backward_simdrop"] == 0)
    ].reset_index(drop=True)


# add combination to models, this is to avoid errors when loading pac data
if len(ROI_LIST) > 1:
    MODELS_LIST.append("combination")
    AX_LABELS = AX_LABELS | {"combination": "region\ncombination"}
if len(TIME_WIN_LIST) > 1:
    MODELS_LIST = ["switch", "time_win", "switch:time_win"]
    AX_LABELS = AX_LABELS | {
        "switch": "switch",
        "time_win": "time window",
        "switch:time_win": "switch x \ntime window",
    }


for method in ["pymer4", "bambi"]:

    if method == "pymer4":
        # - https://eshinjolly.com/pymer4/auto_examples/example_02_categorical.html#polynomial-contrast-coding
        # this ensures valid type III sum of squares
        # - https://www.rdocumentation.org/packages/optimx/versions/2024-12.2/topics/optimx
        # for details about the optimizer
        kwargs_fit = {
            "factors": {"switch": ["0", "1"]},
            "ordered": True,
            "REML": True,
            "control": "optimizer='optimx', optCtrl=list(method='bobyqa', maxit=100000000)",
        }
        if len(ROI_LIST) > 1:
            kwargs_fit["factors"]["combination"] = ROI_LIST
        if len(TIME_WIN_LIST) > 1:
            kwargs_fit["factors"]["time_win"] = TIME_WIN_LIST
        TRANSFORM_DATA = "rank-inverse"
        suffix = "_model.joblib"
    else:
        kwargs_fit = {}
        TRANSFORM_DATA = None  # no need to transform data for bambi
        suffix = ".nc"
        df["switch"] = pd.Categorical(df["switch"], categories=["0", "1"], ordered=True)
        if len(TIME_WIN_LIST) > 1:
            df["time_win"] = pd.Categorical(
                df["time_win"], categories=TIME_WIN_LIST, ordered=False
            )
        if len(ROI_LIST) > 1:
            df["combination"] = pd.Categorical(
                df["combination"], categories=ROI_LIST, ordered=False
            )

    lme_fname = os.path.join(
        PATH["lme"],
        "g_lme_pac",
        f"lme_full_{method}_desc-{EVENT_ID}_{'-'.join(TIME_WIN_LIST)}_"
        f"{'-'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_"
        f"{TRANSFORM_DATA}_switch{SELECT_SWITCH}_max{MAXIMAL}_pac",
    )

    """
    Approach 1: Fit the full model
    """
    lme_formula = f"pac ~ {' + '.join(MODELS_LIST)} + (1|subject)"
    if MAXIMAL:
        lme_formula = (
            f"pac ~ {' + '.join(MODELS_LIST)} + (1 + {' + '.join(MODELS_LIST)}|subject)"
        )

    normalize_predictors = ["distance_time", "distance_fasttext_300", "zipf"]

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
    ax.set_title("Theta-gamma PAC", fontsize=8)
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"lme_full_{method}_desc-{EVENT_ID}_{'-'.join(TIME_WIN_LIST)}_{'-'.join(ROI_LIST)}_"
            f"{TRANSFORM_DATA}_switch{SELECT_SWITCH}_max{MAXIMAL}_pac_coefs.{FIG_FORMAT}",
        ),
        dpi=300,
    )

    """
    Approach 2:
    Individual predictors model
    """
    if len(TIME_WIN_LIST) > 1:
        continue

    lmes_ind = []
    for p in MODELS_LIST:
        lme_ind_fname = os.path.join(
            PATH["lme"],
            "g_lme_pac",
            f"lme_{p}_{method}_desc-{EVENT_ID}_{'-'.join(TIME_WIN_LIST)}_"
            f"{'-'.join(ROI_LIST)}_{''.join([str(x) for x in IDPAC])}_{TRANSFORM_DATA}_"
            f"switch{SELECT_SWITCH}_max{MAXIMAL}_pac",
        )
        if os.path.exists(lme_ind_fname + suffix):
            if method == "pymer4":
                im = pymer4.io.load_model(lme_ind_fname + "_model.joblib")
            else:
                im = az.from_netcdf(lme_ind_fname + suffix)
        else:
            if MAXIMAL:
                lme_formula = f"pac ~ {p} + (1 + {p} | subject)"
            else:
                lme_formula = f"pac ~ {p} + (1 | subject)"
            # fit the model
            im = fit_lme(
                lme_formula,
                df.copy(),
                method=method,
                transform_data=TRANSFORM_DATA,
                normalize_predictors=(
                    [p]
                    if "switch" not in p
                    and "time_win" not in p
                    and "combination" not in p
                    else []
                ),
                kwargs_fit=kwargs_fit,
            )
            if method == "pymer4":
                save_tables(im, lme_ind_fname)
            else:
                az.to_netcdf(im, lme_ind_fname + suffix)
                az.summary(im, var_names=p).to_csv(lme_ind_fname + ".csv")

        lmes_ind.append(im)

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
        for lme in lmes_ind:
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
                obj={p: m.posterior[p] for p, m in zip(MODELS_LIST, lmes_ind)}
            ),
            var_names=MODELS_LIST,
            combined=True,  # combine chains
            colors="k",
            ax=ax,
        )
        ax.axvline(0, linestyle="--", color="red")
        ax.set_yticklabels([AX_LABELS[x.get_text()] for x in ax.get_yticklabels()])
        ax.set_xlabel("Posterior Estimate (β)", fontsize=13)

    ax.set_title("Theta-gamma PAC", fontsize=8)

    fig.tight_layout()
    fig.savefig(
        os.path.join(
            PATH["fig"],
            f"lme_individual_{method}_desc-{EVENT_ID}_{'-'.join(TIME_WIN_LIST)}_"
            f"{'-'.join(ROI_LIST)}_{TRANSFORM_DATA}_switch{SELECT_SWITCH}"
            f"_max{MAXIMAL}_pac_coefs.{FIG_FORMAT}",
        ),
        dpi=300,
    )
