"""
Functions to compute linear mixed models

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import os
import re
import warnings

import arviz as az
import bambi as bmb
import h5py
import numpy as np
import pandas as pd
import pymer4
from patsy.contrasts import Sum, Poly
from pymer4.models import Lmer
from rpy2.robjects import pandas2ri
from scipy import stats
from typing import Union

# ignore warnings from pymer4
warnings.filterwarnings("ignore", category=DeprecationWarning)

"""
Enable automatic conversion of pandas dataframes to R dataframes
this is needed to run permutations, otherwise an error will be raised
"""
pandas2ri.activate()


def _get_variables(formula: str, df: pd.DataFrame) -> list:
    # check that the predictors in the formula are in the metadata
    variables = re.findall(r"\w+", formula)
    # remove 1s or 0s from predictors
    variables = [
        variable for variable in variables if (variable != "1") and (variable != "0")
    ]
    for variable in set(variables):
        if variable not in df.columns:
            raise ValueError(f"Predictor {variable} not in metadata")
    # remove duplicates (this happens with maximal/interactions) while keeping the order
    variables = list(dict.fromkeys(variables))
    return variables


def fit_lme(
    lme_formula: str,
    metadata_df: pd.DataFrame,
    data: Union[None, np.array] = None,
    transform_data: Union[None, str] = None,
    normalize_predictors: list = [],
    method: str = "pymer4",
    kwargs_fit: dict = {},
    kwargs_init: dict = {},
) -> Union[pymer4.models.Lmer, az.data.inference_data.InferenceData]:
    """
    Fit linear mixed model

    Parameters
    ----------
    lme_formula : str
        Formula for the linear mixed model
    metadata_df : pd.DataFrame
        Metadata for the model
    data : np.ndarray
        Data for the model, if not present in metadata_df
    transform_data : str
        Transformation to apply to the data
    normalize_predictors : list
        List of predictors to standardize
    kwargs_fit : dict
        Additional arguments for the fit method
    kwargs_init : dict
        Additional arguments for the Lmer initialization

    Returns
    -------
    lme : pymer4.models.Lmer
        Fitted linear mixed model object

    """
    assert (
        "-" not in lme_formula
    ), 'Please remove the "-" from the formula'  # otherwise pymer4 will throw an error

    if data is not None:
        # check data and metadata have the same length
        assert len(data) == len(metadata_df)
        # add data to metadata
        metadata_df.loc[:, "data"] = data

    print("Fitting model: ", lme_formula)

    # get the variables in the formula
    variables = _get_variables(lme_formula, metadata_df)

    # Remove nans, ie. the first word of each foraging block
    metadata_df = metadata_df.loc[metadata_df["trl_id"] != 1]
    # if any([metadata_df[x].isna().any() for x in variables]):
    #     print("Removing rows with nans in predictors")
    #     nan_ind = np.any([metadata_df[x].isna().values for x in variables], axis=0)
    #     metadata_df = metadata_df.loc[~nan_ind].reset_index(drop=True)

    if transform_data is not None:
        data_column = variables[0]
        print(f"Transforming {data_column} with {transform_data}")
        if transform_data == "rank-inverse":
            # rank-based inverse normal transformation
            metadata_df[data_column] = stats.norm.ppf(
                stats.rankdata(metadata_df[data_column]) / (len(metadata_df) + 1)
            )
        elif transform_data == "zscore":
            # z-score transformation
            metadata_df[data_column] = stats.zscore(metadata_df[data_column].values)
        else:
            raise ValueError(f"Transformation {transform_data} not recognized")

    # standardize the predictors
    if len(normalize_predictors) > 0:
        for pred in normalize_predictors:
            # check that the predictor is numeric
            assert metadata_df[pred].dtype in [float, int], f"{pred} is not numeric"
            print(f"Standardizing {pred}")
            metadata_df.loc[:, pred] = stats.zscore(metadata_df.loc[:, pred].values)

    if method == "pymer4":
        # fit linear mixed model
        # https://eshinjolly.com/pymer4/auto_examples/example_01_basic_usage.html#multi-level-models
        lme = Lmer(lme_formula, data=metadata_df, **kwargs_init)
        lme.fit(summarize=False, **kwargs_fit)
        # check convergence
        # in case of convergence errors, check this
        # https://stats.stackexchange.com/questions/242109/model-failed-to-converge-warning-in-lmer
        if any(["failed to converge" in x for x in lme.warnings]):
            raise RuntimeError(f"model {lme_formula} failed to converge")
        # https://eshinjolly.com/pymer4/auto_examples/example_03_posthoc.html#sphx-glr-auto-examples-example-03-posthoc-py
        lme.anova()
    elif method == "bambi":
        # tell bambi how to treat the categorical switch variable
        # here we use sum coding, which for a two level variable corresponds to polynomial
        # lme_formula = lme_formula.replace("switch", "C(switch, Sum)")
        # define priors
        priors = {v: bmb.Prior("Normal", mu=0, sigma=1) for v in variables}

        # https://bambinos.github.io/bambi/notebooks/multi-level_regression.html
        model = bmb.Model(
            lme_formula,
            metadata_df,
            family="gaussian",
            categorical=[
                x
                for x in ["switch", "subject", "time_win", "combination"]
                if x in metadata_df.columns
            ],
            center_predictors=False,
            priors=priors
            | {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
                "sigma": bmb.Prior("HalfNormal", sigma=1),
            },
            **kwargs_init,
        )
        # and fit
        lme = model.fit(
            draws=4000,
            tune=1000,
            cores=4,
            random_seed=427391028,
            progressbar=False,
            target_accept=0.95,  # increase acceptance rate to reduce divergence
            idata_kwargs={
                "log_likelihood": True
            },  # to store ll and do model comparison
            **kwargs_fit,
        )

        # fitting checks
        summary = az.summary(lme)
        main_effects = pd.concat(
            [
                summary.loc[
                    (summary.index.str.startswith(x))
                    & (["|" not in y for y in summary.index.values])
                ]
                for x in variables[1:]
            ]
        )
        if not all(summary["ess_bulk"] > 1000):
            warnings.warn(
                "Warning: model fitting for some parameters resulted in ess_bulk < 1000"
            )
            assert all(
                main_effects["ess_bulk"] >= 1000
            ), "main effects did not have enough uncorrelated samples"
        if not all(summary["r_hat"] < 1.1):
            warnings.warn(
                "Warning: model fitting for some parameters resulted in r_hat != 1"
            )
            assert all(
                main_effects["r_hat"] < 1.1
            ), "main effects did not converge across chains"
        divs = lme.sample_stats["diverging"].sum().item()
        if divs != 0:
            warnings.warn(f"Warning: {divs} divergent transitions detected!")

    return lme


def io_lme(
    lmes: list,
    lme_fname: str,
    freqs: np.ndarray,
    times: np.ndarray,
    formula: str,
    models_list=["distance_fasttext_300", "distance_time"],
    variables_list=[
        "Estimate",
        "2.5_ci",
        "97.5_ci",
        "F-stat",
        "P-val",
    ],
) -> tuple:
    """
    Save or load the linear mixed model results

    Parameters
    ----------
    lmes : list
        List of linear mixed models
    lme_fname : str
        Path to the h5 file
    freqs : np.ndarray
        Array of frequencies
    times : np.ndarray
        Array of times
    models_list : list
        List of models
    variables_list : list
        List of variables to save

    Returns
    -------
    results : dict
        Dictionary with the results of the linear mixed models
    freqs : numpy.ndarray
        Array of frequencies
    times : numpy.ndarray
        Array of times

    """

    # initialize arrays to store results
    results = {pred: {k: [] for k in variables_list} for pred in models_list}

    # save the dictionary as h5 file, if it does not exist and there are no new results
    if os.path.exists(lme_fname) and not lmes:
        print(f"loading {lme_fname}")
        with h5py.File(lme_fname, "r") as f:
            results = {
                pred: {k: np.array(f[pred][k][:]) for k in variables_list}
                for pred in f.keys()
                if pred not in ["freqs", "times", "formula"]
            }
            freqs = f["freqs"][:]
            times = f["times"][:]
            assert (
                formula == f["formula"].asstr()[()]
            ), "The formula is not the same as the one used to create the file"
    else:
        for pred in models_list:
            # extract the relevant information from the lme object
            for i_model, lme in enumerate(lmes):
                # get the index corresponding to the current predictor
                ind_coef = [pred in x for x in lme.coefs.index]
                assert (
                    np.nonzero(ind_coef)[0].shape[0] == 1
                ), f"More than one coefficient index found for {pred}"
                ind_aov = [pred in x for x in lme.anova_results.index]
                assert (
                    np.nonzero(ind_aov)[0].shape[0] == 1
                ), f"More than one anova index found for {pred}"

                for k in variables_list:
                    if k == "F-stat" or k == "P-val":
                        # x = [x for x in lme.anova_results.columns if "stat" in x][0]
                        results[pred][k].append(
                            lme.anova_results.loc[ind_aov, k].values[0]
                        )
                    elif k == "AIC" or k == "BIC":
                        results[pred][k].append(lme.__getattribute__(k))
                    else:
                        results[pred][k].append(lme.coefs.loc[ind_coef, k].values[0])

            with h5py.File(lme_fname, "w") as f:
                for pred in results.keys():
                    for k in variables_list:
                        f.create_dataset(
                            f"{pred}/{k}",
                            data=np.array(results[pred][k]),
                            compression="gzip",
                            compression_opts=9,
                        )

                f.create_dataset("freqs", data=freqs)
                f.create_dataset("times", data=times)
                f.create_dataset("formula", data=formula)

    return results, freqs, times


def save_tables(model_object, fname):
    """save an lme object along useful csv table"""
    # save the model
    pymer4.io.save_model(
        model_object,
        fname + "_model.joblib",
    )

    # test for normality of residuals
    stat, p = stats.normaltest(model_object.data.residuals.values)
    normaltest = pd.DataFrame(
        {
            "statistic": stat,
            "p-value": p,
            "sig": p < 0.05,
        },
        index=[0],
    )
    normaltest.to_csv(
        fname + "_normality.csv",
        index=False,
    )

    # save the coefficient table
    coefs = model_object.coefs.reset_index()
    coefs.to_csv(
        fname + "_coefs.csv",
        index=False,
    )

    """ reorgaize output table to make it more readable """
    # Remove 1 from switch predictor
    coefs.drop(["Sig", "P-val", "T-stat", "DF"], axis=1, inplace=True)
    for k in [
        "switch_simdrop1",
        "distance_fasttext_300:switch_simdrop",
        "roi1",
        "distance_fasttext_300:roi1",
        "time_win1",
        "switch_simdrop1:time_win1",
        "combination1",
    ]:
        if k in coefs["index"].values:
            coefs.loc[coefs["index"].values == k, "index"] = re.sub(r"1", "", k)
    anova_results = model_object.anova()
    full_table = anova_results.merge(
        coefs, left_index=True, right_on="index", how="left"
    )
    # reorder columns for better visualization
    full_table = full_table[
        [
            "index",
            "Estimate",
            "2.5_ci",
            "97.5_ci",
            "SE",
            "SS",
            "MS",
            "NumDF",
            "DenomDF",
            "F-stat",
            "P-val",
            "Sig",
        ]
    ]
    full_table.rename({"index": "Predictor"}, axis=1, inplace=True)
    full_table.to_csv(
        fname + "_anova_coefs.csv",
        index=False,
    )

    # save the anova table
    anova = model_object.anova().reset_index()
    anova.to_csv(
        fname + "_anova.csv",
        index=False,
    )

    return full_table, coefs, anova, normaltest


def remove_all_occurrences(formula, predictor):
    """
    Removes all occurrences of a predictor from a mixed model formula
    """
    # Remove predictor in fixed effects (including interactions)
    formula = re.sub(rf"([+\-*/])?\s*\b{predictor}\b\s*([+\-*/])?", r"\1\2", formula)

    # Remove predictor in random effects, including zero-correlation terms
    formula = re.sub(
        rf"\(\s*[^|()]*\b{predictor}\b[^|()]*\s*\|\s*subject\s*\)\+?", "", formula
    )
    # Remove empty random effects
    formula = re.sub(r"\(\s*0*\+*\s*\|\s*subject\s*\)\+?", "", formula)

    # Remove any leftover standalone operators (+, *, /, -) that were left hanging
    formula = re.sub(r"\+\s*\+", "+", formula)  # Remove double plus
    formula = re.sub(r"\+\s*$", "", formula)  # Remove trailing plus
    formula = re.sub(r"^\s*\+", "", formula)  # Remove leading plus

    # remove any remaining +| or ~+ operators
    formula = re.sub(r"\+\s*\|", "|", formula)  # Remove +|
    formula = re.sub(r"~\+\s*", "~", formula)  # Remove ~+

    return formula


def backward_elimination(
    rm,
    df,
    transform_data,
    normalize_predictors,
    lme_fname,
    fixed_p_thresh=0.05,
    min_predictors=1,
    kwargs_fit=dict(),
):
    """
    Find the best model via backward elimination
    """

    step_models = []
    step = 0
    while True:
        # update step index
        step += 1
        # get p-values for fixed effects
        anova_table = rm.anova().reset_index()

        if any(anova_table["P-val"] > fixed_p_thresh):
            # Remove the predictor with the highest p-value
            drop_ind = anova_table[
                "P-val"
            ].argmax()  # Get the term with the max p-value
            drop_term = anova_table.iloc[drop_ind]["index"]

            print(f"removing {drop_term} from predictors and refitting the model")

            # Update the model by dropping the predictor
            new_formula = remove_all_occurrences(rm.formula, drop_term)
            if drop_term in normalize_predictors:
                normalize_predictors = [
                    x for x in normalize_predictors if x != drop_term
                ]

            # define filename and check existence
            # step_fname = lme_fname % (step)
            # if os.path.exists(step_fname + "_model.joblib"):
            #     print(f"loading lme: {new_formula}")
            #     rm = pymer4.io.load_model(step_fname + "_model.joblib")
            #     assert rm.formula == new_formula
            # else:
            # Re-fit the model
            rm = fit_lme(
                new_formula,
                df.copy(),
                transform_data=transform_data,
                normalize_predictors=normalize_predictors,
                kwargs_fit=kwargs_fit,
            )
            # # save outputs from this iteration
            # save_tables(rm, step_fname)
            # store the model object
            step_models.append(rm)

            # Stop if the number of predictors left is below the threshold
            variables = _get_variables(rm.formula, df)[1:]
            # remove subject from the list of variables
            variables.remove("subject")
            if len(variables) <= min_predictors:
                break
        else:
            break

    return step_models
