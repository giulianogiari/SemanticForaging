"""
Visualize the predictors of the LME model and perform some tests of collinearity

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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

from sf_plotting import define_plotting_style
from stats_timefrequency import compute_contrast

define_plotting_style("paper")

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

MODELS_LIST = [
    "zipf",
    "distance_fasttext_300",
    "distance_time",
    "switch_simdrop",
]
CONTINUOUS_PREDICTORS = [
    "zipf",
    "distance_fasttext_300",
    "distance_time",
]
CATEGORICAL_PREDICTORS = [
    "repetition",
    "switch_simdrop",
    "subject",
    "category",
    "run",
    "order",
    "channel",
    "hemisphere",
]

"""
Load data
"""
df_fname = os.path.join(
    PATH["tfr"],
    f"pow_theta_desc-{EVENT_ID}-{TIME_WIN}-{SPECTRAL_DATA}-{SPECTRAL_METHOD}-Hip-"
    f"{REMOVE_APERIODIC}-{CONTRAST_DATA}-{str(OVERLAP_THRESH).replace('.', '')}-{AVG_TIME}.csv",
)
if os.path.exists(df_fname):
    df = pd.read_csv(df_fname)
else:
    # read the data through parallization
    _, df, _, _ = compute_contrast(
        contrast=CONTRAST_DATA,
        event_id=EVENT_ID,
        time_win=TIME_WIN,
        category="all",
        PATH=PATH,
        spectral_data=SPECTRAL_DATA,
        output_format="contacts-3D",
        roi="Hip",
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


# Remove nans, ie. the first word of each foraging block
nan_ind = df[CONTINUOUS_PREDICTORS].isna().any(axis=1)
df = df[~nan_ind]

# define predictors in CATEGORICAL_PREDICTORS as categorical
for col in CATEGORICAL_PREDICTORS:
    df[col] = df[col].astype("category")

# Verify the conversion
assert all(
    [df[x].dtype == "category" for x in CATEGORICAL_PREDICTORS]
), "Columns are not categorical"

# normalize CONTINUOUS_PREDICTORS
# notes on this from chat-gpt:
# it is not needed to normalize the predictors if they have a meaningful interpretation
# e.g., semantic distance as cosine similarity.
# this is because the interpretation changes from being in the original scale to
# being in the scale of the standard deviation from the mean.
# If interpretability in real-world units is important → Keep original scales.
# If comparing the relative importance of predictors is the main goal → Normalize both predictors.
# If you need both interpretability and comparability, you can run two versions of the model:
#   Unnormalized model for interpretability.
#   Standardized model for effect size comparison.
# to note that standardization can help with issues of collinearity
#
# Given the interest in exploring the group-level effect of semantic distance,
# while also accounting for individual variability through random intercepts,
# the best approach would be to use global normalization. This approach allows you to:
# - Capture the group-level effect: By normalizing across the whole dataframe, you're
#   ensuring that the predictor is on the same scale for all participants, making the
#   group-level comparison meaningful.
# - Account for individual variability: By including random intercepts for participants,
#   you can model the individual differences in baseline behavior (e.g., reaction time
#   or recall time), without letting those differences obscure the effect of semantic distance.
for col in CONTINUOUS_PREDICTORS:
    df[col] = (df[col] - df[col].mean()) / df[col].std()


"""
Visualization and stats
"""

# visualize the continuous predictors as correlation matrix
sns.set(style="white")
corr = df[CONTINUOUS_PREDICTORS].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(11, 9))
cmap = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, center=0, annot=True, fmt=".2f")
plt.title("Correlation matrix of continuous predictors")
fig.tight_layout()
fig.savefig(
    os.path.join(config["PATH"]["fig"], "continuous_predictors_correlation_matrix.png"),
    dpi=300,
)

# visualize the continuous predictors as histograms with categorical hue
CATEGORICALS_TO_PLOT = [
    "repetition",
    "switch_simdrop",
    "category",
]
fig, ax = plt.subplots(
    len(CATEGORICALS_TO_PLOT),
    len(CONTINUOUS_PREDICTORS),
    figsize=(4 * len(CONTINUOUS_PREDICTORS), len(CATEGORICALS_TO_PLOT) * 5),
    sharey=True,
)
for i_cat, cat in enumerate(CATEGORICALS_TO_PLOT):

    ax[i_cat, 0].set_ylabel(cat)

    for i, c in enumerate(CONTINUOUS_PREDICTORS):
        sns.histplot(
            x=c,
            data=df[[c, cat]],
            kde=True,
            hue=cat,
            ax=ax[i_cat, i],
        )
fig.tight_layout()
fig.savefig(
    os.path.join(config["PATH"]["fig"], "continuous_predictors_histograms.png"), dpi=300
)

# variance inflation factor, to investigate collinearity between predictors
# A high VIF indicates that one or more predictors are highly correlated with each other.
# This is problematic because it can lead to issues with multicollinearity, which in
# turn inflates the standard errors of the regression coefficients.
# The parameter estimates themselves may still be relatively stable (meaning their
# values might not change drastically), but the confidence in those estimates will decrease
# because of the larger standard errors.
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

X = df[["distance_fasttext_300", "distance_time", "switch_simdrop", "zipf"]]

vif = pd.DataFrame()
vif["Variable"] = X.columns
vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print(vif)
