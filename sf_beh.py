"""
Analsyis of behavioral data in the verbal fluency task

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import glob
import json
import os

import Levenshtein
import nltk
import numpy as np
import pandas as pd
from forager.switch import switch_simdrop, switch_delta
from joblib import Parallel, delayed
from nltk.corpus import wordnet as wn
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from wordfreq import zipf_frequency


def match_trials_metadata(beh_metadata, ieeg_metadata):
    """
    Match trials between the behavioral and ieeg dataframes.
    this computes the intersection between the two dataframes accounting for trials
    that have been removed due to ieeg preprocessing.
    it is useful to first compute metrics that depend on the sequence (e.g., semantic distance)
    on the whole dataset and then remove the trials that are not present in the ieeg data.
    """
    # make sure that no trial is missing from the metadata
    assert len(np.setdiff1d(ieeg_metadata.i_trl.values, beh_metadata.i_trl.values)) == 0
    # remove trials that are not present in metadata, but are present in events
    # these are trials that were removed in the ieeg preprocessing
    to_remove = np.setdiff1d(beh_metadata.i_trl.values, ieeg_metadata.i_trl.values)
    if to_remove.size > 0:
        print(to_remove)
    return beh_metadata[~beh_metadata.i_trl.isin(to_remove)].reset_index(drop=True)


def _exclude_overlap(metadata, overlap_thresh):
    """define as bad trials with temporal overlap"""
    for foraging_period in metadata.foraging_period.unique():
        # get the trials in this foraging block
        tmp = metadata.loc[metadata.foraging_period == foraging_period].copy()
        # define word onset and offset
        word_offset = tmp["onset"].values + tmp["duration"].values
        # add starting and ending times to these vectors
        next_word_onset = np.r_[tmp["onset"].values[1:], 120]
        # compute the silence duration between words
        silence_duration = next_word_onset - word_offset
        # remove the nan
        silence_duration = silence_duration[:-1]
        # check if the silence duration is less than the threshold
        is_overlapping = silence_duration < overlap_thresh
        # add a nan at the end to make the length compatible with the original dataframe
        is_overlapping = np.r_[False, is_overlapping]
        assert len(is_overlapping) == len(tmp)
        # set as bad the trials that are overlapping
        metadata.loc[tmp.index, "isgood"] = np.int64(~is_overlapping)
    print(
        f"\n{np.sum(metadata.isgood==0)} events set as bad due to {overlap_thresh} s overlap."
    )
    return metadata


def load_beh_data(
    sub_id,
    PATH,
    overlap_thresh=1.5,
    models_list=["distance_fasttext_300", "distance_time"],
    exclude_trials=True,
):
    """
    Load behavioral data.

    Parameters
    ----------
    sub_id : str
        Subject ID.
    PATH : dict
        Dictionary with the paths to the data.
    models_list : list
        List of models to be used as predictors.

    Returns
    -------
    events : pd.DataFrame
        Dataframe with the behavioral data.

    """

    beh_fname = os.path.join(PATH["beh"], f"{sub_id}_task-foraging_desc-words_beh.csv")

    if os.path.exists(beh_fname):
        events_tbl = pd.read_csv(beh_fname)
    else:
        events_tbl = pd.concat(
            [
                pd.read_csv(
                    os.path.join(
                        PATH["beh"],
                        f"{sub_id}_task-foraging_run-0{run}_desc-words_events.csv",
                    )
                )
                for run in range(1, 2 + 1)
            ]
        ).reset_index(drop=True)

        # add a unique trial identifier
        events_tbl["i_trl"] = np.arange(1, len(events_tbl) + 1)
        # add a forage period identifier
        events_tbl["foraging_period"] = (events_tbl["trl_id"] == 1).cumsum()
        # add a column to define if the trial is good
        events_tbl["isgood"] = 1
        # add the subject id
        events_tbl["sub_id"] = sub_id

        events_tbl.to_csv(beh_fname, index=False)

    # define predictors
    if any([model not in events_tbl.columns for model in models_list]):
        # check which predictors are missing
        missing_models = [
            model for model in models_list if model not in events_tbl.columns
        ]
        events_tbl = define_predictor(sub_id, events_tbl, missing_models, PATH)
        events_tbl.to_csv(beh_fname, index=False)

    if sub_id == "sub-05" and exclude_trials:
        events_tbl.drop(
            index=np.nonzero(events_tbl.i_trl.values == 92)[0], inplace=True, axis=0
        )

    if sub_id == "sub-01":
        # remove nazioni
        events_tbl = events_tbl[events_tbl["category"] != "nazioni"].reset_index(
            drop=True
        )

    # set trials with overlap as bad
    events_tbl = _exclude_overlap(events_tbl, overlap_thresh)

    if exclude_trials:
        print("removing ", sum(events_tbl.isgood == 0), "trials")
        # remove overlapping trials
        events_tbl = events_tbl.loc[events_tbl.isgood == 1].reset_index(drop=True)

    return events_tbl


def permute_words_order(
    sub_id: str,
    n_perm: int = 1000,
    PATH: dict = {},
    switch_method: str = "simdrop",
    models_list: list = [],
    exclude_trials=True,
) -> pd.DataFrame:
    """
    Permute order of the words within each block.

    Parameters
    ----------
    sub_id : str
        Subject ID.
    events_tbl : pd.DataFrame
        Dataframe with the behavioral data.
    n_perm : int
        Number of permutations.
    PATH : dict
        Dictionary with the paths to the data.

    Returns
    -------
    perm : pd.DataFrame
        Dataframe with the permuted data.
    """

    perm_fname = os.path.join(
        PATH["beh"],
        f"{sub_id}_task-foraging_desc-words-{n_perm}-{switch_method}_perm.csv",
    )
    if os.path.exists(perm_fname):
        perm = pd.read_csv(perm_fname)
    else:

        def _permute(df_tmp, i_perm):
            """permute word order within foraging period"""
            tmp = pd.DataFrame()
            for foraging_period, these_events in df_tmp.groupby(["foraging_period"]):
                # shuffle rows
                events_shuffle = these_events.sample(frac=1).reset_index(drop=True)
                events_shuffle = define_predictor(
                    df_tmp.sub_id.values[0],
                    events_shuffle,
                    models_list,
                    PATH,
                )
                tmp = pd.concat([tmp, events_shuffle])
            tmp["i_perm"] = i_perm
            return tmp

        # load data
        events_tbl = load_beh_data(sub_id, PATH, exclude_trials=False)
        # remove columns that are not needed for the permutation
        events_tbl.drop(
            [
                c
                for c in events_tbl.columns
                if "distance" in c or "relative" in c or "repetition" in c
            ],
            inplace=True,
            axis=1,
        )
        for k in [f"switch_{switch_method}", "cluster"]:
            if k in events_tbl.columns:
                events_tbl.drop(k, inplace=True, axis=1)
        # compute permutations
        perm = pd.concat(
            Parallel(n_jobs=-1)(
                delayed(_permute)(events_tbl, i_perm) for i_perm in tqdm(range(n_perm))
            )
        ).reset_index(drop=True)

        perm.to_csv(perm_fname, index=False)

    # add missing models
    if len([m for m in models_list if m not in perm.columns]) > 0:

        perm = pd.concat(
            Parallel(n_jobs=-1)(
                delayed(define_predictor)(
                    sub_id, these_events.reset_index(drop=True), models_list, PATH
                )
                for (foraging_period, i_perm), these_events in perm.groupby(
                    ["foraging_period", "i_perm"]
                )
            )
        )
        perm.reset_index(drop=True, inplace=True)
        perm.to_csv(perm_fname)

    if exclude_trials:
        print("does it really make sense to exclude trials in permutations?")
        perm = perm.loc[perm["isgood"] == 1]

    return perm


def compute_switches(df, PATH={}, switch_method="simdrop"):
    """
    Compute switches in the verbal fluency data.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with the behavioral data.
    switch_method : str
        Method to compute switches.

    Returns
    -------
    df : pd.DataFrame
        Dataframe updated with the switches.

    """
    print(f"Computing switches using {switch_method} method.")

    if "distance_fasttext_300" not in df.columns:
        df = define_predictor(df.sub_id.values[0], df, ["distance_fasttext_300"], PATH)
        remove_fasttext = True
    else:
        remove_fasttext = False

    # initialize switch column
    df[f"switch_{switch_method}"] = 0

    # compute the number of switches, separately for each run and order
    for category in df.category.unique():

        df_category = df[df.category == category]

        for run in df.run.unique():
            df_run = df_category[df_category.run == run]
            for order in df_run.order.unique():
                df_order = df_run[df_run.order == order]

                # get the fluency list and similarity values
                fluency_list = df_order["word"].values
                similarity = 1 - df_order["distance_fasttext_300"].values.copy()

                # define clusters
                switch = np.array(switch_simdrop(fluency_list, similarity))

                # define order relative to patch switch
                # i.e., the word right before the switch is -1 and the word right after the switch is 1
                # and so on, based on switch defined in the switch variables
                jump_ind = np.nonzero(switch == 1)[0]
                relative_order = np.empty((len(switch), 2))
                relative_order[:] = np.nan
                # here we use this explicit order to make sure that the values closest to
                # 0 stay in the matrix, otherwise they are overwritten by larger values
                for i in [-4, -3, -2, -1, 4, 3, 2, 1]:
                    forward_backward = 0 if i < 0 else 1
                    # define the index of this trial relative to the jump trials
                    jump_offset = jump_ind + i
                    # remove negative and out of range values
                    jump_offset = jump_offset[
                        (jump_offset >= 0) & (jump_offset < len(switch))
                    ]
                    relative_order[jump_offset, forward_backward] = i
                relative_order[jump_ind, :] = 0

                # update the switch column
                df.loc[df_order.index, f"switch_{switch_method}"] = switch
                # add order relative to patch switch
                df.loc[df_order.index, f"relative_order_backward_{switch_method}"] = (
                    relative_order[:, 0]
                )
                df.loc[df_order.index, f"relative_order_forward_{switch_method}"] = (
                    relative_order[:, 1]
                )

                # split the dataframe based on switch
                switch_ind = np.split(
                    np.arange(len(switch)), np.nonzero(switch == 1)[0]
                )
                # assign a cluster number to each word
                df_clust = pd.DataFrame(
                    {f"cluster_{switch_method}": np.zeros(len(switch))}
                )
                for i, ind in enumerate(switch_ind):
                    df_clust.loc[ind, f"cluster_{switch_method}"] = i
                # add cluster number to the dataframe
                df.loc[df_order.index, f"cluster_{switch_method}"] = df_clust[
                    f"cluster_{switch_method}"
                ].values

    if remove_fasttext:
        df.drop(columns=["distance_fasttext_300"], inplace=True)

    # recode switches substituting 2 with 0
    df[f"switch_{switch_method}"] = df[f"switch_{switch_method}"].replace(2, 0)

    return df


def compute_within_across_similarity(
    sub_id, is_perm, switch_method, exclude_trials, PATH
):
    """
    Compute within and between cluster similarity.

    Parameters
    ----------
    sub_id : str
        Subject ID.
    df : pd.DataFrame
        Dataframe with the behavioral data.

    Returns
    -------
    similarity_ : pd.DataFrame
        Dataframe with the similarity values.

    """

    sim_fname = os.path.join(
        PATH["beh"],
        f"{sub_id}_task-foraging_desc-words-{switch_method}-{is_perm}-{exclude_trials}_similarity.csv",
    )

    if os.path.exists(sim_fname):
        similarity_ = pd.read_csv(sim_fname)
    else:
        if is_perm:
            events = permute_words_order(
                sub_id,
                PATH=PATH,
                n_perm=1000,
                switch_method=switch_method,
                exclude_trials=exclude_trials,
                models_list=["distance_fasttext_300", f"switch_{switch_method}"],
            )
            grouping = ["category", "run", "order", "i_perm"]
        else:
            events = load_beh_data(sub_id, PATH, exclude_trials=exclude_trials)
            events = compute_switches(events, PATH, switch_method=switch_method)
            grouping = ["category", "run", "order"]

        word_vectors = load_vectors(sub_id, 300, PATH)
        similarity_ = pd.DataFrame()
        for (g), these_events in tqdm(events.groupby(grouping)):

            if np.all(these_events[f"switch_{switch_method}"] == 0):
                continue

            category_vectors = word_vectors[g[0]]
            # get the vectors in the order of the words
            vectors_sequence = np.array(
                [
                    category_vectors[
                        row.word.title() if row.category == "citta" else row.word
                    ]
                    for i, row in these_events.iterrows()
                ]
            )

            d = pdist(vectors_sequence, "cosine")
            # Compute all the possible pairwise differences between the cluster numbers in df_clust['cluster']
            clust_diff = pdist(
                these_events[f"cluster_{switch_method}"].values.reshape(-1, 1),
                metric="euclidean",
            )

            # compute the mean similarity within and between clusters
            tmp = pd.DataFrame()
            for i in range(2):
                if i == 0:
                    s = d[np.where(clust_diff == 0)].mean()
                    label = "Within-cluster"
                else:
                    s = d[np.where(clust_diff != 0)].mean()
                    label = "Between-cluster"
                tmp = pd.concat(
                    [
                        tmp,
                        pd.DataFrame(
                            {
                                "sub_id": sub_id,
                                "run": g[1],
                                "category": g[0],
                                "order": g[2],
                                "distance": s,
                                "is_within": label,
                            },
                            index=[0],
                        ),
                    ]
                )
            # add info about permutation
            if is_perm:
                tmp["i_perm"] = g[3]

            similarity_ = pd.concat([similarity_, tmp])

        similarity_.reset_index(drop=True, inplace=True)

        # check the nans in the dataframe
        if not similarity_["distance"].isna().sum() == 0:
            # get the index of the nan values
            nan_ind = np.nonzero(similarity_["distance"].isna())[0]
            if is_perm:
                # remove all nans both for the within and between cluster
                # this can occurr if no clusters are found
                to_remove = similarity_.loc[nan_ind, ["i_perm"]]
                merged_df = pd.merge(
                    to_remove,
                    similarity_.reset_index(),
                    on=["i_perm"],
                    how="inner",
                )
                to_keep = np.setdiff1d(
                    list(similarity_.index), merged_df["index"].tolist()
                )

                similarity_ = similarity_.loc[to_keep]
            else:
                # check that the nan values are consistent with the switch variable
                # i.e., if there is a nan value in the distance column, the switch should be 0
                for i in range(len(nan_ind)):
                    assert all(
                        events[
                            (
                                events["category"]
                                == similarity_.loc[nan_ind[i], "category"]
                            )
                            & (events["run"] == similarity_.loc[nan_ind[i], "run"])
                            & (events["order"] == similarity_.loc[nan_ind[i], "order"])
                        ][f"switch_{switch_method}"].values
                        == 0
                    )

        assert similarity_["distance"].isna().sum() == 0
        # save the similarity data
        similarity_.to_csv(sim_fname, index=False)

    return similarity_


def read_similarity_data(category, PATH, oov_policy="unk"):
    """
    read similarity and frequency data of all the participants.
    this is used for model fitting

    Parameters
    ----------
    category : str
        Category of the words.
    config : dict
        Dictionary with the configuration parameters.
    oov_policy : str
        Policy for out-of-vocabulary words.

    Returns
    -------
    labels : list
        List of words.
    sim_matrix : np.array
        Similarity matrix.
    freq_list : np.array
        Frequency of the words.

    """

    """ define similarity matrix based on semantic distance """
    similarity_fname = os.path.join(PATH["vec"], f"{category}_similarity_matrix.csv")
    if os.path.exists(similarity_fname):
        sim_df = pd.read_csv(similarity_fname, header=0, index_col=0)
        sim_matrix = sim_df.values
        labels = list(sim_df.columns.values)
    else:
        subj_list = sorted(
            [
                os.path.basename(x).split("_")[0]
                for x in glob.glob(os.path.join(PATH["bids"], "sub-*"))
            ]
        )

        word_vectors = {j: [] for j in ["word", "vector"]}
        for sub_id in subj_list:
            # load the word vectors
            tmp = load_vectors(sub_id, 300, PATH)
            if sub_id == "sub-01" and category == "citta":
                continue
            for w in tmp[category].keys():
                if w in word_vectors["word"]:
                    continue
                word_vectors["word"].append(w)
                word_vectors["vector"].append(tmp[category][w])

        vectors = np.array(word_vectors["vector"])
        sim_matrix = 1 - squareform(
            pdist(vectors, "cosine")
        )  # transform to cosine similarity
        labels = word_vectors["word"]
        # save similarity matrix
        pd.DataFrame(sim_matrix, columns=labels, index=labels).to_csv(similarity_fname)

    """ define frequency data
    https://github.com/thelexiconlab/forager/blob/master/forager/cues.py#L55
    """
    freq_fname = os.path.join(PATH["vec"], f"{category}_frequency.csv")
    if os.path.exists(freq_fname):
        freq_df = pd.read_csv(freq_fname, header=0, index_col=0)
        freq_list = freq_df.values
    else:
        # extract the frequency of each word
        freq_list = np.array(
            [zipf_frequency(l, "it", wordlist="large") for l in labels]
        )
        assert all(~np.isnan(freq_list))
        # save frequency data
        pd.DataFrame(freq_list, columns=[category], index=labels).to_csv(freq_fname)

    return labels, sim_matrix, freq_list


def load_vectors(sub_id, n_dims, PATH={}, n_runs=2, seed=427391028):
    """
    Load word vectors of this participant

    Parameters
    ----------
    sub_id : str
        Subject id
    n_dims : int
        Number of dimensions of the word vectors
    PATH : dict
        Dictionary of paths
    n_runs : int
        Number of runs
    seed : int
        Random seed. The default is 427391028.

    Returns
    -------
    word_vectors : dict
        Dictionary of word vectors

    """

    if not os.path.exists(PATH["vec"]):
        os.makedirs(PATH["vec"])

    print("\nretrieving word vectors from fasttext.")
    out_fname = os.path.join(PATH["vec"], f"{sub_id}_desc-fasttext_vectors.json")

    if os.path.exists(out_fname):
        print(f"Loading {out_fname}.")
        with open(out_fname, "r") as f:
            word_vectors = json.load(f)
    else:
        print("Creating word vectors.")
        # read fast text word vectors
        # emb = KeyedVectors.load_word2vec_format(os.path.join(PATH['ext'], 'cc.it.300.vec'))
        with open(os.path.join(PATH["code"], "utils", "word_vectors.json"), "r") as f:
            all_word_vectors = json.load(f)

        # read events
        events_tbl = pd.concat(
            [
                pd.read_csv(
                    os.path.join(
                        PATH["beh"],
                        f"{sub_id}_task-foraging_run-0{run}_desc-words_events.csv",
                    )
                )
                for run in range(1, n_runs + 1)
            ]
        )
        # initialize output
        word_vectors = {k: {} for k in events_tbl["category"].unique()}

        for category in events_tbl["category"].unique():
            # get the words of this category only
            categ_tbl = events_tbl.loc[events_tbl["category"] == category]

            for word in categ_tbl["word"].unique():
                # take the word vector (split the word based on white space)
                # tmp = np.mean([emb[word] for word in word.split(' ') if word in emb], axis=0)
                # check that the words were retrieved
                # assert not np.isnan(tmp).all()
                # convert numpy array to list for json serialization
                # tmp.tolist()
                word_vectors[category][word] = all_word_vectors[word]

        # save as a hierarchical json file
        with open(out_fname, "w") as f:
            json.dump(word_vectors, f, indent=4)

    # reduce the dimensionality of the word vectors
    if n_dims < 300:
        print(f"Reducing the dimensionality of the word vectors to {n_dims}.")
        # compute pca separately for each category
        for category in word_vectors.keys():
            # define the pipeline to scale and reduce the dimensionality
            # https://stats.stackexchange.com/questions/385775/normalizing-vs-scaling-before-pca
            pipeline = Pipeline(
                [
                    ("scaling", StandardScaler()),
                    (
                        "pca",
                        PCA(n_components=n_dims, random_state=seed, svd_solver="full"),
                    ),
                ]
            )
            X = np.array(list(word_vectors[category].values()))
            # fit and transform the data
            X_trans = pipeline.fit_transform(X)
            # update the word vectors
            word_vectors[category] = {
                k: X_trans[i].tolist()
                for i, k in enumerate(word_vectors[category].keys())
            }

    return word_vectors


def define_predictor(sub_id, metadata, models_list, PATH={}):
    """
    Define predictors for the linear mixed models

    Parameters
    ----------
    sub_id : str
        Subject id
    metadata : pandas.DataFrame
        Metadata table
    models_list : str
        Model(s) name. can be either 'fasttext' or 'subtlex'
    PATH : dict
        Dictionary of paths

    Returns
    -------
    metadata : pandas.DataFrame
        Metadata table with the predictors added

    """

    # if any(np.diff(metadata.index) > 1):
    #    raise ValueError("The metadata index is not continuous.")

    for model in models_list:
        print(f"Defining {model} predictor.")
        if "fasttext" in model:
            """word vectors (distance) according to fasttext"""
            # get the number of dimensions
            n_dims = int(model.split("_")[-1])

            # load the word vectors
            word_vectors = load_vectors(sub_id, n_dims, PATH)

            # define the list of words as occurring in the experiment
            vectors_sequence = np.array(
                [
                    word_vectors[row.category][
                        row.word.title() if row.category == "citta" else row.word
                    ]
                    for i, row in metadata.iterrows()
                ]
            )

            if "distance" in model:
                # define the distance metric based on number of dimensions
                metric = "cosine" if n_dims == 300 else "euclidean"
                predictor = np.diag(squareform(pdist(vectors_sequence, metric)), k=1)
            else:
                predictor = vectors_sequence
        elif "length" in model:
            """word length"""
            # compute the length of each word
            predictor = [len(row.word) for i, row in metadata.iterrows()]
            if "distance" in model:
                # compute the distance between consecutive words
                predictor = np.diff(predictor)
            else:
                predictor = np.array(predictor)
        elif model == "distance_time":
            # compute the temporal difference between consecutive words
            predictor = metadata.onset.diff().values
            # remove the first nan to make it compatible with the rest of the code
            predictor = predictor[1:]

        elif model == "distance_wnpath":
            """distance according to wordnet"""
            # Ensure the WordNet corpus is downloaded
            nltk.download("wordnet")
            nltk.download("omw-1.4")
            # compute the distance between subsequent words
            predictor = np.empty(len(metadata)) * np.nan
            for i, row in metadata.iterrows():
                if i == 0:
                    continue
                w1 = row.word
                row2 = metadata.loc[i - 1, :]
                # check same category/run/order
                if (
                    (row.category == row2.category)
                    and (row.run == row2.run)
                    and (row.order == row2.order)
                ):
                    w2 = row2.word
                    syn1 = wn.synsets(w1, lang="ita")
                    syn2 = wn.synsets(w2, lang="ita")
                    if len(syn1) > 0 and len(syn2) > 0:
                        predictor[i] = syn1[0].shortest_path_distance(syn2[0])
                    else:
                        print(f"Word {w1} or {w2} not found in WordNet.")
            predictor = predictor[1:]
        elif "switch" in model:
            """cluster switching"""
            if sub_id not in metadata.columns:
                metadata["sub_id"] = sub_id
            predictor = compute_switches(
                metadata, PATH, switch_method=model.split("_")[1]
            )[f"switch_{model.split('_')[1]}"].values
            # replace 2s with 0s
            predictor[predictor == 2] = 0

        elif "zipf" in model:
            # extract the frequency of each word using wordfreq
            # https://github.com/rspeer/wordfreq/tree/master?tab=readme-ov-file
            predictor = np.array(
                [
                    zipf_frequency(row.word, "it", wordlist="large")
                    for i, row in metadata.iterrows()
                ]
            )
            if "distance" in model:
                predictor = np.diff(predictor)
        else:
            raise ValueError(f"Model {model} not recognized.")

        if "absolute" in model:
            predictor = np.abs(predictor)

        if "distance" in model:
            # add nan to the first element of the distance vector
            predictor = np.concatenate([[np.nan], predictor])
            # find the indices of block changes
            block_change = np.concatenate(
                [
                    [True],
                    np.any(
                        [
                            (np.diff(metadata.run) != 0),
                            (np.diff(metadata.order) != 0),
                            (np.diff(pd.Categorical(metadata.category).codes) != 0),
                        ],
                        0,
                    ),
                ]
            )
            # assert all(metadata.loc[block_change, 'word_n'].values == 1)
            # set the distance of block changes to nan
            predictor[block_change] = np.nan
        # add the predictor to the metadata table
        metadata[model] = predictor

    return metadata
