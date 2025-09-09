"""
Load all the words vectors from the fasttext model and save them in a json file.
This is done to speed up computations later on.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import json
import os
import sys
from gensim.models import KeyedVectors
import pandas as pd
import glob
import numpy as np

with open("sf_config.json", "r") as f:
    config = json.load(f)
if sys.platform == "linux":
    config["PATH"] = config["PATH"]["SERVER"]
elif sys.platform == "darwin":
    config["PATH"] = config["PATH"]["MAC"]

PATH = config["PATH"]

# load w2v model
emb = KeyedVectors.load_word2vec_format(os.path.join(PATH["ext"], "cc.it.300.vec"))

words_list = []
for sub_id in config["EXP_INFO"]["sub_list"]:
    # read events
    txt_list = glob.glob(
        f"/mnt/storage/tier2/ROBBOT/ProjectData/SemanticForaging/raw/{sub_id}/transcription/subject*.txt"
    )
    for txt in txt_list:
        csv = pd.read_csv(txt, sep="\t", header=None, names=["start", "end", "word"])
        words_list.extend(csv.word.unique())
words_list = np.unique(words_list)
word_vectors = dict()
for word in words_list:
    tmp = np.mean([emb[word] for word in word.split(" ") if word in emb], axis=0)
    # check that the words were retrieved
    assert not np.isnan(tmp).all()
    # convert numpy array to list for json serialization
    tmp = tmp.tolist()
    # save the word vector
    word_vectors[word] = tmp

# save as a hierarchical json file
with open(
    "/mnt/storage/tier2/ROBBOT-extra/Projects/SemanticForaging/code/analysis/utils/word_vectors.json",
    "w",
) as f:
    json.dump(word_vectors, f, indent=4)
