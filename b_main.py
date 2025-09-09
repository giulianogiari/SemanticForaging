"""
Main script to call all the functions for the preprocessing and analysis of the data.

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

"""
Import packages
"""
import json
import sys
from sf_audio_processing import process_audio
from sf_beh import load_vectors
from sf_preprocessing import preprocessing, create_epochs
from sf_timefrequency import timefrequency
from sf_aperiodic import aperiodic_fit
from sf_pac import compute_pac
from sf_connectivity import compute_connectivity
from joblib import Parallel, delayed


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

"""
Process audio recordings
"""
for sub_id in config["EXP_INFO"]["sub_list"]:
    process_audio(sub_id, do_transcription=False, config=config)
    load_vectors(sub_id, 300, PATH)

"""
Preprocess, create epochs and compute time-frequency for all subjects
"""
TFR_METHOD = "morlet"
ROI_LIST = ["Hip", "LTL", "precentral"]
edge_time = 0.5  # seconds
overlap_thresh = 1.5

Parallel(n_jobs=10)(
    delayed(preprocessing)(sub_id, PATH=config["PATH"])
    for sub_id in config["EXP_INFO"]["sub_list"]
)
for event_id in ["words", "resting", "silence"]:

    if event_id == "words":
        time_win_list = ["preonset", "postonset", "postoffset"]
    else:
        time_win_list = ["onset"]

    for time_win in time_win_list:

        print(f"\n\nCreating epochs for {event_id} {time_win}...")
        Parallel(n_jobs=-1)(
            delayed(create_epochs)(
                sub_id,
                event_id,
                time_win,
                PATH=config["PATH"],
            )
            for sub_id in config["EXP_INFO"]["sub_list"]
        )

        print(f"\n\nComputing time-frequency for {event_id} {time_win}...")
        for spectral_data in ["power"]:
            Parallel(n_jobs=-1)(
                delayed(timefrequency)(
                    sub_id,
                    event_id,
                    time_win,
                    spectral_data=spectral_data,
                    spectral_method=TFR_METHOD,
                    overlap_thresh=overlap_thresh,
                    edge_time=edge_time,
                    keeptrials="yes",
                    PATH=config["PATH"],
                    roi_list=ROI_LIST,
                )
                for sub_id in config["EXP_INFO"]["sub_list"]
            )

        print(f"\n\nComputing aperiodic fit for {event_id} {time_win}...")
        Parallel(n_jobs=-1)(
            delayed(aperiodic_fit)(
                sub_id,
                event_id,
                time_win,
                PATH,
                overlap_thresh=overlap_thresh,
                edge_time=edge_time,
                ap_method="specparam" if TFR_METHOD == "multitaper" else "irasa",
                spectral_method=TFR_METHOD,
                roi_list=ROI_LIST,
            )
            for sub_id in config["EXP_INFO"]["sub_list"]
        )

        print(f"\n\nComputing pac for {event_id} {time_win}...")
        Parallel(n_jobs=-1)(
            delayed(compute_pac)(
                sub_id,
                event_id,
                time_win,
                PATH,
                pac_method="pac",
                idpac=2,
            )
            for sub_id in config["EXP_INFO"]["sub_list"]
        )
