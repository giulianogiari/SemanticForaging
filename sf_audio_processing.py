"""
Process audio recordings

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

import glob
import json
import numpy as np
import os
import pandas as pd
import sys
import subprocess
import shutil


def process_audio(sub_id, do_transcription, config):
    """
    Process audio files
    """
    print(f"Processing audio files of {sub_id}...")
    audio_list = glob.glob(
        os.path.join(config["PATH"]["bids"], sub_id, "audio", "*.wav")
    )

    # Assuming audio_list is a list of objects with 'folder' and 'name' attributes
    for audio_fname in audio_list:

        label_fname = audio_fname.replace("_audio.wav", "_transcription.txt")

        if os.path.exists(label_fname):
            continue

        if "oggetti" in audio_fname:
            continue

        if do_transcription and not os.path.exists(label_fname):
            print(f"processing {audio_fname}...")
            # open the file in audacity
            subprocess.run(
                ["/Applications/Audacity.app/Contents/MacOS/Audacity", audio_fname]
            )

            # rename the labels to the audio filename
            os.rename(
                os.path.join(config["PATH"]["bids"], sub_id, "audio", "Labels 1.txt"),
                label_fname,
            )
        elif not do_transcription and not os.path.exists(label_fname):
            cat_id = audio_fname.split("desc-")[1].split("-")[0]
            if cat_id == "citta":
                cat_id = "citta_famose"
            run_id = audio_fname.split("run-0")[1].split("_")[0]
            order_id = audio_fname.split("desc-")[1].split("-")[1].split("_")[0]
            # get foraging block id
            if run_id == "1":
                orig_fname = os.path.join(
                    config["PATH"]["bids"],
                    sub_id,
                    "audio",
                    f"subject_{int(sub_id.split('-')[1])}_{cat_id.upper()}_run{run_id}.txt",
                )
            elif run_id == "2":
                order_name = "first" if order_id == "01" else "second"
                # create bids fname
                orig_fname = os.path.join(
                    config["PATH"]["bids"],
                    sub_id,
                    "audio",
                    f"subject_{int(sub_id.split('-')[1])}_{cat_id.upper()}"
                    f"_run{run_id}_{order_name}_foraging.txt",
                )
            if not os.path.exists(orig_fname):
                orig_fname = os.path.join(
                    config["PATH"]["raw"],
                    sub_id,
                    "transcription",
                    orig_fname.split("/")[-1],
                )
            # rename audio_fname into bids_fname
            shutil.copy(orig_fname, label_fname)
            # os.rename(orig_fname, label_fname)

    assert (
        len(
            glob.glob(
                os.path.join(config["PATH"]["bids"], sub_id, "audio", f"{sub_id}*.txt")
            )
        )
        == 11
    ), f"Not all transcriptions were renamed for {sub_id}"

    if not os.path.exists(config["PATH"]["beh"]):
        os.makedirs(config["PATH"]["beh"])

    for i_run in range(1, config["EXP_INFO"]["n_runs"] + 1):

        # create events csv files for each run
        words = {
            k: [] for k in ["run", "order", "category", "word", "onset", "duration"]
        }
        silence = {
            k: [] for k in ["run", "order", "category", "word", "onset", "duration"]
        }

        words_fname = os.path.join(
            config["PATH"]["beh"],
            f"{sub_id}_task-foraging_run-0{i_run}_desc-words_events.csv",
        )
        silence_fname = os.path.join(
            config["PATH"]["beh"],
            f"{sub_id}_task-foraging_run-0{i_run}_desc-silence_events.csv",
        )

        if not os.path.exists(words_fname) or not os.path.exists(silence_fname):
            # Load the events table
            event_fname = os.path.join(
                config["PATH"]["bids"],
                sub_id,
                "ieeg",
                f"{sub_id}_task-foraging_run-0{i_run}_events.tsv",
            )
            events_tbl = pd.read_table(event_fname, delimiter="\t")
            events_tbl = events_tbl[events_tbl["trial_type"] == "foraging"]

            for i, row in events_tbl.iterrows():
                # check whether this is the first or second foraging block
                if i_run == 1:
                    block_order = "01"
                else:
                    ind = np.nonzero(events_tbl.category.values == row.category)[0]
                    block_order = str(int(np.where(i == ind)[0] + 1)).zfill(2)
                # read the transcription file
                transcription_fname = os.path.join(
                    config["PATH"]["bids"],
                    sub_id,
                    "audio",
                    f"{sub_id}_task-foraging_run-0{i_run}_desc-{row.category}-{block_order}_transcription.txt",
                )
                transcription = pd.read_csv(
                    transcription_fname,
                    delimiter="\t",
                    header=None,
                    names=["onset", "offset", "word"],
                )

                # WORDS
                for i, word in transcription.iterrows():
                    words["run"].append(i_run)
                    words["order"].append(block_order)
                    words["category"].append(row.category)
                    words["word"].append(word.word)
                    words["onset"].append(row.onset + word.onset)
                    words["duration"].append(word.offset - word.onset)

                # SILENCE
                # check whether there are silence periods longer than 5 seconds
                offsets = np.r_[
                    row.onset + transcription.offset[1:].values, row.onset + 120
                ]
                onsets = row.onset + transcription.onset.values
                silence_duration = offsets - onsets
                if any(silence_duration > config["TRLS"]["silence_threshold"]):
                    silence_ind = np.nonzero(
                        silence_duration > config["TRLS"]["silence_threshold"]
                    )[0]
                    for i in silence_ind:
                        silence["run"].append(i_run)
                        silence["order"].append(block_order)
                        silence["category"].append(row.category)
                        silence["word"].append("silence")
                        silence["onset"].append(onsets[i])
                        silence["duration"].append(silence_duration[i])
                else:
                    print("no silence periods longer than 5 seconds")

            # add repetition to the events
            words["repetition"] = np.array(words['run']) + (np.array(words['order']).astype(int) - 1)
            silence["repetition"] = np.array(silence['run']) + (np.array(silence['order']).astype(int) - 1)
            # convert to pandas dataframe
            words = pd.DataFrame(words)
            silence = pd.DataFrame(silence)
            # add trl id per repetition per category
            for g, these_events in words.groupby(["repetition", "category"]):
                these_events["trl_id"] = np.arange(len(these_events))+1
                words.loc[these_events.index, "trl_id"] = these_events["trl_id"]
            for g, these_events in silence.groupby(["repetition", "category"]):
                these_events["trl_id"] = np.arange(len(these_events))+1
                silence.loc[these_events.index, "trl_id"] = these_events["trl_id"]
            # define data type of each column
            for df in [words, silence]:
                df["run"] = df["run"].astype("category")
                df["order"] = df["order"].astype("category")
                df["repetition"] = df["repetition"].astype("category")
                df["onset"] = df["onset"].astype(float)
                df["duration"] = df["duration"].astype(float)
                df["category"] = df["category"].astype("category")
                df["word"] = df["word"].astype("category")
                df["trl_id"] = df["trl_id"].astype("category")

            print(f"{len(words)} events found in run {i_run}")
            # save the events
            words.to_csv(words_fname, index=False)
            silence.to_csv(silence_fname, index=False)


if __name__ == "__main__":

    import argparse

    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("sub_id", help="The subject id to process.")
    parser.add_argument(
        "--transcription",
        action="store_true",
        help="Whether to transcribe the audio files.",
    )
    args = parser.parse_args()

    # load config dictionary
    with open("sf_config.json") as f:
        config = json.load(f)

    if sys.platform == "linux":
        config["PATH"] = config["PATH"]["SERVER"]
    elif sys.platform == "darwin":
        config["PATH"] = config["PATH"]["MAC"]

    process_audio(args.sub_id, do_transcription=args.transcription, config=config)
