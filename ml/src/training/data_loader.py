#A Script dedicated to loading the testing and training data
import os
import json
import pandas as pd

#The features in here are built from RTMPose keypoints (ml/build_lstm_features.py). The old YOLO ones are in archive/yolo/data/
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))

#These specific videos comprise 20% of the strikes
testing_video_strings = set(["Video9", "instavid_13", "instavid_15", "Video3"])


#The LSTM is trained on the UNCORRECTED data on purpose. A model retrained on the side corrected version
#(normalised_strikefoot_data_side_corrected.json) scored better frame by frame but its toe offs got worse on unseen
#videos (held out 0.85 -> 0.76, Video18 0.93 -> 0.78 F1), even after tuning the threshold. The side correction is
#still used at INFERENCE, the uncorrected trained model did best with it. side_corrected=True reruns that experiment.
#Same story again with RTMPose: held out strike/toe off F1 0.952/0.892 uncorrected vs 0.935/0.872 side corrected
def data_paths(side_corrected=False):
    suffix = "_side_corrected" if side_corrected else ""
    return f"{DATA_DIR}/normalised_strikefoot_data{suffix}.json", f"{DATA_DIR}/normalised_frame_by_frame_data{suffix}.json"


def load_split(side_corrected=False):
    json_path, _ = data_paths(side_corrected)
    with open(json_path, "r") as file:
        data = json.load(file)

    df = pd.DataFrame(data)
    #Split into training and testing
    training_video_strings = [frame["video"] for frame in data if frame["video"] not in testing_video_strings]

    testing_df = df.loc[df["video"].isin(testing_video_strings)].reset_index()
    training_df = df.loc[df["video"].isin(training_video_strings)].reset_index()
    return training_df, testing_df
