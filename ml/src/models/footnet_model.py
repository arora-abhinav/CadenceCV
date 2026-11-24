import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
WEIGHTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../weights"))
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
import json
import pandas as pd
import torch
import pickle


def configure_data_sliding_window(strike_df, frame_by_frame_path, fit_scaler=True, scaler_means=None, scaler_stds=None):
    #Replaced the old per gait cycle configure_data. Instead of building one padded window per labelled
    #gait cycle, it slides a fixed 40-frame contiguous window (stride 2) over each video/side
    #sequence — exactly the windowing obtain_metrics.configure_data uses at inference time — so the
    #LSTM trains on the same kind of input it sees at inference. Frames that fall outside a labelled
    #gait cycle are masked out of the loss, but their (real) features are still fed to the LSTM as
    #context, just as they are at inference.
    lstm_metrics = ["ankle_x_vel", "tibial_angle", "shin_velocity", "ankle_y_vel", "ankle_x_dist"]
    footnet_metrics = lstm_metrics + ["u_frame", "video", "frame", "side"]
    resampling_num = 40
    stride = 2

    #Gait-cycle boundaries (u_frame / d_frame) come from the labelled strikes, same as configure_data
    strike_df = strike_df[footnet_metrics].dropna(axis=0, how='any').copy()
    dfs_to_merge = []
    for v in strike_df["video"].unique():
        df = strike_df[strike_df["video"] == v][footnet_metrics].copy()
        df.sort_values(by=["side", "frame"], ascending=True, inplace=True)
        dfs_to_merge.append(df)
    footnet_training_df = pd.concat(dfs_to_merge, axis=0).reset_index(drop=True)

    #Per-frame metrics for every video
    with open(frame_by_frame_path, "r") as file:
        data = json.load(file)
    video_metric_df = pd.DataFrame(data).dropna(axis=0, how="any")
    video_metric_df.loc[video_metric_df["side"] == "left", "side"] = "L"
    video_metric_df.loc[video_metric_df["side"] == "right", "side"] = "R"

    #z-score normalisation — fit on training data, reuse those stats for the test set
    #video_metric_df holds EVERY video (test ones included), so the stats are fit only on the videos that are
    #actually in strike_df. Otherwise the held out videos leak into the mean/std
    if fit_scaler:
        train_rows = video_metric_df[video_metric_df["video"].isin(strike_df["video"].unique())]
        scaler_means = train_rows[lstm_metrics].mean()
        scaler_stds = train_rows[lstm_metrics].std()
    video_metric_df[lstm_metrics] = (
        video_metric_df[lstm_metrics] - scaler_means
    ) / scaler_stds

    #Label each frame: contact (1) from a strike's previous same-side d up to its u_frame, non-contact
    #(0) from u_frame up to the strike's own d. Frames outside any labelled cycle stay None.
    video_metric_df["label"] = None
    for i, (index, row) in enumerate(footnet_training_df.iterrows()):
        video_metric_df.loc[
            (video_metric_df["video"] == row["video"]) &
            (video_metric_df["frame"] >= row["u_frame"]) &
            (video_metric_df["frame"] < row["frame"]) &
            (video_metric_df["side"] == row["side"]),
            "label"
        ] = 0

        same_side_prev = footnet_training_df[
            (footnet_training_df["video"] == row["video"]) &
            (footnet_training_df["side"] == row["side"]) &
            (footnet_training_df["frame"] < row["frame"])
        ]
        if not same_side_prev.empty:
            prev_row = same_side_prev.iloc[-1]
            video_metric_df.loc[
                (video_metric_df["video"] == row["video"]) &
                (video_metric_df["frame"] >= prev_row["frame"]) &
                (video_metric_df["frame"] < row["u_frame"]) &
                (video_metric_df["side"] == row["side"]),
                "label"
            ] = 1

    video_metric_df = video_metric_df.reset_index(drop=True)

    all_features = []
    all_labels = []
    all_masks = []

    #Slide a fixed 40-frame window (stride 2) over each video/side sequence in chronological order.
    #A short final window is front-padded with zeros, matching obtain_metrics.configure_data.
    for (video, side), group in video_metric_df.groupby(["video", "side"]):
        group = group.sort_values("frame").reset_index(drop=True)
        feats = group[lstm_metrics]
        labels_col = group["label"].tolist()
        n_frames = len(group)
        if n_frames < 1:
            continue

        start = 0
        while start < n_frames:
            end = start + resampling_num
            chunk = feats.iloc[start:end].to_numpy().astype(float)
            chunk_labels = labels_col[start:start + len(chunk)]
            chunk_len = len(chunk)

            mask_array = [True] * resampling_num
            pad_amount = resampling_num - chunk_len
            if pad_amount > 0:
                #Front-pad with zero feature rows (the first pad_amount slots are padding)
                padding = np.zeros((pad_amount, len(lstm_metrics)))
                window_feats = np.concatenate([padding, chunk], axis=0)
                for i in range(pad_amount):
                    mask_array[i] = False
                labels_full = [None] * pad_amount + list(chunk_labels)
            else:
                window_feats = chunk
                labels_full = list(chunk_labels)

            #A frame contributes to the loss only if it is real (not padding) AND labelled.
            #Unlabelled/padding frames are masked out and given a -1 sentinel label.
            numeric_labels = []
            for j in range(resampling_num):
                lab = labels_full[j]
                if lab is None:
                    mask_array[j] = False
                    numeric_labels.append(-1)
                else:
                    numeric_labels.append(int(lab))

            #Skip windows with nothing to learn from (all padding / all unlabelled)
            if not any(mask_array):
                start += stride
                continue

            all_features.append(window_feats)
            all_labels.append(numeric_labels)
            all_masks.append(mask_array)
            start += stride

    all_features = torch.from_numpy(np.array(all_features)).float()
    all_labels = torch.from_numpy(np.array(all_labels))
    all_masks = torch.from_numpy(np.array(all_masks))

    return all_features, all_labels, all_masks, scaler_means, scaler_stds


#labels are required to be None since at time of inference, we have no labels obviously. But labels are still
#required for training the model and for testing it as below to check for accuracy
class CustomDataLoader(Dataset):
    def __init__(self, features, masks, labels = None):
        super(CustomDataLoader, self).__init__()
        #Loading the data from the tensor
        self.features:torch.Tensor = features
        self.labels:torch.Tensor = labels
        self.masks:torch.Tensor = masks
    def __getitem__(self, index):
        if self.labels != None:
            return self.features[index].float(), self.labels[index].float(), self.masks[index].bool()
        else:
            return self.features[index].float(), self.masks[index].bool()

    def __len__(self):
        return self.features.shape[0]


#Finally constructing the LSTM to detect strikefoot
#Input would be a tensor with shape:
#(batch size (an X number of gait cycles will be fed at a time), A sequence length (the no. of hidden states), Input size = number of features there exist)
#Hidden size is the length of each hidden state vector

#Deprecated comments: There are right now 5 features
class LSTM_custom(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.2):
        super(LSTM_custom, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.lstm = nn.LSTM(input_size=self.input_size, hidden_size=self.hidden_size, num_layers=self.num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        #Input will have the following shape (32, 40, 4) for 32 gait cycles, 40 timesteps, 4 input features
        #nn.Linear outputs a linear transformation with the inpout tensor as (..., hidden_size) and output tensor of (..., num_classes)
        #self.fc will be applied at the time of prediction since the output should have the final dimension as the number of classes
        #Hidden_size * 2 is required since bidrectional=True doubles the input_size
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        #Hidden state and cell state (initial values are managed by default)
        out, _ = self.lstm(x)
        #Applying a linear transformation
        #Out shape: (batch_size, sequence_length, hidden_size)
        output = self.fc(out)
        #output shape: (batch_size, 40, num_classes)
        return output.squeeze(-1)


#Training only runs when this file is executed directly (python footnet_model.py).
#Importing it (e.g. from footnet_inference) pulls in the classes/configure_data above WITHOUT
#retraining or overwriting the saved weights.
if __name__ == "__main__":
    #Everything below this (features, windows, seed, epochs, lr, threshold) is the same as it was for YOLO - only the
    #data going in + the file names coming out changed.
    #python footnet_model.py [--side-corrected]
    import argparse
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from utils.pose_backend import POSE_BACKEND
    ap = argparse.ArgumentParser()
    ap.add_argument("--side-corrected", action="store_true")
    args = ap.parse_args()
    from training.data_loader import load_split, data_paths
    training_df, testing_df = load_split(args.side_corrected)
    #Uncorrected per-frame features by default, same reason as in training/data_loader.py
    _, frame_by_frame_path = data_paths(args.side_corrected)
    #weights tag = what footnet_inference.run_inference(weights_backend=...) loads, e.g. footnet_lstm_best_rtmpose.pth
    weights_tag = POSE_BACKEND + ("_sidecorrected" if args.side_corrected else "")
    from sklearn.metrics import classification_report

    #This is for adding a 5th feature: ankle dist. The ankle dist feature is essentially testing to
    with open(frame_by_frame_path) as file:
        data = json.load(file)

    #Fixing the seed so a retrain gives back the same weights
    torch.manual_seed(0)
    np.random.seed(0)

    #Will combine the ankle dist_df with the strikefoot data since it is a new feature
    ankle_dist_df = pd.DataFrame(data)[["ankle_x_dist", "frame", "side", "video"]]
    #The frame by frame json uses left/right, the strikefoot data uses L/R
    ankle_dist_df.loc[ankle_dist_df["side"] == "left", "side"] = "L"
    ankle_dist_df.loc[ankle_dist_df["side"] == "right", "side"] = "R"

    #Merging on (video, frame, side) instead of sorting + concatenating. The old way matched on frame number
    #ALONE, so frame 35 of every video got pulled in and the concat lined the rows up by position, not by strike.
    #drop the old ankle_x_dist column first so the merge doesnt make an _x and _y copy of it
    training_df = training_df.drop(columns=["ankle_x_dist"], errors="ignore").merge(ankle_dist_df, on=["video", "frame", "side"], how="left")
    testing_df = testing_df.drop(columns=["ankle_x_dist"], errors="ignore").merge(ankle_dist_df, on=["video", "frame", "side"], how="left")

    print(testing_df.head(40))
    print(training_df.head())

    # Training
    train_features, train_labels, train_masks, means, stds = configure_data_sliding_window(
        training_df, frame_by_frame_path, fit_scaler=True
    )

    # Test — pass back the training stats
    test_features, test_labels, test_masks, _, _ = configure_data_sliding_window(
        testing_df, frame_by_frame_path, fit_scaler=False,
        scaler_means=means, scaler_stds=stds
    )

    print(test_features)
    with open(os.path.join(WEIGHTS_DIR, f"scaler_means_and_dev_{weights_tag}.pkl"), "wb") as file:
        pickle.dump({"Means": means, "Stds": stds}, file)

    #CustomDataLoader takes (features, masks, labels). These used to be passed as (features, labels, masks), which
    #swapped them: the LSTM was learning the PADDING MASK as its target and the labels were being used as the mask.
    #That was why it scored below the majority baseline before (the eval had the same swap so it never showed up)
    dataset = CustomDataLoader(train_features, train_masks, train_labels)
    test_dataset = CustomDataLoader(test_features, test_masks, test_labels)

    print(len(test_dataset))

    #batch_side loads in 4 batches at a time, shuffle allows to randomly shuffle the batches
    train_data_loader = DataLoader(dataset=dataset, batch_size=32, shuffle=True)
    test_data_loader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=False)

    model = LSTM_custom(input_size=5, hidden_size=32, num_layers=1, num_classes=1)

    # Hyperparameters
    num_epochs = 100
    learning_rate = 1e-3

    # Class imbalance: compute pos_weight from training data
    num_negative = (train_labels[train_masks] == 0).sum().float()
    num_positive = (train_labels[train_masks] == 1).sum().float()
    #For balancing out classes
    pos_weight = torch.tensor([num_negative / num_positive])

    #Binary cross entropy loss. For softmax regression.
    criterion = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)
    #Adam_optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    print(f"Num negative: {num_negative}")
    print(f"Num positive: {num_positive}")
    print(f"pos_weight: {pos_weight}")

    for epoch in range(num_epochs):
        #Puts the model in training mode. Essential for applying dropout or batch normalisation. They are different during training and testing
        model.train()
        #Resetting loss after each epoch to see if it decreases
        total_loss = 0

        for features, labels, masks in train_data_loader:
            #Clears gradients from the previous input batch
            optimizer.zero_grad()

            #Cloning the labels so the -1s can be zeroed out
            safe_labels = labels.clone()
            safe_labels[~masks] = 0

            #Inputting the features into the LSTM model -> this is the forward pass
            logits = model(features)
            #Calculating the loss
            loss = criterion(logits, safe_labels.float())
            #Calculating loss only over the mas
            loss = (loss * masks.float()).sum() / masks.sum()

            #Backprop function
            loss.backward()
            #Updateing the weihts
            optimizer.step()
            #Summing up the loss over the batches
            total_loss += loss.item()

    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for features, labels, masks in test_data_loader:
            #Computing the foward pass
            logits = model(features)
            preds = (torch.sigmoid(logits) > 0.35).long()

            # Only evaluate on real frames, not padding
            all_preds.append(preds[masks])
            all_true.append(labels[masks])

    all_preds = torch.cat(all_preds).numpy()
    all_true = torch.cat(all_true).numpy()

    torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, f"footnet_lstm_best_{weights_tag}.pth"))

    print(classification_report(all_true, all_preds, target_names=["non-contact", "contact"]))

    print(all_preds)
    print(all_true)
