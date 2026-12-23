import argparse
import os
import sys
import random

import mne
import numpy as np
from sklearn.utils import shuffle

from module.util import dump_pretty

# Calculate loop range of subjects and sessions
def get_loop_range(_type, num, _id):
    if _id == 0:
        loop_range = range(1, num + 1)
    elif 0 < _id <= num:
        loop_range = range(_id, _id + 1)
    else:
        print(f"invalid {_type} id")
        sys.exit()
    return loop_range

def mvnn(epoched_train, epoched_test):
    import numpy as np
    from tqdm import tqdm
    from sklearn.discriminant_analysis import _cov
    import scipy
    session_data = [epoched_test, epoched_train]

    ### Compute the covariance matrices ###
    # Data partitions covariance matrix of shape:
    # Data partitions × EEG channels × EEG channels
    sigma_part = np.empty((len(session_data),session_data[0].shape[2],
        session_data[0].shape[2]))
    for p in range(sigma_part.shape[0]):
        # Image conditions covariance matrix of shape:
        # Image conditions × EEG channels × EEG channels
        sigma_cond = np.empty((session_data[p].shape[0],
            session_data[0].shape[2],session_data[0].shape[2]))
        for i in tqdm(range(session_data[p].shape[0])):
            cond_data = session_data[p][i]
            # Compute covariace matrices at each time point, and then
            # average across time points
            flag = "epochs"
            if flag == "time":
                sigma_cond[i] = np.mean([_cov(cond_data[:,:,t],
                    shrinkage='auto') for t in range(cond_data.shape[2])],
                    axis=0)
            # Compute covariace matrices at each epoch (EEG repetition),
            # and then average across epochs/repetitions
            elif flag == "epochs":
                sigma_cond[i] = np.mean([_cov(np.transpose(cond_data[e]),
                    shrinkage='auto') for e in range(cond_data.shape[0])],
                    axis=0)
        # Average the covariance matrices across image conditions
        sigma_part[p] = sigma_cond.mean(axis=0)
    # Average the covariance matrices across image partitions
    sigma_tot = sigma_part[1]
    # Compute the inverse of the covariance matrix
    sigma_inv = scipy.linalg.fractional_matrix_power(sigma_tot, -0.5)

    ### Whiten the data ###
    whitened_test = np.reshape((np.reshape(session_data[0], (-1,
        session_data[0].shape[2],session_data[0].shape[3])).swapaxes(1, 2)
        @ sigma_inv).swapaxes(1, 2), session_data[0].shape)
    whitened_train = np.reshape((np.reshape(session_data[1], (-1,
        session_data[1].shape[2],session_data[1].shape[3])).swapaxes(1, 2)
            @ sigma_inv).swapaxes(1, 2), session_data[1].shape)

    ## Output ##
    return whitened_train, whitened_test

# Preprocess EEG Data
def preprocess(data_path:str, data_part:str, channels_order, args, seed:int):
    eeg_data = np.load(data_path, allow_pickle=True).item()
    ch_names = eeg_data['ch_names']
    sfreq = eeg_data['sfreq']
    ch_types = eeg_data['ch_types']
    eeg_data = eeg_data['raw_eeg_data']
    
    # Convert to MNE raw format
    print("Convert to MNE raw format:")
    info = mne.create_info(ch_names, sfreq, ch_types)
    raw = mne.io.RawArray(eeg_data, info)
    del eeg_data
    
    # Get events and drop stimulation channel
    events = mne.find_events(raw, stim_channel='stim')
    channels = [ch for ch in raw.info['ch_names'] if ch != 'stim']
    print("\nAll channels:", channels)
    raw.pick(channels)
    raw.reorder_channels(channels_order)
    
    # Reject the target trials (event 99999)
    idx_target = np.where(events[:,2] == 99999)[0]
    events = np.delete(events, idx_target, 0)
    
    # Epoching and baseline correction
    print("\nEpoching and baseline correction:")
    epochs = mne.Epochs(raw, events, tmin=-args.baseline_duration, tmax=args.after_duration, baseline=(None,0), preload=True) # -.1 to 0 just for baseline correction
    del raw
    
    # Resampling
    if args.rfreq > sfreq or args.rfreq < 0:
        print("Invalid resampling frequence")
    elif args.rfreq == sfreq or args.rfreq == 0:
        print("No resampling")
    else:
        epochs.resample(args.rfreq)
            
    # Get channels and times relevant to sample points
    ch_names = epochs.info['ch_names'] # Same as channels
    times = epochs.times
    freq = epochs.info['sfreq']
    
    print("Ordered channels:", ch_names)

    # Get data, events and image condition
    data = epochs.get_data()
    events = epochs.events[:,2]
    # For training data, each 10 conditions represent an object
    img_conditions = np.unique(events) # Ordered from smallest to largest
    del epochs
    
    # Select only a maximum number of EEG repetitions
    if data_part == "test":
        max_rep = 20
    elif data_part == "train":
        max_rep = 2 # Each session only uses half of the training image

    # Sorted data matrix of shape:
    # Image conditions × EEG repetitions × EEG channels × EEG time points
    sorted_data = np.zeros((len(img_conditions), max_rep, data.shape[1], data.shape[2] - int(args.baseline_duration * freq)))
    for i in range(len(img_conditions)):
        idx = np.where(events == img_conditions[i])[0] # Find the indices of the selected image condition
        idx = shuffle(idx, random_state=seed, n_samples=max_rep) # Randomly select only the max number of EEG repetitions
        sorted_data[i] = data[idx][:, :, int(args.baseline_duration * freq):] # discard sample points before stimulus
    del data
    
    return sorted_data, img_conditions, ch_names, times, freq


# Save EEG data in npy file, all data for a subject were saved into one file.
def save_eeg_subject(epoched_data, precision, output_dir):
    # save_dir = os.path.join(output_dir, 'sub-'+format(sub,'02'))
    ### Merge and save the test data ###
    for s in range(len(epoched_data["test"])):
        if s == 0:
            merged_test = epoched_data["test"][0]["data"]
        else:
            merged_test = np.append(merged_test, epoched_data["test"][s]["data"], 1)
    if precision == "fp16":
        merged_test = merged_test.astype(np.float16)
    elif precision == "fp32":
        merged_test = merged_test.astype(np.float32)
    elif precision == "fp64":
        merged_test = merged_test.astype(np.float64)
    # 200 * 80 * 63 * 250
    # reshape
    merged_test = merged_test.reshape(200, 1, 80, 63, 250)
    print("test data shape:", merged_test.shape)

    np.save(os.path.join(output_dir, "test.npy"), merged_test)

    ### Merge and save the training data ###
    for s in range(len(epoched_data["train"])):
        if s == 0:
            white_data = epoched_data["train"][0]["data"]
            img_cond = epoched_data["train"][0]["img_conditions"]
        else:
            white_data = np.append(white_data, epoched_data["train"][s]["data"], 0)
            img_cond = np.append(img_cond, epoched_data["train"][s]["img_conditions"], 0)
    # Data matrix of shape:
    # Image conditions × EGG repetitions × EEG channels × EEG time points
    merged_train = np.zeros((len(np.unique(img_cond)), white_data.shape[1]*2,
        white_data.shape[2],white_data.shape[3]))
    for i in range(len(np.unique(img_cond))):
        # Find the indices of the selected category
        idx = np.where(img_cond == i+1)[0]
        for r in range(len(idx)):
            if r == 0:
                ordered_data = white_data[idx[r]]
            else:
                ordered_data = np.append(ordered_data, white_data[idx[r]], 0)
        merged_train[i] = ordered_data
    
    if precision == "fp16":
        merged_train = merged_train.astype(np.float16)
    elif precision == "fp32":
        merged_train = merged_train.astype(np.float32)
    elif precision == "fp64":
        merged_train = merged_train.astype(np.float64)
    # 16540 * 4 * 63 * 250
    # reshape
    merged_train = merged_train.reshape(1654, 10, 4, 63, 250)
    print("train data shape:", merged_train.shape)
    
    np.save(os.path.join(output_dir, "train.npy"), merged_train)
    return merged_train.shape, merged_test.shape

# Z-score normalization channel-wise
def zscore_channelwise(train_data, test_data):
    # train_data: [Cnd, Rep, Ch, T]
    axes = (0, 1, 3)  # over all trials & time, keep Ch
    train_mean = train_data.mean(axis=axes, keepdims=True)
    train_std  = train_data.std(axis=axes, keepdims=True)
    eps = 1e-8
    train_std = np.maximum(train_std, eps)
    return (train_data - train_mean)/train_std, (test_data - train_mean)/train_std

# masked normalization for channel-dropout augmentation.
# When channels are zeroed as augmentation, normalization must skip them:
# compute statistics only over kept channels (mask == 1), normalize those,
# then force the dropped channels back to exactly 0.
def masked_normalize(train_data, test_data, keep_mask, normalize_fn):
    # train_data / test_data: [Cnd, Rep, Ch, T]; keep_mask: [Ch] with 1 = kept, 0 = dropped
    keep_idx = np.where(keep_mask == 1)[0]

    # Masked MVNN / z-score: statistics are computed only on the kept channels.
    train_kept, test_kept = normalize_fn(train_data[:, :, keep_idx], test_data[:, :, keep_idx])

    # Scatter the normalized kept channels back; dropped channels stay at exactly 0.
    norm_train = np.zeros_like(train_data, dtype=train_kept.dtype)
    norm_test = np.zeros_like(test_data, dtype=test_kept.dtype)
    norm_train[:, :, keep_idx] = train_kept
    norm_test[:, :, keep_idx] = test_kept
    return norm_train, norm_test

# Ablation transforms
# -> channel dropout (make some channels noise)
# -> EEG channel (frequency) i.e. drip alpha and beta bands

class ABL_EEGChannelDropout:
    """
    Randomly drop some EEG channels
    - drop_prob: probability of dropping a channel
    - EEG_channels: list of EEG channel names (the channels __call__ will receive)
    - to_drop: list of channels to drop or
               a float indicating the proportion of channels to drop
    - drop_method: method to drop channels,
                   "zero" or "noise"
    """
    def __init__(self,
                 drop_prob: float,
                 EEG_channels: list,
                 to_drop: list | float,
                 drop_method: str = "zero"):
        
        # assign parameters
        self.drop_prob = drop_prob
        self.EEG_channels = EEG_channels
        self.to_drop = to_drop
        self.drop_method = drop_method
        assert drop_method in ["zero", "noise"],\
        f"[ABL_EEGChannelDropout] drop_method should be 'zero' or 'noise', got {drop_method}"

        # preprocess to get the indices of channels to drop
        if isinstance(to_drop, float):
            # The channels to drop should be selected and be set once
            # the dropout in a single trail should be based on the same channels
            num_channels = len(EEG_channels)
            num_to_drop = int(num_channels * to_drop)
            self.drop_indices = random.sample(range(num_channels), num_to_drop)
            # print the selected channels
            print(f"[ABL_EEGChannelDropout] Selected channels to drop: {[EEG_channels[i] for i in self.drop_indices]}")
        elif isinstance(to_drop, list):
            # we should strictly assume the channels in to_drop are
            # in EEG_channels, else, we expect an ValueERROR
            self.drop_indices = [EEG_channels.index(ch) for ch in to_drop]
        else:
            raise ValueError("to_drop should be a list of channel names or a float indicating the proportion of channels to drop.")

    def keep_mask(self) -> np.ndarray:
        # Binary channel mask: 1 = kept, 0 = dropped (Strategy B).
        # The dropped set is exactly self.drop_indices, so it is deterministic
        # across the whole dataset and coherent with a single global MVNN covariance.
        mask = np.ones(len(self.EEG_channels), dtype=np.int64)
        mask[self.drop_indices] = 0
        return mask

    def __call__(self, eeg_data: np.ndarray) -> np.ndarray:
        # Get channels count (first dimension of eeg_data)
        channels = eeg_data.shape[0]
        # assert
        assert channels == len(self.EEG_channels),\
        f"[ABL_EEGChannelDropout] EEG data channels ({channels}) do not match EEG_channels length ({len(self.EEG_channels)})"
        # Set the selected channels to zero or noise based on drop_method
        for i in self.drop_indices:

            # test drop prob
            if random.random() > self.drop_prob:
                continue

            if self.drop_method == "zero":
                eeg_data[i] = 0
            elif self.drop_method == "noise":
                # get original channel data's std and mean
                ch_mean = np.mean(eeg_data[i])
                ch_std = np.std(eeg_data[i])
                # generate noise with the same mean and std
                noise = np.random.normal(ch_mean, ch_std, size = eeg_data[i].shape)
                eeg_data[i] = noise
        # return
        return eeg_data

# alpha/beta band dropout ablation
class ABL_EEGBandDropout:
    """
    Remove or replace alpha and/or beta band components per channel using FFT.
    - freq: sampling frequency (Hz)
    - drop_alpha: bool -> drop 8-12 Hz
    - drop_beta: bool  -> drop 13-30 Hz
    - method: "zero" (remove) or "noise" (replace removed band with noise)
    - EEG_channels: list of channel names (for validation)
    - keep: bool -> if True, interpret drop_alpha/drop_beta as "keep" instead of "drop"
    """
    def __init__(self, freq: float, drop_alpha: bool, drop_beta: bool,
                 method: str, EEG_channels: list, keep: bool = False):
        assert method in ["zero", "noise"], "method must be 'zero' or 'noise'"
        assert drop_alpha or drop_beta, "must drop at least one band"
        self.freq = freq
        self.drop_alpha = drop_alpha
        self.drop_beta = drop_beta
        self.method = method
        self.EEG_channels = EEG_channels
        self.keep = keep

        self.bands = []
        if self.drop_alpha:
            self.bands.append((8.0, 12.0))
        if self.drop_beta:
            self.bands.append((13.0, 30.0))

    def __call__(self, eeg_data: np.ndarray) -> np.ndarray:
        # eeg_data: [Ch, T]
        channels, T = eeg_data.shape
        assert channels == len(self.EEG_channels), \
            f"[ABL_EEGBandDropout] channels ({channels}) != EEG_channels ({len(self.EEG_channels)})"
        # Create a clean output array to avoid mutating input in-place
        eeg_out = np.zeros_like(eeg_data, dtype = np.float32)
        # Precompute freqs for rfft
        freqs = np.fft.rfftfreq(T, d = 1.0 / self.freq)
        # Loop over channels and apply band dropout
        for ch in range(channels):
            sig = eeg_data[ch].astype(np.float32)
            fft_all = np.fft.rfft(sig)
            # Create a modified FFT array where we will zero out
            # or keep the specified bands
            if self.keep:
                band_fft = np.zeros_like(fft_all)
            else:
                band_fft = fft_all.copy()
            # Loop over the specified bands and modify the FFT
            # accordingly
            for low, high in self.bands:
                mask = (freqs >= low) & (freqs <= high)
                if self.keep:
                    band_fft[mask] = fft_all[mask]
                else:
                    band_fft[mask] = 0.0
            # band_component is now EXACTLY the frequency-modified
            # signal we want
            # now we transform back to time domain and either keep
            # it or add noise
            band_component = np.fft.irfft(band_fft, n = T)

            if self.method == "zero":
                sig_out = band_component
            else:  # noise replacement strategy
                # Find what we removed to calculate the noise profile
                # If keep=True, we removed (sig - band_component)
                # If keep=False, we removed (band_component - sig) in absolute terms
                removed_component = sig - band_component if self.keep else band_component - fft_all # wait, simpler:

                # Better: Calculate noise statistics from the original signal or the target band?
                # Usually, you match the noise to the component being replaced:
                if self.keep:
                    # We are keeping the band, replacing everything else with noise
                    noise_source = sig - band_component
                else:
                    # We are dropping the band, replacing just that band with noise
                    # Let's isolate the dropped band to get its mu/sigma
                    dropped_fft = np.zeros_like(fft_all)
                    for low, high in self.bands:
                        mask = (freqs >= low) & (freqs <= high)
                        dropped_fft[mask] = fft_all[mask]
                    noise_source = np.fft.irfft(dropped_fft, n=T)

                mu = noise_source.mean()
                sigma = noise_source.std()
                scale = sigma if sigma > 0 else 1e-6

                noise = np.random.normal(mu, scale, size=T)
                sig_out = band_component + noise

            eeg_out[ch] = sig_out

        # return the modified EEG data
        return eeg_out

if __name__ == "__main__":
    # Get input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--sub_num', default=10, type=int, help="number of subjects (only work when sub_id is 0)")
    parser.add_argument('--sub_id', default=0, type=int, help="subject_id for preprocess, 0 means all")
    parser.add_argument('--ses_num', default=4, type=int, help="number of sessions (only work when ses_id is 0)")
    parser.add_argument('--ses_id', default=0, type=int, help="ses_id for preprocess, 0 means all")
    parser.add_argument('--rfreq', default=250, type=int, help="resampling frequency, 0 means no resample")
    parser.add_argument('--baseline_duration', default=.2, type=float, help="duration for baseline correlation")
    parser.add_argument('--after_duration', default=1.0, type=float, help="duration after stimulus")
    parser.add_argument('--raw_data_dir', default='./data/things_eeg/raw_eeg', type=str, help="raw data directory")
    parser.add_argument('--output_dir', default='./data/things_eeg/preprocessed_eeg', type=str, help="output directory")
    parser.add_argument('--mvnn', action="store_true")
    parser.add_argument('--zscore', action="store_true")
    parser.add_argument("--precision", default="fp32", type=str, choices=["fp64", "fp32", "fp16"], help="precision: float32 or float16")
    parser.add_argument("--seed", type=int, default=20200220, help="random seed for reproducible results")

    # ablation arguments
    parser.add_argument("--abl_str", type = str, default = None,
                        help = "ablation type, None means no ablation\n" + 
                        "start your string with 'channeldropout' or 'banddropout'\n" +
                        "then use '_' to separate parameters (refer to ablation class to know their orderings)\n" +
                        "skip 'EEG_channels' as we can automatically set those\n" +
                        "for lists, use '-' to separate elements, e.g. 'Fp1-Fp2-F3'")

    args = parser.parse_args()

    # Print input arguments
    print('\nInput arguments:')
    for key, val in vars(args).items():
        print('{:20} {}'.format(key, val))

    # Set random seed for reproducible results
    seed = args.seed
    random.seed(seed)
    # set numpy random seed
    np.random.seed(seed)
    
    channels_order = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3',
                    'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 
                    'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1',
                    'Cz', 'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 
                    'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1',
                    'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
                    'O1', 'Oz', 'O2']
    
    sub_range = get_loop_range("subject", args.sub_num, args.sub_id)
    ses_range = get_loop_range("session", args.ses_num, args.ses_id)

    # parse and set-up ablation
    masked_dropout = False  # Channel-dropout (zero) -> masked normalization
    if args.abl_str is not None:
        abl_type, *abl_params = args.abl_str.split("_")
        if abl_type == "channeldropout":
            drop_prob = float(abl_params[0])
            to_drop = abl_params[1]
            if "-" in to_drop:
                to_drop = to_drop.split("-")
            else:
                to_drop = float(to_drop)
            drop_method = abl_params[2]
            ablation_module = ABL_EEGChannelDropout(drop_prob, channels_order, to_drop, drop_method)
            masked_dropout = drop_method == "zero"
        elif abl_type == "banddropout":
            drop_alpha = abl_params[0].lower() == "true"
            drop_beta = abl_params[1].lower() == "true"
            method = abl_params[2]
            # optional keep flag (if present and "true", interpret the alpha/beta booleans as "keep" instead of "drop")
            keep = abl_params[3].lower() == "true" if len(abl_params) > 3 else False
            ablation_module = ABL_EEGBandDropout(args.rfreq, drop_alpha, drop_beta, method, channels_order, keep = keep)
        else:
            raise ValueError(f"Unknown ablation type: {abl_type}")
    # if ablation, we extend args.output_dir
    if args.abl_str is not None:
        args.output_dir = os.path.join(args.output_dir, args.abl_str)

    # Preprocess data of each subjects seperately
    for sub_id in sub_range:
        # Check if the subject has been processed
        print(f"\nProcessing Subject {sub_id}...")
        if os.path.isdir(os.path.join(args.output_dir, 'sub-'+format(sub_id,'02'))):
            if sub_id != 10:
                print(f"Subject {sub_id} already processed, skipping...")
                continue
            else:
                print(f"Subject {sub_id} already processed, but re-processing for meta information...")

        epoched_data = {"train": [], "test": []}
        for ses in ses_range:
            # Load EEG data from file
            print(f"\nSubject {sub_id}, Session {ses}\n")
            
            eeg_dir = os.path.join(args.raw_data_dir, 'sub-' + format(sub_id,'02'), 'ses-' + format(ses,'02'))
            print("---Processing Data---")
            train_eeg_path = os.path.join(eeg_dir, 'raw_eeg_training.npy')
            train_data, train_img_conditions, train_ch_names, train_times, train_freq = preprocess(train_eeg_path, "train", channels_order, args, seed)
            
            test_eeg_path = os.path.join(eeg_dir, 'raw_eeg_test.npy')
            test_data, test_img_conditions, test_ch_names, test_times, test_freq = preprocess(test_eeg_path, "test", channels_order, args, seed)
            
            ch_names = train_ch_names
            times = train_times

            # before normalization, apply ablation if specified.
            # (channel-dropout, zero method) is handled at the
            # normalization step below, so the per-trial zeroing is skipped here.
            if args.abl_str is not None and not masked_dropout:
                print(f"---Applying Ablation: {args.abl_str}---")
                for i in range(train_data.shape[0]):
                    for j in range(train_data.shape[1]):
                        train_data[i, j] = ablation_module(train_data[i, j])
                for i in range(test_data.shape[0]):
                    for j in range(test_data.shape[1]):
                        test_data[i, j] = ablation_module(test_data[i, j])

            assert args.mvnn != args.zscore
            print("---Normalizing---")
            normalize_fn = mvnn if args.mvnn else zscore_channelwise
            if masked_dropout:
                # compute statistics only over kept channels (mask == 1),
                # then force the dropped channels back to exactly 0.
                print(f"---Masked Normalization (Strategy B): {args.abl_str}---")
                keep_mask = ablation_module.keep_mask()
                train_data, test_data = masked_normalize(train_data, test_data, keep_mask, normalize_fn)
            else:
                train_data, test_data = normalize_fn(train_data, test_data)
            epoched_data['train'].append({"data": train_data, "img_conditions": train_img_conditions, "sub_id": sub_id})
            epoched_data['test'].append({"data": test_data, "img_conditions": test_img_conditions, "sub_id": sub_id})
        print("Saving...")
        save_dir = os.path.join(args.output_dir, 'sub-'+format(sub_id,'02'))
        # Create the directory if not existing and save the data
        if os.path.isdir(save_dir) == False:
            os.makedirs(save_dir)
        merged_train_shape, merged_test_shape = save_eeg_subject(epoched_data, args.precision, save_dir)

    times = np.round(times, 3)
    # save ch_names and times as json
    info_dict = {
        "ch_names": ch_names,
        "times": times.tolist(),
        "baseline_duration": args.baseline_duration,
        "after_duration": args.after_duration,
        "normalization": "mvnn" if args.mvnn else "zscore",
        "sfreq": train_freq,
        "precision": args.precision,
        "seed": args.seed,
        "train_data_shape": merged_train_shape,
        "test_data_shape": merged_test_shape
    }
    with open(os.path.join(args.output_dir, "info.json"), "w", encoding="utf-8") as f:
        dump_pretty(info_dict, f, indent=4, ensure_ascii=False)
        