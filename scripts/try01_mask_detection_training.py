# try 1: a residual CNN on 64-band log-mel spectrograms. 5-fold cross-validation on train.txt picks
# the number of epochs; then 5 models are retrained on all 9000 labelled clips and averaged
# run: python scripts/try01_mask_detection_training.py

import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

import csv
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset



# ------------------------------------------------------------
# paths and training settings
# ------------------------------------------------------------
# the repository root is the first folder (here or above) that holds train.txt
ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
TRAIN_LABELS = ROOT_DIR / "train.txt"
VALIDATION_LABELS = ROOT_DIR / "validation.txt"
TEST_NAMES = ROOT_DIR / "test.txt"
TRAIN_DIR = ROOT_DIR / "train" / "train"
VALIDATION_DIR = ROOT_DIR / "validation" / "validation"
TEST_DIR = ROOT_DIR / "test" / "test"
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission.csv"
AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_example.png"
LOSS_PLOT = OUTPUT_DIR / "loss.png"
ACCURACY_PLOT = OUTPUT_DIR / "accuracy.png"

SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
FFT_SIZE = 512  # 32 ms analysis window
HOP_SIZE = 160  # 10 ms between frames, so 101 frames per clip
MEL_BINS = 64  # frequency bands of the mel spectrogram
FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 50
EARLY_STOPPING = 10  # stop a fold after this many epochs without a better validation loss
LEARNING_RATE = 1e-3
SEED = 42                    # fixes the split into folds; nothing else is seeded

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)



# ------------------------------------------------------------
# read manifests and convert audio into mel-spectrograms
# ------------------------------------------------------------
def read_manifest(path, has_labels):
    # file names (and their 0/1 labels) from a manifest: train.txt lines are "name.wav,label",
    # test.txt lines are just "name.wav"
    names, labels = [], []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.reader(file):
            if not row:
                continue                      # blank line at the end of the file
            names.append(row[0].strip())
            if has_labels:
                labels.append(int(row[1]))
    return names, np.asarray(labels, dtype=np.int64) if has_labels else None


def load_audio(path):
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        # 16-bit PCM samples, scaled to [-1, 1)
        audio = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()), dtype="<i2"
        ).astype(np.float32) / 32768.0

    # stereo is averaged to mono
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    # other sample rates are resampled by linear interpolation
    if sample_rate != SAMPLE_RATE:
        old_times = np.arange(audio.size) / sample_rate
        new_size = round(audio.size * SAMPLE_RATE / sample_rate)
        new_times = np.arange(new_size) / SAMPLE_RATE
        audio = np.interp(new_times, old_times, audio).astype(np.float32)

    # cut or zero-pad to exactly one second, so every clip has the same size
    if audio.size > SAMPLE_RATE:
        audio = audio[:SAMPLE_RATE]
    elif audio.size < SAMPLE_RATE:
        audio = np.pad(audio, (0, SAMPLE_RATE - audio.size))
    return audio.astype(np.float32)


def make_mel_filterbank():
    # mel scale: m = 2595 log10(1 + f / 700). The bands are equally spaced in mel, so they are
    # narrow at low frequencies and wide at high ones, roughly like human hearing
    mel_max = 2595.0 * np.log10(1.0 + (SAMPLE_RATE / 2) / 700.0)
    mel_points = np.linspace(0.0, mel_max, MEL_BINS + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    frequencies = np.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    filters = np.zeros((MEL_BINS, len(frequencies)), dtype=np.float32)

    # each filter is a triangle that rises from one band edge to the centre and falls to the next
    for index in range(MEL_BINS):
        low, center, high = hz_points[index : index + 3]
        rising = (frequencies - low) / max(center - low, 1e-12)
        falling = (high - frequencies) / max(high - center, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))

    return filters


def make_spectrogram(audio, filters):
    # pad by half a window so the first and last frames are centred on the clip's ends
    padding = FFT_SIZE // 2
    audio = np.pad(audio, (padding, padding), mode="reflect")
    # overlapping windows of FFT_SIZE samples, one every HOP_SIZE samples
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT_SIZE)[::HOP_SIZE]
    # Hann window against spectral leakage, then the FFT
    spectrum = np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    mel_power = power @ filters.T  # power summed inside each mel band
    # log compresses the huge range of power values; the floor avoids log(0).
    # Shape (1, mel bins, frames): one input channel for the CNN
    return np.log(np.maximum(mel_power, 1e-10)).T[np.newaxis].astype(np.float32)


def load_spectrograms(directory, names, filters):
    spectrograms = []
    for number, name in enumerate(names, start=1):
        audio = load_audio(directory / name)
        spectrograms.append(make_spectrogram(audio, filters))
        if number % 1000 == 0:
            print(f"processed {number}/{len(names)} files in {directory.name}")
    return np.stack(spectrograms)




# ------------------------------------------------------------
# split the labelled data into balanced folds
# ------------------------------------------------------------
# Stratified folds: masked and unmasked clips are dealt out separately, so every fold
# has the same class balance. The seed fixes the split, so every run uses the same folds.
def make_folds(labels):
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(FOLDS)]

    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % FOLDS].append(index)

    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]




# ------------------------------------------------------------
# residual CNN for classifying a spectrogram
# ------------------------------------------------------------
# Two 3x3 convolutions plus a shortcut (y = F(x) + x), then 2x2 max pooling that halves
# both the frequency and the time axis. The shortcut makes deeper networks easier to train.
class ResidualBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
        )

        if input_channels == output_channels:
            self.skip = nn.Identity()
        else:
            # a 1x1 convolution matches the channel count when it changes
            self.skip = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 1, bias=False),
                nn.BatchNorm2d(output_channels),
            )

        self.activation = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, inputs):
        features = self.convolutions(inputs) + self.skip(inputs)
        return self.pool(self.activation(features))


# Three residual blocks (32, 64, 128 channels), average pooling to a fixed 4x6 grid,
# then a small classifier that outputs one logit: > 0 means mask.
class MaskCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ResidualBlock(1, 32),
            ResidualBlock(32, 64),
            ResidualBlock(64, 128),
            nn.AdaptiveAvgPool2d((4, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),  # randomly zeroes features during training against overfitting
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs)).squeeze(1)



# ------------------------------------------------------------
# training and evaluation for one epoch
# ------------------------------------------------------------
# random augmentation on the GPU, on a whole batch at once: each spectrogram is resampled along the
# time axis (grid_sample)
def augment_spectrograms(spectrograms):
    batch_size, _, mel_bins, frames = spectrograms.shape

    # stretch/squeeze time slightly and shift the utterance along the time axis.
    speed = torch.empty(batch_size, device=spectrograms.device).uniform_(0.85, 1.15)
    shift = torch.randint(-8, 9, (batch_size, 1), device=spectrograms.device)
    time = torch.arange(frames, device=spectrograms.device).float().view(1, -1)
    source_time = (time - shift) * speed.view(-1, 1)
    # grid_sample wants coordinates in [-1, 1]
    x_grid = 2.0 * source_time / max(frames - 1, 1) - 1.0

    mel_axis = torch.linspace(-1.0, 1.0, mel_bins, device=spectrograms.device)
    y_grid = mel_axis.view(1, -1, 1).expand(batch_size, -1, frames)
    grid = torch.stack(
        (x_grid.unsqueeze(1).expand(-1, mel_bins, -1), y_grid), dim=-1
    )
    return F.grid_sample(
        spectrograms, grid, padding_mode="zeros", align_corners=True
    )


def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = (spectrograms.to(DEVICE) - mean) / std
        spectrograms = augment_spectrograms(spectrograms)
        labels = labels.to(DEVICE)

        # one gradient step on the batch
        optimizer.zero_grad(set_to_none=True)
        logits = model(spectrograms)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += ((logits >= 0) == labels.bool()).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, loss_function, mean, std):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    probabilities = []

    with torch.no_grad():
        for spectrograms, labels in loader:
            spectrograms = (spectrograms.to(DEVICE) - mean) / std
            labels = labels.to(DEVICE)
            logits = model(spectrograms)

            total_loss += loss_function(logits, labels).item() * labels.size(0)
            correct += ((logits >= 0) == labels.bool()).sum().item()
            total += labels.size(0)
            # sigmoid turns the logit into the probability of a mask
            probabilities.extend(torch.sigmoid(logits).cpu().numpy())

    return total_loss / total, correct / total, np.asarray(probabilities)


def predict(model, spectrograms, mean, std):
    model.eval()
    loader = DataLoader(
        TensorDataset(spectrograms),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    predictions = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = (batch.to(DEVICE) - mean) / std
            predictions.extend(torch.sigmoid(model(batch)).cpu().numpy())

    return np.asarray(predictions)


def plot_augmentation_example(spectrogram):
    original = spectrogram[0].numpy()
    augmented = augment_spectrograms(spectrogram.unsqueeze(0))[0, 0].numpy()
    lower, upper = np.percentile(original, (1, 99))

    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, constrained_layout=True
    )
    for axis, image, title in zip(
        axes, (original, augmented), ("Original", "Speed/shift augmented")
    ):
        plot = axis.imshow(
            image,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            vmin=lower,
            vmax=upper,
        )
        axis.set_title(title)
        axis.set_xlabel("Time frame")
    axes[0].set_ylabel("Mel bin")
    figure.colorbar(plot, ax=axes, label="Log mel power")
    figure.savefig(AUGMENTATION_PLOT, dpi=150)
    plt.close(figure)


def plot_training_curves(histories, metric, file_path, title, y_label):
    max_epochs = max(len(history[f"train_{metric}"]) for history in histories)
    epoch_numbers = np.arange(1, max_epochs + 1)
    figure, axis = plt.subplots(figsize=(8, 5))

    for split, label, color in (
        ("train", "Training", "tab:blue"),
        ("validation", "Validation", "tab:orange"),
    ):
        values = np.full((len(histories), max_epochs), np.nan)
        for fold, history in enumerate(histories):
            curve = history[f"{split}_{metric}"]
            values[fold, : len(curve)] = curve

        axis.plot(epoch_numbers, np.nanmean(values, axis=0), label=label, color=color)

    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(file_path, dpi=150)
    plt.close(figure)


# ------------------------------------------------------------
# cross-validate, refit on all labels, and save local outputs
# ------------------------------------------------------------
def main():
    print(f"using device: {DEVICE}")

    train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
    validation_names, validation_labels = read_manifest(
        VALIDATION_LABELS, has_labels=True
    )
    test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

    filters = make_mel_filterbank()
    train_features = torch.from_numpy(
        load_spectrograms(TRAIN_DIR, train_names, filters)
    )
    validation_features = torch.from_numpy(
        load_spectrograms(VALIDATION_DIR, validation_names, filters)
    )
    test_features = load_spectrograms(TEST_DIR, test_names, filters)
    train_labels = torch.tensor(train_labels, dtype=torch.float32)
    validation_labels = torch.tensor(validation_labels, dtype=torch.float32)
    test_features = torch.from_numpy(test_features)

    folds = make_folds(train_labels.numpy())
    all_indices = np.arange(len(train_labels))
    out_of_fold = np.zeros(len(train_labels), dtype=np.float32)
    fold_histories = []
    best_epochs = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_augmentation_example(train_features[0])

    for fold_number, validation_indices in enumerate(folds, start=1):
        training_indices = np.setdiff1d(all_indices, validation_indices)
        fold_training_features = train_features[training_indices]
        fold_training_labels = train_labels[training_indices]
        fold_features = train_features[validation_indices]
        fold_labels = train_labels[validation_indices]

        # normalize each mel band with the mean and spread of the training clips of this fold
        # (computed without the held-out fold, so its score stays honest)
        mean = fold_training_features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
        std = fold_training_features.std(
            dim=(0, 1, 3), unbiased=False, keepdim=True
        ).clamp_min(1e-5).to(DEVICE)

        class_counts = torch.bincount(
            fold_training_labels.long(), minlength=2
        ).float()
        positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
        loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

        training_loader = DataLoader(
            TensorDataset(fold_training_features, fold_training_labels),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        validation_loader = DataLoader(
            TensorDataset(fold_features, fold_labels),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        model = MaskCNN().to(DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=1e-5
        )

        # early stopping: keep the predictions of the epoch with the lowest validation loss
        best_loss = float("inf")
        best_epoch = 0
        stale_epochs = 0
        history = {
            "train_loss": [],
            "validation_loss": [],
            "train_accuracy": [],
            "validation_accuracy": [],
        }
        print(f"\nfold {fold_number}/{FOLDS}")

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_accuracy = train_epoch(
                model, training_loader, optimizer, loss_function, mean, std
            )
            valid_loss, valid_accuracy, valid_probabilities = evaluate(
                model, validation_loader, loss_function, mean, std
            )
            scheduler.step()
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(valid_loss)
            history["train_accuracy"].append(train_accuracy)
            history["validation_accuracy"].append(valid_accuracy)

            print(
                f"epoch {epoch:02}/{EPOCHS} | "
                f"train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"validation loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e}"
            )

            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
                # out-of-fold: each clip is predicted by the model that never trained on it
                out_of_fold[validation_indices] = valid_probabilities
                stale_epochs = 0
            else:
                stale_epochs += 1

            if stale_epochs >= EARLY_STOPPING:
                break

        fold_histories.append(history)
        best_epochs.append(best_epoch)
        print(f"best validation loss: {best_loss:.4f} at epoch {best_epoch}")

    # accuracy over all 8000 out-of-fold predictions: the local estimate of the test accuracy
    oof_accuracy = np.mean((out_of_fold >= 0.5) == train_labels.numpy())
    print(f"\ntraining-set out-of-fold accuracy: {oof_accuracy:.4f}")
    plot_training_curves(
        fold_histories, "loss", LOSS_PLOT, "Cross-validation loss", "Loss"
    )
    plot_training_curves(
        fold_histories,
        "accuracy",
        ACCURACY_PLOT,
        "Cross-validation accuracy",
        "Accuracy",
    )

    # use cross-validation to choose a training duration, then refit every ensemble member
    # using both the training and validation examples
    final_epochs = max(1, int(np.median(best_epochs)))
    all_features = torch.cat((train_features, validation_features))
    all_labels = torch.cat((train_labels, validation_labels))
    print(f"\nrefitting {FOLDS} models on all {len(all_labels)} labeled files")
    print(f"final training duration: {final_epochs} epochs")

    mean = all_features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
    std = all_features.std(dim=(0, 1, 3), unbiased=False, keepdim=True)
    std = std.clamp_min(1e-5).to(DEVICE)
    class_counts = torch.bincount(all_labels.long(), minlength=2).float()
    positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    full_loader = DataLoader(
        TensorDataset(all_features, all_labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    test_predictions = []

    for model_number in range(1, FOLDS + 1):
        model = MaskCNN().to(DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=final_epochs, eta_min=1e-5
        )

        for epoch in range(1, final_epochs + 1):
            train_loss, train_accuracy = train_epoch(
                model, full_loader, optimizer, loss_function, mean, std
            )
            scheduler.step()
            print(
                f"final model {model_number}/{FOLDS} | "
                f"epoch {epoch}/{final_epochs} | "
                f"loss {train_loss:.4f}, accuracy {train_accuracy:.4f}"
            )

        torch.save(
            {
                "model_state": model.state_dict(),
                "mean": mean.cpu(),
                "std": std.cpu(),
                "epochs": final_epochs,
            },
            OUTPUT_DIR / f"final_model_{model_number}.pt",
        )
        test_predictions.append(predict(model, test_features, mean, std))

    # the ensemble: the average probability of the five final models, labelled mask at >= 0.5
    average_predictions = np.mean(test_predictions, axis=0)
    with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(
            (name, int(probability >= 0.5))
            for name, probability in zip(test_names, average_predictions)
        )

    print(f"saved local submission to {SUBMISSION_FILE}")


main()

