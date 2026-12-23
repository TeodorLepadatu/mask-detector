import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

import csv
import time
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset




##### paths and training settings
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

AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_examples.png"
PHASE1_PLOT = OUTPUT_DIR / "phase1_train_validation.png"
PHASE2_PLOT = OUTPUT_DIR / "phase2_train_plus_validation.png"
PHASE1_LAST_MODEL = OUTPUT_DIR / "phase1_last.pt"
PHASE1_BEST_MODEL = OUTPUT_DIR / "phase1_best_validation.pt"
FINAL_MODEL = OUTPUT_DIR / "final_model.pt"

SAMPLE_RATE = 16_000  # every clip is 1 s of 16 kHz audio
FFT_SIZE = 512
HOP_SIZE = 160  # 10 ms between frames, so 101 frames per clip
# TODO: 128 bins? 64 is what most examples use
MEL_BINS = 64
BATCH_SIZE = 64
# try 2 trains a single model in two phases instead of 5 folds: phase 1 on train.txt only, watching
# validation.txt every epoch to see how long training helps
EPOCHS = 300                 # phase 1: train only, monitored on validation
FINETUNE_EPOCHS = 100        # phase 2: train + validation
LEARNING_RATE = 1e-3         # phase 1 peak LR (cosine -> MIN_LEARNING_RATE)
FINETUNE_LEARNING_RATE = 3e-4  # phase 2 peak LR (cosine -> MIN_LEARNING_RATE)
MIN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
LOG_EVERY = 5                # print a progress line every N epochs

# lets do some actual plotting
# colours of the training and validation curves in the plots
TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)


##### read manifests and convert audio into mel-spectrograms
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
    # vars:
    #   wf = the opened wav file
    #   n_channels = 1 = mono, 2 = stereo
    #   sr = samples per second of this file (should be 16000 anyway)
    #   t_old = time in seconds of every original sample
    #   n_new = how many samples the clip has at 16 kHz
    #   t_new = time in seconds of every new sample
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sr = wf.getframerate()
        # 16-bit PCM samples, scaled to [-1, 1)
        audio = np.frombuffer(
            wf.readframes(wf.getnframes()), dtype="<i2"
        ).astype(np.float32) / 32768.0

    # stereo is averaged to mono
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    # other sample rates are resampled by linear interpolation
    if sr != SAMPLE_RATE:
        t_old = np.arange(audio.size) / sr
        n_new = round(audio.size * SAMPLE_RATE / sr)
        t_new = np.arange(n_new) / SAMPLE_RATE
        audio = np.interp(t_new, t_old, audio).astype(np.float32)

    # cut or zero-pad to exactly one second, so every clip has the same size
    if audio.size > SAMPLE_RATE:
        audio = audio[:SAMPLE_RATE]
    elif audio.size < SAMPLE_RATE:
        audio = np.pad(audio, (0, SAMPLE_RATE - audio.size))
    return audio.astype(np.float32)


# mel filterbank. took me a while to get this one: each row is a triangle over the fft bins,
# and the triangles get wider for higher frequencies because of the log in the mel formula.
# (if I forget again: plot filters[5] and filters[60])
def make_mel_filterbank():
    # mel scale: m = 2595 log10(1 + f / 700). The bands are equally spaced in mel, so they are
    # narrow at low frequencies and wide at high ones, roughly like human hearing
    # vars:
    #   top_mel = the nyquist frequency (8 kHz) converted to mel
    #   mel_pts = band edges, evenly spaced in mel
    #   hz_pts = the same edges back in Hz (so NOT evenly spaced anymore)
    #   fft_freqs = the frequency in Hz of every fft bin
    #   fbank = the filterbank matrix, one row (triangle) per mel band
    #   i = which mel band
    #   up = left side of the triangle
    #   down = right side of the triangle
    top_mel = 2595.0 * np.log10(1.0 + (SAMPLE_RATE / 2) / 700.0)
    mel_pts = np.linspace(0.0, top_mel, MEL_BINS + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    fbank = np.zeros((MEL_BINS, len(fft_freqs)), dtype=np.float32)
    # print(fbank.shape, fbank.max())

    # each filter is a triangle that rises from one band edge to the centre and falls to the next
    for i in range(MEL_BINS):
        low, center, high = hz_pts[i : i + 3]
        up = (fft_freqs - low) / max(center - low, 1e-12)
        down = (high - fft_freqs) / max(high - center, 1e-12)
        fbank[i] = np.maximum(0.0, np.minimum(up, down))

    return fbank


# reflect padding so the first frame isn't half zeros (I think that's the reason everyone does it)
# rfft only returns FFT_SIZE // 2 + 1 bins, the other half is a mirror image for real signals
# the hann window fades each frame in/out, otherwise the hard cut at the edges adds fake frequencies
def make_spectrogram(audio, filters):
    # pad by half a window so the first and last frames are centred on the clip's ends
    # vars:
    #   pad = half a window, added at both ends
    #   fft_out = complex fft of every frame (magnitude AND phase per bin)
    #   pow_spec = |fft|^2 = energy per frequency bin, phase thrown away
    #   mel_energy = energy summed inside each mel triangle
    pad = FFT_SIZE // 2
    audio = np.pad(audio, (pad, pad), mode="reflect")
    # overlapping windows of FFT_SIZE samples, one every HOP_SIZE samples
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT_SIZE)[::HOP_SIZE]
    # Hann window against spectral leakage, then the FFT
    fft_out = np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=1)
    pow_spec = fft_out.real**2 + fft_out.imag**2
    # print(pow_spec.shape)  # (frames, fft bins)
    mel_energy = pow_spec @ filters.T  # power summed inside each mel band
    # log compresses the huge range of power values; the floor avoids log(0).
    # Shape (1, mel bins, frames): one input channel for the CNN
    return np.log(np.maximum(mel_energy, 1e-10)).T[np.newaxis].astype(np.float32)


def load_spectrograms(directory, names, filters):
    spectrograms = []
    for number, name in enumerate(names, start=1):
        audio = load_audio(directory / name)
        spectrograms.append(make_spectrogram(audio, filters))
        if number % 1000 == 0: # stop spam
            print(f"processed {number}/{len(names)} files in {directory.name}")
    return np.stack(spectrograms)


##### residual CNN for classifying a spectrogram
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
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs)).squeeze(1)



##### spectrogram augmentation and plotting helpers
# the augmentation is the one of try 1: a random time stretch (speed 0.85 to 1.15) and a time shift
# of up to 8 frames, applied to the normalized spectrogram

def augment_spectrograms(spectrograms, speed=None, shift=None):
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device

    # stretch/squeeze time slightly and shift the utterance along the time axis.
    if speed is None:
        speed = torch.empty(batch_size, device=device).uniform_(0.85, 1.15)
    if shift is None:
        shift = torch.randint(-8, 9, (batch_size, 1), device=device)
    speed = torch.as_tensor(speed, dtype=torch.float32, device=device).view(-1)
    shift = torch.as_tensor(shift, dtype=torch.float32, device=device).view(-1, 1)

    time_axis = torch.arange(frames, device=device).float().view(1, -1)
    source_time = (time_axis - shift) * speed.view(-1, 1)
    x_grid = 2.0 * source_time / max(frames - 1, 1) - 1.0

    mel_axis = torch.linspace(-1.0, 1.0, mel_bins, device=device)
    y_grid = mel_axis.view(1, -1, 1).expand(batch_size, -1, frames)
    grid = torch.stack(
        (x_grid.unsqueeze(1).expand(-1, mel_bins, -1), y_grid), dim=-1
    )
    return F.grid_sample(
        spectrograms, grid, padding_mode="zeros", align_corners=True
    )

def plot_augmentation_examples(features, labels, mean, std, file_path):
    # show two clips per class: the original next to three augmented versions
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        # two random clips of this class
        rows.extend((int(index), label) for index in np.random.choice(candidates, 2, replace=False))

    # the original, then the slowest, a shifted and the fastest version
    settings = [(None, None), (0.85, -8), (1.00, 8), (1.15, 0)]
    mean, std = mean.cpu(), std.cpu()
    figure, axes = plt.subplots(
        len(rows), len(settings), figsize=(14, 2.6 * len(rows)),
        sharex=True, sharey=True, constrained_layout=True,
    )

    for row, (index, label) in enumerate(rows):
        normalized = (features[index : index + 1] - mean) / std
        lower, upper = np.percentile(normalized.numpy(), (1, 99))
        for column, (speed, shift) in enumerate(settings):
            if speed is None:
                image, title = normalized, "original"
            else:
                image = augment_spectrograms(normalized, [speed], [shift])
                title = f"speed {speed:.2f}, shift {shift:+d}"
            axis = axes[row, column]
            plot = axis.imshow(
                image[0, 0].numpy(), origin="lower", aspect="auto",
                interpolation="nearest", vmin=lower, vmax=upper, cmap="magma",
            )
            axis.set_title(title, fontsize=10)
            if column == 0:
                class_name = "mask" if label == 1 else "no mask"
                axis.set_ylabel(f"clip {index} ({class_name})\nmel bin")
            if row == len(rows) - 1:
                axis.set_xlabel("time frame (10 ms)")

    figure.colorbar(plot, ax=axes, label="normalized log-mel power", shrink=0.6)
    figure.suptitle("Training augmentation: random time stretch + shift", fontsize=13)
    figure.savefig(file_path, dpi=150)
    plt.close("all")


def plot_history(history, series, title, file_path, mark_best=False):
    # loss and accuracy side by side, one line per split
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    figure, (loss_axis, accuracy_axis) = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True
    )

    for axis, metric, y_label in (
        (loss_axis, "loss", "BCE loss"),
        (accuracy_axis, "accuracy", "accuracy"),
    ):
        for split, label, color in series:
            values = history[f"{split}_{metric}"]
            axis.plot(epochs, values, label=label, color=color, linewidth=1.6)
        axis.set_xlabel("epoch")
        axis.set_ylabel(y_label)
        axis.grid(True, alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    if mark_best:
        # mark the epochs with the lowest validation loss and the highest validation accuracy
        best_loss_epoch = int(np.argmin(history["validation_loss"])) + 1
        best_accuracy_epoch = int(np.argmax(history["validation_accuracy"])) + 1
        loss_axis.axvline(best_loss_epoch, color="#666666", linestyle=":", linewidth=1)
        loss_axis.annotate(
            f"min val loss {min(history['validation_loss']):.3f} (epoch {best_loss_epoch})",
            (best_loss_epoch, min(history["validation_loss"])),
            xytext=(8 if best_loss_epoch < 0.7 * len(epochs) else -8, 30),
            ha="left" if best_loss_epoch < 0.7 * len(epochs) else "right",
            textcoords="offset points", fontsize=9, color="#191919",
        )
        accuracy_axis.axvline(best_accuracy_epoch, color="#666666", linestyle=":", linewidth=1)
        accuracy_axis.annotate(
            f"max val acc {max(history['validation_accuracy']):.4f} (epoch {best_accuracy_epoch})",
            (best_accuracy_epoch, max(history["validation_accuracy"])),
            xytext=(8 if best_accuracy_epoch < 0.7 * len(epochs) else -8, -30),
            ha="left" if best_accuracy_epoch < 0.7 * len(epochs) else "right",
            textcoords="offset points", fontsize=9, color="#191919",
        )

    loss_axis.legend(frameon=False)
    loss_axis.set_title("Loss")
    accuracy_axis.set_title("Accuracy")
    figure.suptitle(title, fontsize=13)
    figure.savefig(file_path, dpi=150)
    plt.close("all")


##### training and evaluation for one epoch
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = (spectrograms.to(DEVICE) - mean) / std
        # a new random augmentation every time a clip is seen
        spectrograms = augment_spectrograms(spectrograms)
        labels = labels.to(DEVICE)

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


# Binary cross-entropy on the logit. pos_weight = (unmasked clips) / (masked clips) gives
# both classes the same total weight, so a small class imbalance doesn't bias the model.
def make_loss_function(labels):
    class_counts = torch.bincount(labels.long(), minlength=2).float()
    positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
    return nn.BCEWithLogitsLoss(pos_weight=positive_weight)


# the weights are saved together with the normalization statistics they were trained with
def save_checkpoint(path, model, mean, std, **extra):
    torch.save(
        {"model_state": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(), **extra},
        path,
    )


# ---------------------------------------------------------
# load every split once and show what the augmentation does
# ------------------------------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_names, train_labels = read_manifest(TRAIN_LABELS, has_labels=True)
validation_names, validation_labels = read_manifest(VALIDATION_LABELS, has_labels=True)
test_names, _ = read_manifest(TEST_NAMES, has_labels=False)

filters = make_mel_filterbank()
train_features = torch.from_numpy(load_spectrograms(TRAIN_DIR, train_names, filters))
validation_features = torch.from_numpy(
    load_spectrograms(VALIDATION_DIR, validation_names, filters)
)
test_features = torch.from_numpy(load_spectrograms(TEST_DIR, test_names, filters))
train_labels = torch.tensor(train_labels, dtype=torch.float32)
validation_labels = torch.tensor(validation_labels, dtype=torch.float32)

# per-mel-bin normalization statistics from the training split only. Phase 2 keeps them, so
# the model sees inputs on the same scale throughout.
mean = train_features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
std = train_features.std(dim=(0, 1, 3), unbiased=False, keepdim=True).clamp_min(1e-5).to(DEVICE)

print(f"train {tuple(train_features.shape)}, validation {tuple(validation_features.shape)}, "
      f"test {tuple(test_features.shape)}")
plot_augmentation_examples(train_features, train_labels, mean, std, AUGMENTATION_PLOT)


# ----------------------------------------------------------
# phase 1: 300 epochs on train, validation every epoch
# ------------------------------------------------------------
loss_function = make_loss_function(train_labels)
train_loader = DataLoader(
    TensorDataset(train_features, train_labels), batch_size=BATCH_SIZE, shuffle=True
)
validation_loader = DataLoader(
    TensorDataset(validation_features, validation_labels), batch_size=BATCH_SIZE, shuffle=False
)

model = MaskCNN().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=MIN_LEARNING_RATE
)

phase1_history = {key: [] for key in (
    "train_loss", "validation_loss", "train_accuracy", "validation_accuracy", "lr"
)}
best_validation_accuracy = 0.0
start = time.time()

for epoch in range(1, EPOCHS + 1):
    phase1_history["lr"].append(optimizer.param_groups[0]["lr"])
    train_loss, train_accuracy = train_epoch(
        model, train_loader, optimizer, loss_function, mean, std
    )
    valid_loss, valid_accuracy, _ = evaluate(
        model, validation_loader, loss_function, mean, std
    )
    scheduler.step()
    phase1_history["train_loss"].append(train_loss)
    phase1_history["validation_loss"].append(valid_loss)
    phase1_history["train_accuracy"].append(train_accuracy)
    phase1_history["validation_accuracy"].append(valid_accuracy)

    # keep a copy of the model with the best validation accuracy so far (for comparison only;
    # phase 2 continues from the last epoch, not from this one)
    improved = valid_accuracy > best_validation_accuracy
    if improved:
        best_validation_accuracy = valid_accuracy
        save_checkpoint(PHASE1_BEST_MODEL, model, mean, std, epoch=epoch,
                        validation_accuracy=valid_accuracy)

    if improved or epoch % LOG_EVERY == 0 or epoch == 1:
        print(
            f"epoch {epoch:03}/{EPOCHS} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
            f"val loss {valid_loss:.4f}, acc {valid_accuracy:.4f} | "
            f"lr {phase1_history['lr'][-1]:.2e} | {time.time() - start:.0f}s"
            + ("  *best" if improved else "")
        )

save_checkpoint(PHASE1_LAST_MODEL, model, mean, std, epoch=EPOCHS,
                history=phase1_history)
print(f"\nphase 1 done: final val acc {phase1_history['validation_accuracy'][-1]:.4f}, "
      f"best val acc {best_validation_accuracy:.4f} "
      f"(epoch {int(np.argmax(phase1_history['validation_accuracy'])) + 1})")

plot_history(
    phase1_history,
    (("train", "train (8000, augmented)", TRAIN_COLOR),
     ("validation", "validation (1000)", VALIDATION_COLOR)),
    "Phase 1: 300 epochs on train",
    PHASE1_PLOT,
    mark_best=True,
)

##### phase 2: continue for 100 epochs on train + validation
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
loss_function = make_loss_function(all_labels)
full_loader = DataLoader(
    TensorDataset(all_features, all_labels), batch_size=BATCH_SIZE, shuffle=True
)
full_eval_loader = DataLoader(
    TensorDataset(all_features, all_labels), batch_size=BATCH_SIZE, shuffle=False
)

# a new optimizer and a shorter cosine schedule, at a lower learning rate, for the extra epochs
optimizer = torch.optim.AdamW(
    model.parameters(), lr=FINETUNE_LEARNING_RATE, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=FINETUNE_EPOCHS, eta_min=MIN_LEARNING_RATE
)

# "validation" keys hold the clean eval on all 9000 clips so plot_history can be reused.
phase2_history = {key: [] for key in (
    "train_loss", "validation_loss", "train_accuracy", "validation_accuracy", "lr"
)}
start = time.time()

for epoch in range(1, FINETUNE_EPOCHS + 1):
    phase2_history["lr"].append(optimizer.param_groups[0]["lr"])
    train_loss, train_accuracy = train_epoch(
        model, full_loader, optimizer, loss_function, mean, std
    )
    clean_loss, clean_accuracy, _ = evaluate(
        model, full_eval_loader, loss_function, mean, std
    )
    scheduler.step()
    phase2_history["train_loss"].append(train_loss)
    phase2_history["validation_loss"].append(clean_loss)
    phase2_history["train_accuracy"].append(train_accuracy)
    phase2_history["validation_accuracy"].append(clean_accuracy)

    if epoch % LOG_EVERY == 0 or epoch == 1:
        print(
            f"epoch {epoch:03}/{FINETUNE_EPOCHS} | "
            f"train(aug) loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
            f"clean 9000 loss {clean_loss:.4f}, acc {clean_accuracy:.4f} | "
            f"lr {phase2_history['lr'][-1]:.2e} | {time.time() - start:.0f}s"
        )

save_checkpoint(FINAL_MODEL, model, mean, std,
                epochs=EPOCHS + FINETUNE_EPOCHS, history=phase2_history)

plot_history(
    phase2_history,
    (("train", "train (9000, augmented)", TRAIN_COLOR),
     ("validation", "clean eval (9000, no augmentation)", VALIDATION_COLOR)),
    "Phase 2: 100 more epochs on train + validation",
    PHASE2_PLOT,
)

##### write submission
test_probabilities = predict(model, test_features, mean, std)
# label 1 (mask) when the probability is at least 0.5
test_predictions = (test_probabilities >= 0.5).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, test_predictions))

print(f"saved {len(test_names)} predictions to {SUBMISSION_FILE}")
print(f"predicted mask fraction: {test_predictions.mean():.3f} "
      f"(train+val: {all_labels.mean().item():.3f})")
