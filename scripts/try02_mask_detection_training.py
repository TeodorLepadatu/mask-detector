# Converted from mask_detection_training.ipynb as of git commit 63a9bce (try 2).
# Writes submission.csv, renamed by hand to submission2.csv.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The code of every cell is the
# notebook's code, unchanged. The only addition is the block right below.
#
# Run it from the repository root, or from any folder inside it (the code finds the
# root by looking for train.txt):
#     python scripts/try02_mask_detection_training.py
# It also runs cell by cell in VS Code's Interactive Window.

# --- script-only addition (not in the notebook) -------------------------------------
# Outside Jupyter, draw figures off-screen: plt.show() then doesn't open a window and
# block the run. The notebook's own savefig calls still save every figure to disk.
import sys
import warnings

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message=".*non-interactive.*cannot be shown")
# -------------------------------------------------------------------------------------


# %% [markdown]
# # Surgical mask detection: single model
#
# The features, residual CNN, augmentation, loss, and optimizer are the same as before. The only change is the training schedule: one model instead of a cross-validated ensemble. Every weight is initialized from scratch, with no pretrained model.
#
# 1. **Phase 1** trains on `train.txt` (8000 clips) for 300 epochs and reports validation metrics on `validation.txt` (1000 clips) after each epoch.
# 2. **Phase 2** continues training the same model for 100 more epochs on train and validation combined (9000 clips).
# 3. The phase-2 model predicts the test set and writes `submission.csv`.
#
# Plots are saved to `mask_model_output/` and shown inline. Run the cells in order. Each phase is in its own cell, so a phase can be rerun without reloading the audio.


# %%
"""Train a residual CNN on audio mel-spectrograms and save local predictions."""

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


# %% [markdown]
# ## Settings and paths


# %%
# ------------------------------------------------------------
# paths and training settings
# ------------------------------------------------------------
# In notebooks, __file__ is unavailable. Locate the workspace by its manifests.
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
SUBMISSION_FILE = ROOT_DIR / "submission.csv"

AUGMENTATION_PLOT = OUTPUT_DIR / "augmentation_examples.png"
PHASE1_PLOT = OUTPUT_DIR / "phase1_train_validation.png"
PHASE2_PLOT = OUTPUT_DIR / "phase2_train_plus_validation.png"
PHASE1_LAST_MODEL = OUTPUT_DIR / "phase1_last.pt"
PHASE1_BEST_MODEL = OUTPUT_DIR / "phase1_best_validation.pt"
FINAL_MODEL = OUTPUT_DIR / "final_model.pt"

SAMPLE_RATE = 16_000
FFT_SIZE = 512
HOP_SIZE = 160
MEL_BINS = 64
BATCH_SIZE = 64
EPOCHS = 300                 # phase 1: train only, monitored on validation
FINETUNE_EPOCHS = 100        # phase 2: train + validation
LEARNING_RATE = 1e-3         # phase 1 peak LR (cosine -> MIN_LEARNING_RATE)
FINETUNE_LEARNING_RATE = 3e-4  # phase 2 peak LR (cosine -> MIN_LEARNING_RATE)
MIN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
LOG_EVERY = 5                # print a progress line every N epochs
SEED = 42

# Series colors: training = blue, validation / held-out = orange.
TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)


# %% [markdown]
# ## Audio preparation and mel features


# %%
# ------------------------------------------------------------
# read manifests and convert audio into mel-spectrograms
# ------------------------------------------------------------
def read_manifest(path, has_labels):
    names = []
    labels = []

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.reader(file):
            if not row:
                continue

            name = row[0].strip()
            if has_labels:
                try:
                    label = int(row[1])
                except (IndexError, ValueError):
                    if name.lower() in ("name", "filename"):
                        continue
                    raise ValueError(f"Invalid label row in {path}: {row}") from None

                if label not in (0, 1):
                    raise ValueError(f"Expected label 0 or 1, got {label}")
                labels.append(label)

            names.append(name)

    if not names:
        raise ValueError(f"No files listed in {path}")
    return names, np.asarray(labels, dtype=np.int64) if has_labels else None


def load_audio(path):
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        audio = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()), dtype="<i2"
        ).astype(np.float32) / 32768.0

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM audio: {path}")
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != SAMPLE_RATE:
        old_times = np.arange(audio.size) / sample_rate
        new_size = round(audio.size * SAMPLE_RATE / sample_rate)
        new_times = np.arange(new_size) / SAMPLE_RATE
        audio = np.interp(new_times, old_times, audio).astype(np.float32)

    if audio.size > SAMPLE_RATE:
        audio = audio[:SAMPLE_RATE]
    elif audio.size < SAMPLE_RATE:
        audio = np.pad(audio, (0, SAMPLE_RATE - audio.size))
    return audio.astype(np.float32)


def make_mel_filterbank():
    mel_max = 2595.0 * np.log10(1.0 + (SAMPLE_RATE / 2) / 700.0)
    mel_points = np.linspace(0.0, mel_max, MEL_BINS + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    frequencies = np.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    filters = np.zeros((MEL_BINS, len(frequencies)), dtype=np.float32)

    for index in range(MEL_BINS):
        low, center, high = hz_points[index : index + 3]
        rising = (frequencies - low) / max(center - low, 1e-12)
        falling = (high - frequencies) / max(high - center, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))

    return filters


def make_spectrogram(audio, filters):
    padding = FFT_SIZE // 2
    audio = np.pad(audio, (padding, padding), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT_SIZE)[::HOP_SIZE]
    spectrum = np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    mel_power = power @ filters.T
    return np.log(np.maximum(mel_power, 1e-10)).T[np.newaxis].astype(np.float32)


def load_spectrograms(directory, names, filters):
    spectrograms = []
    for number, name in enumerate(names, start=1):
        audio = load_audio(directory / name)
        spectrograms.append(make_spectrogram(audio, filters))
        if number % 1000 == 0:
            print(f"processed {number}/{len(names)} files in {directory.name}")
    return np.stack(spectrograms)


# %% [markdown]
# ## Residual CNN


# %%
# ------------------------------------------------------------
# residual CNN for classifying a spectrogram
# ------------------------------------------------------------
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


# %% [markdown]
# ## Augmentation and plots
#
# The augmentation is unchanged: a random time stretch (speed 0.85 to 1.15) and a time shift of up to ±8 frames, both applied to the normalized spectrogram. `speed` and `shift` can also be passed in explicitly, which the example plot uses to label each panel.


# %%
# ------------------------------------------------------------
# spectrogram augmentation and plotting helpers
# ------------------------------------------------------------
def augment_spectrograms(spectrograms, speed=None, shift=None):
    batch_size, _, mel_bins, frames = spectrograms.shape
    device = spectrograms.device

    # Stretch/squeeze time slightly and shift the utterance along the time axis.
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
    """Show two clips per class: the original next to three augmented versions."""
    generator = np.random.default_rng(SEED)
    rows = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels.numpy() == label)
        rows.extend((int(index), label) for index in generator.choice(candidates, 2, replace=False))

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
    plt.show()


def plot_history(history, series, title, file_path, mark_best=False):
    """Loss and accuracy side by side, one line per split."""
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
    plt.show()


# %% [markdown]
# ## Training, evaluation, and prediction


# %%
# ------------------------------------------------------------
# training and evaluation for one epoch
# ------------------------------------------------------------
def train_epoch(model, loader, optimizer, loss_function, mean, std):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for spectrograms, labels in loader:
        spectrograms = (spectrograms.to(DEVICE) - mean) / std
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


def make_loss_function(labels):
    class_counts = torch.bincount(labels.long(), minlength=2).float()
    positive_weight = (class_counts[0] / class_counts[1]).to(DEVICE)
    return nn.BCEWithLogitsLoss(pos_weight=positive_weight)


def save_checkpoint(path, model, mean, std, **extra):
    torch.save(
        {"model_state": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(), **extra},
        path,
    )


# %% [markdown]
# ## Load audio and plot the augmentation


# %%
# ------------------------------------------------------------
# load every split once and show what the augmentation does
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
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

# Per-mel-bin normalization statistics from the training split only. Phase 2
# keeps these, so the model sees inputs on the same scale throughout.
mean = train_features.mean(dim=(0, 1, 3), keepdim=True).to(DEVICE)
std = train_features.std(dim=(0, 1, 3), unbiased=False, keepdim=True).clamp_min(1e-5).to(DEVICE)

print(f"train {tuple(train_features.shape)}, validation {tuple(validation_features.shape)}, "
      f"test {tuple(test_features.shape)}")
plot_augmentation_examples(train_features, train_labels, mean, std, AUGMENTATION_PLOT)


# %% [markdown]
# ## Phase 1: train for 300 epochs, monitor validation
#
# The learning rate follows a cosine schedule from 1e-3 down to 1e-5 over the 300 epochs. Validation is only monitored: it does not trigger early stopping, and the final weights are not selected from it. The best-validation checkpoint is still saved as `phase1_best_validation.pt` for reference. The run continues from the last epoch.


# %%
# ------------------------------------------------------------
# phase 1: 300 epochs on train, validation every epoch
# ------------------------------------------------------------
torch.manual_seed(SEED)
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


# %% [markdown]
# ## Phase 2: 100 more epochs on train and validation (9000 clips)
#
# Training continues from the last phase-1 weights. A new AdamW optimizer runs a fresh cosine schedule from 3e-4 down to 1e-5. Restarting at the full 1e-3 would undo much of phase 1, and continuing at 1e-5 would leave the 1000 new clips almost unused.
#
# No clips are held out in this phase, so two curves are plotted, both on the full 9000 clips:
# * **train (augmented)**: the running loss and accuracy during each epoch, measured with augmentation and dropout on.
# * **clean eval**: the loss and accuracy measured after each epoch in eval mode, with no augmentation. This is a fit metric, not a generalization estimate.


# %%
# ------------------------------------------------------------
# phase 2: continue for 100 epochs on train + validation
# ------------------------------------------------------------
torch.manual_seed(SEED + 1)
all_features = torch.cat((train_features, validation_features))
all_labels = torch.cat((train_labels, validation_labels))
loss_function = make_loss_function(all_labels)
full_loader = DataLoader(
    TensorDataset(all_features, all_labels), batch_size=BATCH_SIZE, shuffle=True
)
full_eval_loader = DataLoader(
    TensorDataset(all_features, all_labels), batch_size=BATCH_SIZE, shuffle=False
)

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


# %% [markdown]
# ## Predict the test set and save the submission


# %%
# ------------------------------------------------------------
# write submission.csv with the final phase-2 model
# ------------------------------------------------------------
test_probabilities = predict(model, test_features, mean, std)
test_predictions = (test_probabilities >= 0.5).astype(int)

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, test_predictions))

print(f"saved {len(test_names)} predictions to {SUBMISSION_FILE}")
print(f"predicted mask fraction: {test_predictions.mean():.3f} "
      f"(train+val: {all_labels.mean().item():.3f})")
