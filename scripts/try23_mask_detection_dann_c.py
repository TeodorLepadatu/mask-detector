# Script version of mask_detection_dann_c.ipynb (try 23).
# Fine-tunes member C (try 7b's SincNet) with domain-adversarial training (DANN), as try 22 did
# for D. Saves the result as new files (sincnet_long_dann_*; try 7b's C is not touched) and
# writes submission21.csv: A + B + DANN-C + DANN-D, with AdaBN.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try23_mask_detection_dann_c.py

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
# # Surgical mask detection: try 23, domain-adversarial fine-tuning (DANN) of member C
#
# | submission | method | public test |
# |---|---|---|
# | 16 | members A + B + C + D, 1/4 each, AdaBN on the test audio | 0.836 |
# | 17 | as 16, D retrained with 828 pseudo-labelled test clips | 0.843 |
# | 18 | as 17, C also retrained with pseudo-labels | 0.834 |
# | 19 | as 17, decision threshold 0.53 instead of 0.5 | 0.840 |
# | 20 | as 17, D fine-tuned with DANN (try 22) | **0.844** |
#
# ## Why we are doing this
#
# The test set is different audio from the labelled clips (other speakers, microphones, rooms): a classifier separates the two with AUC 0.96. The models learned mask cues on the labelled recordings, and on the test recordings they can't tell *"damped by a mask"* from *"recorded that way"*. That is the main reason for the gap between 93.4% out of fold and 84.4% on the test set.
#
# **Domain-adversarial training** (DANN, Ganin & Lempitsky 2015) attacks that directly. A small *domain head* learns to tell labelled clips from test clips by looking at the network's embedding, and a *gradient reversal layer* turns its learning signal around for the rest of the network, which is pushed to make the two sets indistinguishable, while the mask loss keeps the embedding useful for mask detection. Try 22 explains the method in detail.
#
# ## What try 22 showed (DANN on D)
#
# | member D | try 17 (pseudo-labels) | try 22 (+ DANN) |
# |---|---|---|
# | domain gap (probe AUC, 0.5 = none) | 0.838 | **0.716** |
# | out-of-fold accuracy | 0.9096 | **0.9110** |
# | test predicted masked | 57.0% | 56.3% |
#
# DANN did what it should: it removed a large part of the train/test difference from D's features, **at no cost** on the labelled clips. But D is only a quarter of the ensemble: its 85 changed test predictions became 31 changed ensemble labels, and the public score moved by one clip (0.843 → 0.844). A, B and C still carry the full train/test difference and outvote D on most clips it corrected.
#
# ## The plan: the same for C
#
# C (try 7b) is the closest relative of D: a SincNet on the raw waveform, with the same sinc layer, residual blocks, augmentation, mixup, SWA and TTA, but plain mean + standard deviation pooling instead of D's squeeze-excitation and attentive pooling. So the DANN fine-tuning of try 22 carries over unchanged, with C's own embedding (the 512 pooled numbers before its head). With C and D both adapted, **half of the ensemble** relies on features with a smaller train/test gap, so their corrections should start to win votes.
#
# **Advantages**, as for D: it targets the measured cause of the gap, it uses all 3000 test clips without needing labels for them (as AdaBN and pseudo-labelling do, so within the rules), it changes what the network relies on rather than only rescaling its features, its effect is measurable (the domain-gap probe), and an adapted C differs from A and B in a new way, which helps the ensemble.
#
# **Risks:** the network can also drop a real mask cue that happens to differ between the sets (watch the out-of-fold accuracy), and matching the overall feature distributions can mislead a few clips if the test set has a different share of masks. Neither showed up for D.
#
# **No pseudo-labels for C.** The original C never trained on pseudo-labelled clips, and the pseudo-labelled C (submission 18) did worse on the leaderboard (within noise, but not better). So C is fine-tuned on its own training clips only; DANN gets its test-side information from the domain loss. (`USE_PSEUDO_LABELS = True` adds try 17's 828 clips to the mask loss, as for D.)
#
# ## What is done, per fold (exactly as try 22)
#
# 1. load the fold's SWA model of try 7b;
# 2. `FINETUNE_EPOCHS` epochs at the low constant learning rate of try 7b's SWA phase; every step: 64 labelled clips (augmentation + mixup, mask loss) **and** `DOMAIN_BATCH` labelled clips of the fold's training part + `DOMAIN_BATCH` test clips (augmentation, domain loss through the gradient reversal), in one batch;
# 3. λ rises from 0 to `LAMBDA_MAX` = 0.5, as for D, so the results are directly comparable;
# 4. SWA over the second half of the epochs, BatchNorm statistics recomputed on the clean training clips;
# 5. held-out fold (TTA) and test set (TTA + AdaBN) predictions; domain gap before and after.
#
# "Labelled clips" are the `train/` and `validation/` folders together (9000 clips, the same 5 folds as every try since 4): they come from the same recordings (AUC 0.54 between them). A fold's 1800 held-out clips are never trained on; they give the out-of-fold accuracy and the domain-gap probe.
#
# **Files:** the fine-tuned models are saved as `sincnet_long_dann_fold_model_*.pt` and `sincnet_long_dann_probabilities.npz`; try 7b's C is only read. **Submission:** `submission21.csv` = A + B + DANN-C + DANN-D, 1/4 each, with AdaBN, so it differs from submission 20 only in C.
#
# Runtime: about 3 hours on the GTX 1650 (try 22 took 33 minutes per fold once warm; C is a little smaller than D).


# %%
"""Try 23: DANN fine-tuning of member C (try 7b SincNet); A + B + DANN-C + DANN-D."""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader, TensorDataset


# %% [markdown]
# ## Settings and paths


# %%
# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
C_SCRIPT = "try07b_mask_detection_sincnet_cv_long.py"     # C's model, augmentation, TTA, AdaBN

# input: try 7b's C and try 17's pseudo-labels (read only)
C_FOLD_MODEL = "sincnet_long_fold_model_{}.pt"
C_PROBABILITIES = OUTPUT_DIR / "sincnet_long_probabilities.npz"
PSEUDO_LABELS = OUTPUT_DIR / "sincnet_attention_pseudo_probabilities.npz"   # used if USE_PSEUDO_LABELS
# output: new files only
DANN_FOLD_MODEL = "sincnet_long_dann_fold_model_{}.pt"
DANN_PROBABILITIES = OUTPUT_DIR / "sincnet_long_dann_probabilities.npz"
DANN_PLOT = OUTPUT_DIR / "sincnet_long_dann_training.png"
SUBMISSION_FILE = ROOT_DIR / "submission21.csv"         # A + B + DANN-C + DANN-D, with AdaBN
REFERENCE_SUBMISSION = ROOT_DIR / "submission20.csv"    # A + B + C + DANN-D, with AdaBN, 0.844

# the other members, unchanged: (file, out-of-fold key, AdaBN test key)
OTHER_MEMBERS = {
    "A. CNN (try 8)": ("cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "B. CNN + transformer (try 9)": ("transformer_swa_probabilities.npz", "out_of_fold_swa",
                                     "test_swa_tta_adabn"),
    "D. SincNet + attention, pseudo-labels + DANN (try 22)": (
        "sincnet_attention_dann_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
}

USE_PSEUDO_LABELS = False    # C was trained without them; see the introduction
FOLDS = 5
FINETUNE_EPOCHS = 30         # passes over a fold's training clips
FINETUNE_SWA_START = 15      # weights of epochs 16-30 are averaged
FINETUNE_LR = 2e-4           # constant; try 7b's learning rate during its SWA phase
DOMAIN_HEAD_LR = 1e-3        # the new domain head starts from scratch
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of the ramp (as try 22)
LAMBDA_GAMMA = 10.0          # ramp shape: lambda = LAMBDA_MAX * (2 / (1 + exp(-10 p)) - 1)
DOMAIN_BATCH = 16            # labelled clips and test clips per step, each (the batch is 64 + 2 * 16).
                             # 32 each (128 clips per step) crosses the 4 GB GPU's memory limit: 8x slower
PROBE_STEPS = 400            # logistic-regression probe of the domain gap
SEED = 42

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# ## Member C's own code
#
# To fine-tune exactly the model try 7b trained, with the same augmentation, mixup, test-time augmentation and AdaBN, the definition cells of the try 7b script (everything before its "Load audio" cell) are run here in their own namespace, and the pieces needed are taken from it.


# %%
# ------------------------------------------------------------
# load try 7b's definitions
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


c = load_definitions(C_SCRIPT)
SincNet, augment_batch, mixup = c["SincNet"], c["augment_batch"], c["mixup"]
predict, predict_tta, adapt_batchnorm = c["predict"], c["predict_tta"], c["adapt_batchnorm"]
evaluate, make_loss_function, make_folds = c["evaluate"], c["make_loss_function"], c["make_folds"]
BATCH_SIZE, GRAD_CLIP, WEIGHT_DECAY, DEVICE = c["BATCH_SIZE"], c["GRAD_CLIP"], c["WEIGHT_DECAY"], c["DEVICE"]
print(f"device {DEVICE}, batch {BATCH_SIZE} labelled + {2 * DOMAIN_BATCH} domain clips, "
      f"TTA views {c['TTA_VIEWS']}")


# %% [markdown]
# ## Load the audio
#
# Labelled clips in the order train.txt, then validation.txt (as every saved out-of-fold array), loudness-normalised waveforms as in try 7b, and the 3000 test clips. Pseudo-labels only if `USE_PSEUDO_LABELS`.


# %%
# ------------------------------------------------------------
# waveforms, folds, (pseudo-labels), C's saved predictions
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
start = time.time()
train_names, train_labels = c["read_manifest"](c["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = c["read_manifest"](c["VALIDATION_LABELS"], has_labels=True)
test_names, _ = c["read_manifest"](c["TEST_NAMES"], has_labels=False)


def load_waveforms(directory, names):
    audio = np.stack([c["load_audio"](directory / name) for name in names])
    return c["normalize_loudness"](torch.from_numpy(audio))


all_audio = torch.cat((load_waveforms(c["TRAIN_DIR"], train_names),
                       load_waveforms(c["VALIDATION_DIR"], validation_names)))
test_audio = load_waveforms(c["TEST_DIR"], test_names)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
labels = all_labels.numpy()
folds = make_folds(labels)

saved_c = np.load(C_PROBABILITIES)
assert np.array_equal(saved_c["labels"], labels) and list(saved_c["names"]) == list(test_names)
c_out_of_fold = saved_c["out_of_fold"][2]          # try 7b's layout: row 2 = the SincNet
c_test = saved_c["sincnet_test_swa_tta_adabn"]

if USE_PSEUDO_LABELS:
    saved_pseudo = np.load(PSEUDO_LABELS)
    assert list(saved_pseudo["names"]) == list(test_names)
    pseudo_indices = saved_pseudo["pseudo_indices"]
    pseudo_labels = torch.from_numpy(saved_pseudo["pseudo_labels"]).float()
else:
    pseudo_indices, pseudo_labels = np.zeros(0, dtype=np.int64), torch.zeros(0)
pseudo_audio = test_audio[pseudo_indices]
print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)}, "
      f"pseudo-labelled {len(pseudo_indices)} | {time.time() - start:.0f} s")


# %% [markdown]
# ## Gradient reversal, domain head, embedding
#
# * `GradientReversal`: identity forward, gradient × (−λ) backward.
# * `DomainHead`: a small network from the 512-number embedding to one logit, P(test clip).
# * `embed`: C's forward pass up to its pooling (mean and standard deviation over time of the 256 channels). `model.head(embed(model, x))` is exactly `model(x)` (checked below).
#
# **The domain-gap probe.** A fresh logistic regression on the frozen embeddings: half the fold's held-out clips and half the test clips to fit, the other halves to score (AUC). 1.0 = the sets are perfectly separable, 0.5 = indistinguishable. Measured before and after fine-tuning.


# %%
# ------------------------------------------------------------
# DANN building blocks and the domain-gap probe
# ------------------------------------------------------------
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(context, inputs, strength):
        context.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(context, gradient):
        return -context.strength * gradient, None


class DomainHead(nn.Module):
    def __init__(self, inputs=512, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


def embed(model, audio):
    """C's forward pass up to its mean + std pooling: (batch, 512)."""
    if audio.dim() == 2:
        audio = audio.unsqueeze(1)
    features = model.blocks(model.after_sinc(model.sinc(audio)))
    return torch.cat((features.mean(dim=2), features.std(dim=2)), dim=1)


def embeddings(model, audio):
    model.eval()
    values = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False):
            values.append(embed(model, batch.to(DEVICE)).cpu())
    return torch.cat(values)


def lambda_at(progress):
    """DANN schedule: 0 at the start, LAMBDA_MAX at the end, steepest early."""
    return LAMBDA_MAX * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


def auc(scores, positive):
    """Area under the ROC curve (Mann-Whitney), positive = boolean array."""
    ranks = np.argsort(np.argsort(scores)) + 1
    n_positive, n_negative = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def domain_gap(model, source_audio, target_audio, seed=SEED):
    """AUC of a fresh logistic regression telling source from target embeddings (held-out halves)."""
    source, target = embeddings(model, source_audio), embeddings(model, target_audio)
    generator = torch.Generator().manual_seed(seed)
    source, target = source[torch.randperm(len(source), generator=generator)], \
        target[torch.randperm(len(target), generator=generator)]
    half_s, half_t = len(source) // 2, len(target) // 2
    fit_x = torch.cat((source[:half_s], target[:half_t]))
    fit_y = torch.cat((torch.zeros(half_s), torch.ones(half_t)))
    score_x = torch.cat((source[half_s:], target[half_t:]))
    score_y = np.concatenate((np.zeros(len(source) - half_s), np.ones(len(target) - half_t))).astype(bool)
    mean, std = fit_x.mean(0), fit_x.std(0).clamp_min(1e-5)
    fit_x, score_x = (fit_x - mean) / std, (score_x - mean) / std
    probe = nn.Linear(fit_x.shape[1], 1)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(half_s / half_t))
    for _ in range(PROBE_STEPS):
        optimizer.zero_grad()
        loss_function(probe(fit_x).squeeze(1), fit_y).backward()
        optimizer.step()
    with torch.no_grad():
        return auc(probe(score_x).squeeze(1).numpy(), score_y)


def accuracy(probabilities, truth):
    return float(np.mean((probabilities >= 0.5) == truth))


def log_loss(probabilities, truth):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-np.mean(truth * np.log(probabilities) + (1 - truth) * np.log(1 - probabilities)))


def load_c(fold_number, fold_indices):
    checkpoint = torch.load(OUTPUT_DIR / C_FOLD_MODEL.format(fold_number), map_location="cpu",
                            weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), "folds differ from try 7b"
    model = SincNet().to(DEVICE)
    model.load_state_dict(checkpoint["swa_state"])
    return model


# embed + head must reproduce the model's own forward pass
check_model = load_c(1, folds[0]).eval()
with torch.no_grad():
    check_audio = all_audio[:8].to(DEVICE)
    assert torch.allclose(check_model.head(embed(check_model, check_audio)).squeeze(1),
                          check_model(check_audio), atol=1e-5)
del check_model
print("embed + head == forward: ok")


# %% [markdown]
# ## Fine-tuning one fold
#
# Each step: augmentation + mixup on the labelled batch (mask loss with try 7b's class weight), augmentation on `DOMAIN_BATCH` labelled clips of this fold's training part + `DOMAIN_BATCH` test clips (domain loss). One forward pass for all of them, one backward pass for the sum of both losses; the gradient reversal turns the domain loss's push on the network around. The held-out fold is never used for training.
#
# Logged per epoch: λ, the two losses, how often the domain head is right (≈ 50% means it can no longer tell the sets apart; it always stays a little above, since it keeps adapting), and the held-out fold's accuracy (current weights, no TTA; the final numbers below use the SWA weights with TTA).


# %%
# ------------------------------------------------------------
# DANN fine-tuning of one fold model
# ------------------------------------------------------------
def make_finetune_optimizers(model, domain_head):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():   # as try 7b: no decay on biases, norms, sinc cutoffs
        (no_decay if parameter.ndim <= 1 or name.startswith("sinc.") else decay).append(parameter)
    model_optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                                         {"params": no_decay, "weight_decay": 0.0}], lr=FINETUNE_LR)
    head_optimizer = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return model_optimizer, head_optimizer


def finetune_fold(fold_number, fold_indices):
    torch.manual_seed(SEED + fold_number)
    generator = torch.Generator().manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(np.arange(len(labels)), fold_indices)
    source_audio = all_audio[training_indices]                       # domain 0: labelled recordings
    training_audio = torch.cat((source_audio, pseudo_audio))
    training_labels = torch.cat((all_labels[training_indices], pseudo_labels))
    loss_function = make_loss_function(training_labels)
    training_loader = DataLoader(TensorDataset(training_audio, training_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    fold_loader = DataLoader(TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = load_c(fold_number, fold_indices)
    domain_head = DomainHead().to(DEVICE)
    swa_model = AveragedModel(model)
    model_optimizer, head_optimizer = make_finetune_optimizers(model, domain_head)
    domain_targets = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)
    total_steps, step = FINETUNE_EPOCHS * len(training_loader), 0
    history = {key: [] for key in ("lambda", "mask_loss", "domain_loss", "domain_accuracy",
                                   "held_out_accuracy")}

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        domain_head.train()
        sums = {"mask_loss": 0.0, "domain_loss": 0.0, "domain_correct": 0, "domain_total": 0}
        for audio, targets in training_loader:
            strength = lambda_at(step / total_steps)
            audio, targets = mixup(augment_batch(audio.to(DEVICE)), targets.to(DEVICE))
            source = source_audio[torch.randint(len(source_audio), (DOMAIN_BATCH,), generator=generator)]
            target = test_audio[torch.randint(len(test_audio), (DOMAIN_BATCH,), generator=generator)]
            domain_audio = augment_batch(torch.cat((source, target)).to(DEVICE))

            embedding = embed(model, torch.cat((audio, domain_audio)))
            mask_logits = model.head(embedding[: len(targets)]).squeeze(1)
            domain_logits = domain_head(GradientReversal.apply(embedding[len(targets):], strength))
            mask_loss = loss_function(mask_logits, targets)
            domain_loss = F.binary_cross_entropy_with_logits(domain_logits, domain_targets)

            model_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            (mask_loss + domain_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            model_optimizer.step()
            head_optimizer.step()

            step += 1
            sums["mask_loss"] += mask_loss.item()
            sums["domain_loss"] += domain_loss.item()
            sums["domain_correct"] += ((domain_logits >= 0) == domain_targets.bool()).sum().item()
            sums["domain_total"] += len(domain_targets)
        if epoch > FINETUNE_SWA_START:
            swa_model.update_parameters(model)

        _, held_out_accuracy = evaluate(model, fold_loader, loss_function)
        history["lambda"].append(strength)
        history["mask_loss"].append(sums["mask_loss"] / len(training_loader))
        history["domain_loss"].append(sums["domain_loss"] / len(training_loader))
        history["domain_accuracy"].append(sums["domain_correct"] / sums["domain_total"])
        history["held_out_accuracy"].append(held_out_accuracy)
        print(f"  epoch {epoch:02} | lambda {strength:.2f} | mask loss {history['mask_loss'][-1]:.4f} | "
              f"domain loss {history['domain_loss'][-1]:.3f}, head right {history['domain_accuracy'][-1]:.1%} | "
              f"held-out acc {held_out_accuracy:.4f} | {time.time() - start:.0f} s"
              + ("  [averaging]" if epoch > FINETUNE_SWA_START else ""))

    # SWA model: averaged weights, BatchNorm statistics on the clean training clips (as try 7b)
    update_bn(DataLoader(TensorDataset(training_audio), batch_size=BATCH_SIZE, shuffle=False),
              swa_model, device=DEVICE)
    averaged = swa_model.module
    averaged.eval()
    return averaged, domain_head, history


# %% [markdown]
# ## 5 folds: domain gap before, fine-tuning, domain gap after, predictions
#
# Per fold: the domain gap of try 7b's C, the fine-tuning, the domain gap of the fine-tuned SWA model, then predictions for the held-out fold (TTA) and the test set (TTA, and TTA + AdaBN; the latter goes into the ensemble). Each fold model is saved as a new file.


# %%
# ------------------------------------------------------------
# fine-tune all 5 folds
# ------------------------------------------------------------
out_of_fold = np.zeros(len(labels), dtype=np.float32)
test_predictions = {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": []}
gap_before, gap_after, histories = [], [], []
start = time.time()
print(f"{FOLDS} folds x {FINETUNE_EPOCHS} epochs, SWA over epochs {FINETUNE_SWA_START + 1}-{FINETUNE_EPOCHS}, "
      f"lambda -> {LAMBDA_MAX}, pseudo-labels {'on' if USE_PSEUDO_LABELS else 'off'}")

for fold_number, fold_indices in enumerate(folds, start=1):
    print(f"\nfold {fold_number}/{FOLDS}")
    held_out_audio = all_audio[fold_indices]
    original = load_c(fold_number, fold_indices)
    gap_before.append(domain_gap(original, held_out_audio, test_audio))
    del original

    averaged, domain_head, history = finetune_fold(fold_number, fold_indices)
    gap_after.append(domain_gap(averaged, held_out_audio, test_audio))
    histories.append(history)

    torch.save({"swa_state": averaged.state_dict(), "domain_head_state": domain_head.state_dict(),
                "fold_indices": fold_indices, "pseudo_indices": pseudo_indices, "architecture": "SincNet",
                "base_model": C_FOLD_MODEL.format(fold_number),
                "settings": {"epochs": FINETUNE_EPOCHS, "swa_start": FINETUNE_SWA_START,
                             "lr": FINETUNE_LR, "lambda_max": LAMBDA_MAX, "domain_batch": DOMAIN_BATCH,
                             "pseudo_labels": USE_PSEUDO_LABELS}},
               OUTPUT_DIR / DANN_FOLD_MODEL.format(fold_number))
    out_of_fold[fold_indices] = predict_tta(averaged, held_out_audio)
    test_predictions["swa_plain"].append(predict(averaged, test_audio))
    test_predictions["swa_tta"].append(predict_tta(averaged, test_audio))
    test_predictions["swa_tta_adabn"].append(predict_tta(adapt_batchnorm(averaged, test_audio), test_audio))

    before = c_out_of_fold[fold_indices]
    print(f"fold {fold_number}: held-out accuracy (SWA, TTA) {accuracy(before, labels[fold_indices]):.4f} -> "
          f"{accuracy(out_of_fold[fold_indices], labels[fold_indices]):.4f} | domain gap AUC "
          f"{gap_before[-1]:.3f} -> {gap_after[-1]:.3f} | {time.time() - start:.0f} s")
    del averaged, domain_head
    torch.cuda.empty_cache()

test_dann = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}


# %% [markdown]
# ## Results: labelled clips, domain gap, test set
#
# * **Out of fold** (9000 labelled clips, TTA): try 7b's C against DANN-C. Expect little change, as for D; a large drop would mean λ was too strong.
# * **Domain gap**: the probe's AUC per fold, before and after (D: 0.838 → 0.716).
# * **Test set**: share predicted masked (labelled data: 51.2%), test labels where try 7b's C and DANN-C disagree.


# %%
# ------------------------------------------------------------
# DANN-C against try 7b's C
# ------------------------------------------------------------
dann_c_test = test_dann["swa_tta_adabn"]
print("member C                          OOF acc   OOF log loss   test masked (AdaBN)")
print(f"  try 7b                          {accuracy(c_out_of_fold, labels):.4f}   "
      f"{log_loss(c_out_of_fold, labels):.4f}         {np.mean(c_test >= 0.5):.3f}")
print(f"  try 23 (+ DANN fine-tuning)     {accuracy(out_of_fold, labels):.4f}   "
      f"{log_loss(out_of_fold, labels):.4f}         {np.mean(dann_c_test >= 0.5):.3f}")
print(f"\ndomain gap (probe AUC, held-out labelled clips vs test clips; 0.5 = indistinguishable)")
for fold_number, (before, after) in enumerate(zip(gap_before, gap_after), start=1):
    print(f"  fold {fold_number}: {before:.3f} -> {after:.3f}")
print(f"  mean:   {np.mean(gap_before):.3f} -> {np.mean(gap_after):.3f}")
disagree = (c_test >= 0.5) != (dann_c_test >= 0.5)
print(f"\ntry 7b's C and DANN-C disagree on {disagree.sum()} test clips "
      f"({np.sum(disagree & (dann_c_test >= 0.5))} DANN-C says mask, {np.sum(disagree & (dann_c_test < 0.5))} no mask)")


# %% [markdown]
# ## Training curves and domain gap


# %%
# ------------------------------------------------------------
# figure: domain head accuracy, held-out accuracy, domain gap
# ------------------------------------------------------------
figure, axes = plt.subplots(1, 3, figsize=(16, 4.3), constrained_layout=True)
epochs = np.arange(1, FINETUNE_EPOCHS + 1)
for fold_number, history in enumerate(histories, start=1):
    label = "per fold" if fold_number == 1 else None
    axes[0].plot(epochs, history["domain_accuracy"], color=ORANGE, alpha=0.7, label=label)
    axes[1].plot(epochs, history["held_out_accuracy"], color=BLUE, alpha=0.7, label=label)
twin = axes[0].twinx()
twin.plot(epochs, histories[0]["lambda"], color=GRAY, linestyle="--", label="lambda")
twin.set_ylabel("lambda", color=GRAY)
axes[0].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[0].set_title("Domain head: share of clips placed in the right set")
axes[0].set_ylabel("accuracy (training batches)")
axes[1].axhline(accuracy(c_out_of_fold, labels), color=GRAY, linestyle="--",
                label="try 7b's C, out of fold (SWA, TTA)")
axes[1].set_title("Held-out fold accuracy (current weights, no TTA)")
for axis in axes[:2]:
    axis.set_xlabel("fine-tuning epoch")
    axis.axvline(FINETUNE_SWA_START + 0.5, color=GRAY, linewidth=0.8)
    axis.legend(frameon=False, loc="lower left")
positions = np.arange(1, FOLDS + 1)
axes[2].bar(positions - 0.2, gap_before, width=0.4, color=GRAY, label="try 7b's C")
axes[2].bar(positions + 0.2, gap_after, width=0.4, color=GREEN, label="after DANN")
axes[2].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[2].set_ylim(0.4, 1.0)
axes[2].set_xticks(positions)
axes[2].set_xlabel("fold")
axes[2].set_ylabel("probe AUC")
axes[2].set_title("Domain gap: labelled vs test clips (0.5 = none)")
axes[2].legend(frameon=False)
for axis in axes:
    axis.grid(True, alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(DANN_PLOT, dpi=150)
plt.show()


# %% [markdown]
# ## The ensemble and the submission
#
# A, B and DANN-D as in submission 20, C replaced by DANN-C, 1/4 each, all with AdaBN. First a check that the saved members reproduce `submission20.csv` exactly; then out-of-fold and test numbers for both ensembles, and the labels that change, by direction. `submission21.csv` is written, and DANN-C's predictions are saved as `sincnet_long_dann_probabilities.npz` (same keys as DANN-D's).


# %%
# ------------------------------------------------------------
# A + B + DANN-C + DANN-D, submission21.csv
# ------------------------------------------------------------
others = {}
for name, (file, oof_key, test_key) in OTHER_MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), name
    others[name] = (saved[oof_key], saved[test_key])
other_oof = [oof for oof, _ in others.values()]
other_test = [test for _, test in others.values()]

with REFERENCE_SUBMISSION.open(encoding="utf-8") as file:
    reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
reference = np.array([reference[name] for name in test_names])
ensemble20_test = np.mean(other_test + [c_test], axis=0)
assert np.array_equal(reference, ensemble20_test >= 0.5), "saved members don't reproduce submission 20"
ensemble20_oof = np.mean(other_oof + [c_out_of_fold], axis=0)

ensemble_test = np.mean(other_test + [dann_c_test], axis=0)
ensemble_oof = np.mean(other_oof + [out_of_fold], axis=0)
submission = (ensemble_test >= 0.5).astype(int)
changed = submission != reference
print("ensemble                                OOF acc   OOF log loss   test masked")
print(f"  A + B + C + DANN-D      (submission 20)  {accuracy(ensemble20_oof, labels):.4f}   "
      f"{log_loss(ensemble20_oof, labels):.4f}         {reference.mean():.3f}")
print(f"  A + B + DANN-C + DANN-D (submission 21)  {accuracy(ensemble_oof, labels):.4f}   "
      f"{log_loss(ensemble_oof, labels):.4f}         {submission.mean():.3f}")
print(f"test labels changed vs submission 20: {changed.sum()} "
      f"({np.sum(changed & (submission == 1))} to mask, {np.sum(changed & (submission == 0))} to no mask)")

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
np.savez(DANN_PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold_swa=out_of_fold,
         **{f"test_{variant}": values for variant, values in test_dann.items()},
         pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels.numpy(),
         domain_gap_before=np.asarray(gap_before), domain_gap_after=np.asarray(gap_after),
         ensemble_test=ensemble_test)
print(f"saved {SUBMISSION_FILE.name} and {DANN_PROBABILITIES.name}")
