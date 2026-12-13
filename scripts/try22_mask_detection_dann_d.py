# Script version of mask_detection_dann_d.ipynb (try 22).
# Fine-tunes the pseudo-labelled member D (try 17) with domain-adversarial training (DANN):
# the network keeps learning mask / no mask while being pushed to make training and test
# recordings indistinguishable. Saves the result as new files (sincnet_attention_dann_*;
# the try 17 D is not touched) and writes submission20.csv: A + B + C + DANN-D, with AdaBN.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try22_mask_detection_dann_d.py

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
# # Surgical mask detection: try 22, domain-adversarial fine-tuning (DANN) of member D
#
# | submission | method | public test |
# |---|---|---|
# | 16 | members A + B + C + D, 1/4 each, AdaBN on the test audio | 0.836 |
# | 17 | as 16, D retrained with 828 pseudo-labelled test clips | **0.843** |
# | 18 | as 17, C also retrained with pseudo-labels | 0.834 |
# | 19 | as 17, decision threshold 0.53 instead of 0.5 | 0.840 |
#
# ## Why we are doing this
#
# Out of fold, the ensemble is right on **93.4%** of the labelled clips; on the public test set, on **84.3%**. The ten-point gap is not overfitting in the usual sense (the held-out folds are unseen clips too). It comes from the test set being **different audio**: other speakers, other microphones and rooms. A simple classifier separates training clips from test clips with AUC 0.96, while it can't separate the training clips from the validation clips (AUC 0.54).
#
# The models learned mask cues on the training recordings. A mask mostly damps the high frequencies; but the test recordings have their own spectral colouring, so on a test clip the network can't tell *"damped by a mask"* from *"recorded with that microphone / that voice"*. That is why the ensemble predicts 59% masks on test against 51% in the labelled data, and why the errors concentrate there.
#
# What has been tried against this so far, and what's left:
# * **AdaBN** (+0.6): re-measures the BatchNorm statistics on the test audio. It corrects the *level* of every feature channel, but not *which* features the network relies on.
# * **Pseudo-labels** (+0.7 for D): trains on confident test clips. It shows the network the test conditions, but only on clips it already gets right.
# * **A higher threshold** (submission 19, no gain): the remaining errors are not a single global bias; they sit on specific clips.
#
# ## The idea: domain-adversarial training (Ganin & Lempitsky, ICML 2015)
#
# D turns a clip into a 512-number **embedding** (the attentive statistics pooling output), and a small head turns the embedding into P(mask). DANN adds a second head that only looks at the embedding:
#
# ```
#                                        ┌─> mask head ───────────────────────> P(mask)        labelled + pseudo-labelled clips
# audio -> SincNet -> conv blocks -> pooling (embedding)
#                                        └─> gradient reversal -> domain head -> P(test clip)   training clips + test clips (no labels)
# ```
#
# * The **domain head** is trained to tell training clips from test clips. With AUC 0.96 to start from, it is good at it at first.
# * The **gradient reversal layer** is the identity going forward; going backward it multiplies the gradient by −λ. So while the domain head gets *better* at separating the two sets, the layers below it are pushed to make the embedding *useless* for that: they learn to drop whatever marks a clip as "training recording" or "test recording".
# * At the same time the **mask loss** keeps the embedding useful for mask detection.
#
# The network ends up with features that look the same on both sets, and the mask head built on them carries over from training clips to test clips. Formally (Ben-David et al., 2010): error on the test set ≤ error on the training set + a measure of how far apart the two sets are in feature space + a constant. We have pushed the first term as far as it goes (93% out of fold); the second term is the large one, and it's the one DANN shrinks.
#
# ## The advantages over what we did before
#
# * **It targets the measured cause** (the train/test difference), not a side effect of it, as the threshold did.
# * **It uses all 3000 test clips**, not only the 828 confident ones, and it needs no labels for them, so wrong pseudo-labels can't creep in. (It's the same use of unlabelled test audio as AdaBN and pseudo-labelling, so it's within the rules: no extra data, no pretrained model.)
# * **It changes what the network relies on**, deep inside it, where AdaBN only rescales feature channels.
# * **It is measurable**: a fresh domain classifier on the embeddings, before and after (below), shows directly how much of the train/test difference is left.
# * **It adds diversity** to the ensemble: DANN-D relies on different cues than A, B and C, which is what made the ensemble gains so far.
#
# ## The risks
#
# * **Useful information can be removed too**: if some real mask cue also differs between the sets, the network gives it up. The out-of-fold accuracy (labelled clips) shows this; a drop of a few tenths of a point is the expected price, a large drop means λ is too strong.
# * **Class balance**: DANN makes the *overall* feature distributions match. If the test set really has more masked speakers than the training set, matching them can push some clips to the wrong class. Submission 19 suggests the share of masks is not far off, so this should be small.
#
# ## Why fine-tuning, and what exactly is done
#
# DANN changes the training objective, so it needs gradient updates; nothing post-hoc (like AdaBN) can do it. Instead of retraining D from scratch (~12 h), each of the 5 saved fold models of the pseudo-labelled D (try 17, submission 17) is **fine-tuned** with the domain loss added, about a fifth of the cost. If it helps, a from-scratch DANN run can follow.
#
# For every fold:
# 1. load the fold's SWA model of try 17 (same folds, same 828 pseudo-labelled test clips);
# 2. train `FINETUNE_EPOCHS` epochs at the low constant learning rate of try 17's SWA phase. Every step uses one batch of 64 labelled + pseudo-labelled clips (augmentation + mixup, mask loss, as before) **and** `DOMAIN_BATCH` training clips + `DOMAIN_BATCH` test clips (augmentation, no mixup, domain loss through the gradient reversal). Both go through the network in one batch, so BatchNorm sees both sets;
# 3. λ rises smoothly from 0 to `LAMBDA_MAX` (the schedule of the DANN paper), so the new domain head learns to separate the sets first, before it starts pushing the features;
# 4. SWA: the weights of the epochs after `FINETUNE_SWA_START` are averaged, then BatchNorm statistics recomputed on the clean training clips, as in try 17;
# 5. predict the held-out fold (TTA) and the test set (TTA + AdaBN), exactly as before.
#
# **Measured:** out-of-fold accuracy before/after (labelled clips), the domain gap before/after (a fresh logistic regression on the embeddings, held-out training clips vs test clips, AUC on clips it didn't fit; 0.5 = indistinguishable), and on the test set the share predicted masked and the labels changed against submission 17.
#
# **Files:** the fine-tuned models are saved as `sincnet_attention_dann_fold_model_*.pt` and `sincnet_attention_dann_probabilities.npz`; try 17's D (`sincnet_attention_pseudo_*`) is only read. **Submission:** `submission20.csv` = A + B + C + DANN-D, 1/4 each, with AdaBN, so it differs from submission 17 only in D.
#
# Runtime: about 2¼ hours on the GTX 1650 (about 50 s per epoch, 30 epochs, 5 folds).


# %%
"""Try 22: DANN fine-tuning of member D (pseudo-labelled SincNet + attention); A + B + C + DANN-D."""

import copy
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
D_SCRIPT = "try17_mask_detection_pseudo_labels_d.py"      # D's model, augmentation, TTA, AdaBN

# input: try 17's D (read only)
PSEUDO_D_FOLD_MODEL = "sincnet_attention_pseudo_fold_model_{}.pt"
PSEUDO_D_PROBABILITIES = OUTPUT_DIR / "sincnet_attention_pseudo_probabilities.npz"
# output: new files only
DANN_FOLD_MODEL = "sincnet_attention_dann_fold_model_{}.pt"
DANN_PROBABILITIES = OUTPUT_DIR / "sincnet_attention_dann_probabilities.npz"
DANN_PLOT = OUTPUT_DIR / "sincnet_attention_dann_training.png"
SUBMISSION_FILE = ROOT_DIR / "submission20.csv"         # A + B + C + DANN-D, with AdaBN
REFERENCE_SUBMISSION = ROOT_DIR / "submission17.csv"    # A + B + C + pseudo D, with AdaBN, 0.843

# the other members, unchanged: (file, out-of-fold key (None: try 7b layout), AdaBN test key)
OTHER_MEMBERS = {
    "A. CNN (try 8)": ("cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "B. CNN + transformer (try 9)": ("transformer_swa_probabilities.npz", "out_of_fold_swa",
                                     "test_swa_tta_adabn"),
    "C. SincNet (try 7b)": ("sincnet_long_probabilities.npz", None, "sincnet_test_swa_tta_adabn"),
}

FOLDS = 5
FINETUNE_EPOCHS = 30         # passes over a fold's labelled + pseudo-labelled training clips
FINETUNE_SWA_START = 15      # weights of epochs 16-30 are averaged
FINETUNE_LR = 2e-4           # constant; try 17's learning rate during its SWA phase
DOMAIN_HEAD_LR = 1e-3        # the new domain head starts from scratch
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of the ramp
LAMBDA_GAMMA = 10.0          # ramp shape: lambda = LAMBDA_MAX * (2 / (1 + exp(-10 p)) - 1)
DOMAIN_BATCH = 16            # training clips and test clips per step, each (the batch is 64 + 2 * 16).
                             # 32 each (128 clips per step) crosses the 4 GB GPU's memory limit: 8x slower
PROBE_STEPS = 400            # logistic-regression probe of the domain gap
SEED = 42

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# ## Member D's own code
#
# To fine-tune exactly the model try 17 trained, with the same augmentation, mixup, test-time augmentation and AdaBN, the definition cells of the try 17 script (everything before its "Load audio" cell) are run here in their own namespace, and the pieces needed are taken from it.


# %%
# ------------------------------------------------------------
# load try 17's definitions
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


d = load_definitions(D_SCRIPT)
SincNet, augment_batch, mixup = d["SincNet"], d["augment_batch"], d["mixup"]
predict, predict_tta, adapt_batchnorm = d["predict"], d["predict_tta"], d["adapt_batchnorm"]
evaluate, make_loss_function, make_folds = d["evaluate"], d["make_loss_function"], d["make_folds"]
BATCH_SIZE, GRAD_CLIP, WEIGHT_DECAY, DEVICE = d["BATCH_SIZE"], d["GRAD_CLIP"], d["WEIGHT_DECAY"], d["DEVICE"]
print(f"device {DEVICE}, batch {BATCH_SIZE} labelled + {2 * DOMAIN_BATCH} domain clips, "
      f"TTA views {d['TTA_VIEWS']}")


# %% [markdown]
# ## Load the audio and the pseudo-labels
#
# Labelled clips in the order train.txt, then validation.txt (as every saved out-of-fold array), loudness-normalised waveforms as in try 17. The 828 pseudo-labelled test clips are read from try 17's saved results, so the fine-tuning trains on exactly the clips D was trained on.


# %%
# ------------------------------------------------------------
# waveforms, folds, pseudo-labels
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
start = time.time()
train_names, train_labels = d["read_manifest"](d["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = d["read_manifest"](d["VALIDATION_LABELS"], has_labels=True)
test_names, _ = d["read_manifest"](d["TEST_NAMES"], has_labels=False)


def load_waveforms(directory, names):
    audio = np.stack([d["load_audio"](directory / name) for name in names])
    return d["normalize_loudness"](torch.from_numpy(audio))


all_audio = torch.cat((load_waveforms(d["TRAIN_DIR"], train_names),
                       load_waveforms(d["VALIDATION_DIR"], validation_names)))
test_audio = load_waveforms(d["TEST_DIR"], test_names)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
labels = all_labels.numpy()
folds = make_folds(labels)

pseudo_d = np.load(PSEUDO_D_PROBABILITIES)
assert np.array_equal(pseudo_d["labels"], labels) and list(pseudo_d["names"]) == list(test_names)
pseudo_indices = pseudo_d["pseudo_indices"]
pseudo_audio = test_audio[pseudo_indices]
pseudo_labels = torch.from_numpy(pseudo_d["pseudo_labels"]).float()
print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)}, "
      f"pseudo-labelled {len(pseudo_indices)} ({int(pseudo_labels.sum())} mask) | {time.time() - start:.0f} s")


# %% [markdown]
# ## Gradient reversal, domain head, embedding
#
# * `GradientReversal`: identity forward, gradient × (−λ) backward.
# * `DomainHead`: a small network from the 512-number embedding to one logit, P(test clip).
# * `embed`: D's forward pass up to the attentive pooling. `model.head(embed(model, x))` is exactly `model(x)` (checked below).
#
# **The domain-gap probe.** The domain head itself is a poor judge of the gap, because it is trained against the network. So the gap is measured separately, before and after fine-tuning, with a fresh logistic regression on the frozen embeddings: half the fold's held-out clips and half the test clips to fit, the other halves to score (AUC). 1.0 = the sets are perfectly separable, 0.5 = indistinguishable.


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
    """D's forward pass up to the attentive statistics pooling: (batch, 512)."""
    if audio.dim() == 2:
        audio = audio.unsqueeze(1)
    pooled, _ = model.pooling(model.blocks(model.after_sinc(model.sinc(audio))))
    return pooled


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


def load_pseudo_d(fold_number, fold_indices):
    checkpoint = torch.load(OUTPUT_DIR / PSEUDO_D_FOLD_MODEL.format(fold_number), map_location="cpu",
                            weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), "folds differ from try 17"
    assert np.array_equal(checkpoint["pseudo_indices"], pseudo_indices), "pseudo-labels differ"
    model = SincNet().to(DEVICE)
    model.load_state_dict(checkpoint["swa_state"])
    return model


# embed + head must reproduce the model's own forward pass
check_model = load_pseudo_d(1, folds[0]).eval()
with torch.no_grad():
    check_audio = all_audio[:8].to(DEVICE)
    assert torch.allclose(check_model.head(embed(check_model, check_audio)).squeeze(1),
                          check_model(check_audio), atol=1e-5)
del check_model
print("embed + head == forward: ok")


# %% [markdown]
# ## Fine-tuning one fold
#
# Each step: augmentation + mixup on the labelled batch (mask loss with the class weight of try 17), augmentation on `DOMAIN_BATCH` training clips of this fold + `DOMAIN_BATCH` test clips (domain loss). One forward pass for all of them, one backward pass for the sum of both losses; the gradient reversal turns the domain loss's push on the network around. The domain clips' training half comes from the fold's labelled training clips only (never its held-out clips), so the held-out fold stays untouched.
#
# Logged per epoch: λ, the two losses, how often the domain head is right (≈ 50% means it can no longer tell the sets apart), and the held-out fold's accuracy (current weights, no TTA; the final numbers below use the SWA weights with TTA).


# %%
# ------------------------------------------------------------
# DANN fine-tuning of one fold model
# ------------------------------------------------------------
def make_finetune_optimizers(model, domain_head):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():   # as try 17: no decay on biases, norms, sinc cutoffs
        (no_decay if parameter.ndim <= 1 or name.startswith("sinc.") else decay).append(parameter)
    model_optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                                         {"params": no_decay, "weight_decay": 0.0}], lr=FINETUNE_LR)
    head_optimizer = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return model_optimizer, head_optimizer


def finetune_fold(fold_number, fold_indices):
    torch.manual_seed(SEED + fold_number)
    generator = torch.Generator().manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(np.arange(len(labels)), fold_indices)
    source_audio = all_audio[training_indices]                       # domain 0: training recordings
    training_audio = torch.cat((source_audio, pseudo_audio))
    training_labels = torch.cat((all_labels[training_indices], pseudo_labels))
    loss_function = make_loss_function(training_labels)
    training_loader = DataLoader(TensorDataset(training_audio, training_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    fold_loader = DataLoader(TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = load_pseudo_d(fold_number, fold_indices)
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

    # SWA model: averaged weights, BatchNorm statistics on the clean training clips (as try 17)
    update_bn(DataLoader(TensorDataset(training_audio), batch_size=BATCH_SIZE, shuffle=False),
              swa_model, device=DEVICE)
    averaged = swa_model.module
    averaged.eval()
    return averaged, domain_head, history


# %% [markdown]
# ## 5 folds: domain gap before, fine-tuning, domain gap after, predictions
#
# Per fold: the domain gap of try 17's D, the fine-tuning, the domain gap of the fine-tuned SWA model, then predictions for the held-out fold (TTA) and the test set (TTA, and TTA + AdaBN; the latter goes into the ensemble). Each fold model is saved as a new file.


# %%
# ------------------------------------------------------------
# fine-tune all 5 folds
# ------------------------------------------------------------
out_of_fold = np.zeros(len(labels), dtype=np.float32)
test_predictions = {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": []}
gap_before, gap_after, histories = [], [], []
start = time.time()
print(f"{FOLDS} folds x {FINETUNE_EPOCHS} epochs, SWA over epochs {FINETUNE_SWA_START + 1}-{FINETUNE_EPOCHS}, "
      f"lambda -> {LAMBDA_MAX}")

for fold_number, fold_indices in enumerate(folds, start=1):
    print(f"\nfold {fold_number}/{FOLDS}")
    held_out_audio = all_audio[fold_indices]
    original = load_pseudo_d(fold_number, fold_indices)
    gap_before.append(domain_gap(original, held_out_audio, test_audio))
    del original

    averaged, domain_head, history = finetune_fold(fold_number, fold_indices)
    gap_after.append(domain_gap(averaged, held_out_audio, test_audio))
    histories.append(history)

    torch.save({"swa_state": averaged.state_dict(), "domain_head_state": domain_head.state_dict(),
                "fold_indices": fold_indices, "pseudo_indices": pseudo_indices, "architecture": "SincNet",
                "base_model": PSEUDO_D_FOLD_MODEL.format(fold_number),
                "settings": {"epochs": FINETUNE_EPOCHS, "swa_start": FINETUNE_SWA_START,
                             "lr": FINETUNE_LR, "lambda_max": LAMBDA_MAX, "domain_batch": DOMAIN_BATCH}},
               OUTPUT_DIR / DANN_FOLD_MODEL.format(fold_number))
    out_of_fold[fold_indices] = predict_tta(averaged, held_out_audio)
    test_predictions["swa_plain"].append(predict(averaged, test_audio))
    test_predictions["swa_tta"].append(predict_tta(averaged, test_audio))
    test_predictions["swa_tta_adabn"].append(predict_tta(adapt_batchnorm(averaged, test_audio), test_audio))

    before = pseudo_d["out_of_fold_swa"][fold_indices]
    print(f"fold {fold_number}: held-out accuracy (SWA, TTA) {accuracy(before, labels[fold_indices]):.4f} -> "
          f"{accuracy(out_of_fold[fold_indices], labels[fold_indices]):.4f} | domain gap AUC "
          f"{gap_before[-1]:.3f} -> {gap_after[-1]:.3f} | {time.time() - start:.0f} s")
    del averaged, domain_head
    torch.cuda.empty_cache()

test_dann = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}


# %% [markdown]
# ## Results: labelled clips, domain gap, test set
#
# * **Out of fold** (9000 labelled clips, TTA): try 17's D against DANN-D. Expect a small drop at most; a large one means λ was too strong.
# * **Domain gap**: the probe's AUC per fold, before and after. This is the number DANN is meant to move; if it barely moves, `LAMBDA_MAX` can be raised (e.g. 1.0).
# * **Test set**: share predicted masked (labelled data: 51.2%), test labels where try 17's D and DANN-D disagree.


# %%
# ------------------------------------------------------------
# DANN-D against try 17's D
# ------------------------------------------------------------
pseudo_d_test = pseudo_d["test_swa_tta_adabn"]
dann_d_test = test_dann["swa_tta_adabn"]
print("member D                          OOF acc   OOF log loss   test masked (AdaBN)")
print(f"  try 17 (pseudo-labels)          {accuracy(pseudo_d['out_of_fold_swa'], labels):.4f}   "
      f"{log_loss(pseudo_d['out_of_fold_swa'], labels):.4f}         {np.mean(pseudo_d_test >= 0.5):.3f}")
print(f"  try 22 (+ DANN fine-tuning)     {accuracy(out_of_fold, labels):.4f}   "
      f"{log_loss(out_of_fold, labels):.4f}         {np.mean(dann_d_test >= 0.5):.3f}")
print(f"\ndomain gap (probe AUC, held-out training clips vs test clips; 0.5 = indistinguishable)")
for fold_number, (before, after) in enumerate(zip(gap_before, gap_after), start=1):
    print(f"  fold {fold_number}: {before:.3f} -> {after:.3f}")
print(f"  mean:   {np.mean(gap_before):.3f} -> {np.mean(gap_after):.3f}")
disagree = (pseudo_d_test >= 0.5) != (dann_d_test >= 0.5)
print(f"\ntry 17's D and DANN-D disagree on {disagree.sum()} test clips "
      f"({np.sum(disagree & (dann_d_test >= 0.5))} DANN-D says mask, {np.sum(disagree & (dann_d_test < 0.5))} no mask)")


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
axes[1].axhline(accuracy(pseudo_d["out_of_fold_swa"], labels), color=GRAY, linestyle="--",
                label="try 17's D, out of fold (SWA, TTA)")
axes[1].set_title("Held-out fold accuracy (current weights, no TTA)")
for axis in axes[:2]:
    axis.set_xlabel("fine-tuning epoch")
    axis.axvline(FINETUNE_SWA_START + 0.5, color=GRAY, linewidth=0.8)
    axis.legend(frameon=False, loc="lower left")
positions = np.arange(1, FOLDS + 1)
axes[2].bar(positions - 0.2, gap_before, width=0.4, color=GRAY, label="try 17's D")
axes[2].bar(positions + 0.2, gap_after, width=0.4, color=GREEN, label="after DANN")
axes[2].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[2].set_ylim(0.4, 1.0)
axes[2].set_xticks(positions)
axes[2].set_xlabel("fold")
axes[2].set_ylabel("probe AUC")
axes[2].set_title("Domain gap: training vs test clips (0.5 = none)")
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
# A, B and C as in submission 17 (C is the original try 7b; the pseudo-labelled C of submission 18 did worse), D replaced by DANN-D, 1/4 each, all with AdaBN. First a check that the saved members reproduce `submission17.csv` exactly; then out-of-fold and test numbers for both ensembles, and the labels that change, by direction. `submission20.csv` is written, and DANN-D's predictions are saved as `sincnet_attention_dann_probabilities.npz` (same keys as the other members).


# %%
# ------------------------------------------------------------
# A + B + C + DANN-D, submission20.csv
# ------------------------------------------------------------
others = {}
for name, (file, oof_key, test_key) in OTHER_MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), name
    others[name] = (saved[oof_key] if oof_key else saved["out_of_fold"][2], saved[test_key])
other_oof = [oof for oof, _ in others.values()]
other_test = [test for _, test in others.values()]

with REFERENCE_SUBMISSION.open(encoding="utf-8") as file:
    reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
reference = np.array([reference[name] for name in test_names])
ensemble17_test = np.mean(other_test + [pseudo_d_test], axis=0)
assert np.array_equal(reference, ensemble17_test >= 0.5), "saved members don't reproduce submission 17"
ensemble17_oof = np.mean(other_oof + [pseudo_d["out_of_fold_swa"]], axis=0)

ensemble_test = np.mean(other_test + [dann_d_test], axis=0)
ensemble_oof = np.mean(other_oof + [out_of_fold], axis=0)
submission = (ensemble_test >= 0.5).astype(int)
changed = submission != reference
print("ensemble                               OOF acc   OOF log loss   test masked")
print(f"  A + B + C + try 17 D (submission 17)  {accuracy(ensemble17_oof, labels):.4f}   "
      f"{log_loss(ensemble17_oof, labels):.4f}         {reference.mean():.3f}")
print(f"  A + B + C + DANN-D   (submission 20)  {accuracy(ensemble_oof, labels):.4f}   "
      f"{log_loss(ensemble_oof, labels):.4f}         {submission.mean():.3f}")
print(f"test labels changed vs submission 17: {changed.sum()} "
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
