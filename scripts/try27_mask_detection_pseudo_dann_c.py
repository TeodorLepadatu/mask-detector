# Script version of mask_detection_pseudo_dann_c.ipynb (try 27).
# Fine-tunes member C (try 7b's SincNet) with pseudo-labelled test clips AND domain-adversarial
# training (DANN) together, as tries 25 and 26 did for B and A. The pseudo-labels are the same as
# try 26's: recomputed from submission 24's ensemble. Saves the result as new files
# (sincnet_long_pseudo_dann_*; no existing member is touched) and writes submission26.csv:
# A (pseudo-DANN-A if try 26 has run) + pseudo-DANN-B + pseudo-DANN-C + DANN-D, with AdaBN.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try27_mask_detection_pseudo_dann_c.py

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
# # Surgical mask detection: try 27, pseudo-labels + DANN fine-tuning of member C
#
# | submission | method | public test |
# |---|---|---|
# | 17 | members A + B + C + D with AdaBN, D retrained with 828 pseudo-labelled test clips | 0.843 |
# | 18 | as 17, C retrained with the same 828 pseudo-labels (try 18) | 0.834 |
# | 21 | as 17, D and C fine-tuned with DANN | 0.852 |
# | 24 | as 21, B fine-tuned with 938 pseudo-labels + DANN | **0.853** |
# | 25 | as 24, A fine-tuned with 1088 pseudo-labels + DANN (try 26) | ? |
#
# ## Why we are doing this
#
# B gained from getting pseudo-labels and DANN in one fine-tuning run (try 25): compared with DANN alone it kept its accuracy on the labelled clips, its train/test gap shrank further, and the public score rose from 0.850 to 0.853. Try 26 does the same for A. After that, C is the only member with DANN but without pseudo-labels, so this notebook gives it the same treatment. D already has both (retrained with pseudo-labels in try 17, DANN in try 22).
#
# **Why not start from try 18's pseudo-C?** C was already retrained once with pseudo-labels (try 18: the 828 clips from submission 16). On the labelled clips that version was the better one (out of fold 0.910 against 0.900), but in the ensemble it cost almost a point on the public test (submission 17 → 18: 0.843 → 0.834). Starting from the original C, as DANN-C did (the step that gave the biggest gain so far, 0.844 → 0.852), keeps everything comparable with tries 25 and 26: one fine-tuning run from the original member, with the current pseudo-labels and DANN together. `BASE = "pseudo"` starts from try 18's pseudo-C instead, which repeats D's path (retrain with pseudo-labels, then DANN).
#
# ## The pseudo-labels: the same as try 26
#
# Test clips with submission 24's ensemble probability **≥ 0.85** are labelled *mask*, **≤ 0.15** *no mask*, and the same number is kept from each class (the most confident ones):
#
# | ensemble | confident (mask / no mask) | kept, balanced | used for |
# |---|---|---|---|
# | submission 16 | 642 / 414 | 828 | D (try 17), C (try 18) |
# | submission 21 | 738 / 469 | 938 | B (try 25) |
# | **submission 24** | 752 / 544 | **1088** | A (try 26), **C (this notebook)** |
#
# On labelled clips (out of fold), this ensemble is right on 99.4% of those it is this sure about. The ensemble contains DANN-C, so C partly learns from a version of itself, but only on clips the whole ensemble is very sure about (A did the same with the original A in it).
#
# ## What is done
#
# Exactly try 23's DANN fine-tuning, plus the pseudo-labelled clips in the mask loss, per fold:
# 1. load the fold's SWA model of **C: the original** (try 7b) by default, `BASE = "original"`. Then pseudo-DANN-C differs from DANN-C (submission 21) only by the pseudo-labels.
# 2. 30 epochs at C's SWA learning rate (2e-4). Every step: 64 clips from the fold's 7200 labelled training clips **+ the 1088 pseudo-labelled test clips** (augmentation + mixup, mask loss) and 16 labelled + 16 test clips (augmentation, domain loss through the gradient reversal), in one forward pass of 96 waveforms (fits the 4 GB GPU for the SincNet, as in try 23);
# 3. λ rises from 0 to 0.5; epochs 16–30 are averaged (SWA); BatchNorm statistics recomputed on the clean training clips (labelled + pseudo-labelled);
# 4. held-out fold (TTA) and test set (TTA + AdaBN) predictions; domain gap before and after.
#
# The held-out folds contain only labelled clips, so the out-of-fold accuracy stays comparable with C's other versions (original 0.900, DANN-C 0.901, pseudo-C 0.910).
#
# **Files:** `sincnet_long_pseudo_dann_fold_model_*.pt` and `sincnet_long_pseudo_dann_probabilities.npz`; nothing existing is overwritten. **Submission:** `submission26.csv` = A + pseudo-DANN-B + **pseudo-DANN-C** + DANN-D, 1/4 each, with AdaBN. A is pseudo-DANN-A if try 26 has been run (its probabilities file exists), otherwise the original A; the notebook prints which. Compared with the same ensemble using DANN-C, which is submission 25 (with pseudo-DANN-A) or submission 24 (with the original A), checked against its CSV.
#
# Runtime: about 2½ hours on the GTX 1650 (about 60 s per epoch, 30 epochs, 5 folds).


# %%
"""Try 27: member C fine-tuned with pseudo-labels (from submission 24's ensemble) + DANN; submission26.csv."""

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
BASE = "original"            # C to start from: "original" (try 7b), "pseudo" (try 18) or "dann" (try 23)

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
C_SCRIPT = "try07b_mask_detection_sincnet_cv_long.py"     # C's model, augmentation, TTA, AdaBN

# input (read only)
BASE_FOLD_MODEL = {"original": "sincnet_long_fold_model_{}.pt",
                   "pseudo": "sincnet_long_pseudo_fold_model_{}.pt",
                   "dann": "sincnet_long_dann_fold_model_{}.pt"}[BASE]
# output: new files only
NEW_FOLD_MODEL = "sincnet_long_pseudo_dann_fold_model_{}.pt"
NEW_PROBABILITIES = OUTPUT_DIR / "sincnet_long_pseudo_dann_probabilities.npz"
NEW_PLOT = OUTPUT_DIR / "sincnet_long_pseudo_dann_training.png"
SUBMISSION_FILE = ROOT_DIR / "submission26.csv"          # A + pseudo-DANN-B + pseudo-DANN-C + DANN-D
PSEUDO_SOURCE_SUBMISSION = ROOT_DIR / "submission24.csv" # its ensemble gives the pseudo-labels (0.853)

# member versions: (name, file, out-of-fold key, AdaBN test key); try 7b's file has its own layout
MEMBER_FILES = {
    "A": ("A. CNN (try 8)", "cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "A-PSEUDO-DANN": ("A, pseudo-labels + DANN (try 26)", "cnn_swa_pseudo_dann_probabilities.npz",
                      "out_of_fold_swa", "test_swa_tta_adabn"),
    "B-PSEUDO-DANN": ("B, pseudo-labels + DANN (try 25)", "transformer_swa_pseudo_dann_probabilities.npz",
                      "out_of_fold_swa", "test_swa_tta_adabn"),
    "C": ("C. SincNet (try 7b)", "sincnet_long_probabilities.npz", "out_of_fold[2]",
          "sincnet_test_swa_tta_adabn"),
    "C-PSEUDO": ("C, pseudo-labels (try 18)", "sincnet_long_pseudo_probabilities.npz", "out_of_fold_swa",
                 "test_swa_tta_adabn"),
    "C-DANN": ("C with DANN (try 23)", "sincnet_long_dann_probabilities.npz", "out_of_fold_swa",
               "test_swa_tta_adabn"),
    "D-DANN": ("D, pseudo-labels + DANN (try 22)", "sincnet_attention_dann_probabilities.npz",
               "out_of_fold_swa", "test_swa_tta_adabn"),
}
PSEUDO_SOURCE = ["A", "B-PSEUDO-DANN", "C-DANN", "D-DANN"]   # = submission 24
PSEUDO_THRESHOLD = 0.85      # keep test clips with ensemble P(mask) >= 0.85 or <= 0.15
PSEUDO_BALANCE = True        # same number of mask and no-mask clips (the most confident ones)

FOLDS = 5
FINETUNE_EPOCHS = 30         # passes over a fold's training clips (labelled + pseudo-labelled)
FINETUNE_SWA_START = 15      # weights of epochs 16-30 are averaged
FINETUNE_LR = 2e-4           # constant; try 7b's learning rate during its SWA phase
DOMAIN_HEAD_LR = 1e-3        # the new domain head starts from scratch
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of the ramp (as tries 22-26)
LAMBDA_GAMMA = 10.0          # ramp shape: lambda = LAMBDA_MAX * (2 / (1 + exp(-10 p)) - 1)
DOMAIN_BATCH = 16            # labelled clips and test clips per step, each (the batch is 64 + 2 * 16).
                             # 32 each (128 clips per step) crosses the 4 GB GPU's memory limit: 8x slower
PROBE_STEPS = 400            # logistic-regression probe of the domain gap
SEED = 42

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# ## Member C's own code
#
# The definition cells of try 7b (everything before its "Load audio" cell) are run in their own namespace: C's model class, augmentation, mixup, TTA and AdaBN, and its own weight decay and gradient clipping.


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
print(f"C: SincNet, weight decay {WEIGHT_DECAY}, gradient clip {GRAD_CLIP}, learning rate {FINETUNE_LR}; "
      f"base: {BASE} ({BASE_FOLD_MODEL}); device {DEVICE}, batch {BATCH_SIZE} + {2 * DOMAIN_BATCH} domain clips")


# %% [markdown]
# ## Load the audio
#
# Labelled clips in the order train.txt, then validation.txt (as every saved out-of-fold array), loudness-normalised waveforms as in try 7b, and the 3000 test clips.


# %%
# ------------------------------------------------------------
# waveforms and folds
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
print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)} | {time.time() - start:.0f} s")


# %% [markdown]
# ## Pseudo-labels from submission 24's ensemble
#
# The saved predictions of A, pseudo-DANN-B, DANN-C and DANN-D (with AdaBN) are averaged; their labels must reproduce `submission24.csv` exactly. Then the confident clips are picked and balanced, as in tries 17, 25 and 26. Printed: how many there are (1088 expected, the same as try 26), how they compare with the 828 clips of try 18's pseudo-C, and how often the same ensemble is right on *labelled* clips (out of fold) at the same confidence.


# %%
# ------------------------------------------------------------
# member predictions; pseudo-labelled test clips
# ------------------------------------------------------------
def load_member(key):
    _, file, oof_key, test_key = MEMBER_FILES[key]
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), key
    oof = saved["out_of_fold"][2] if oof_key == "out_of_fold[2]" else saved[oof_key]
    return oof, saved[test_key]


def read_submission(path):
    with path.open(encoding="utf-8") as file:
        rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    return np.array([rows[name] for name in test_names])


members = {key: load_member(key) for key in MEMBER_FILES if (OUTPUT_DIR / MEMBER_FILES[key][1]).exists()}
source_oof = np.mean([members[key][0] for key in PSEUDO_SOURCE], axis=0)
source_test = np.mean([members[key][1] for key in PSEUDO_SOURCE], axis=0)
assert np.array_equal(read_submission(PSEUDO_SOURCE_SUBMISSION), source_test >= 0.5), \
    "saved members don't reproduce submission 24"

low = 1 - PSEUDO_THRESHOLD
confident_mask = np.flatnonzero(source_test >= PSEUDO_THRESHOLD)
confident_no_mask = np.flatnonzero(source_test <= low)
print(f"confident test clips (P >= {PSEUDO_THRESHOLD} or <= {low:.2f}): "
      f"{len(confident_mask)} mask, {len(confident_no_mask)} no mask")
if PSEUDO_BALANCE:   # keep the most confident clips of each class, as many as the smaller class
    count = min(len(confident_mask), len(confident_no_mask))
    confident_mask = confident_mask[np.argsort(-source_test[confident_mask])[:count]]
    confident_no_mask = confident_no_mask[np.argsort(source_test[confident_no_mask])[:count]]
pseudo_indices = np.concatenate((confident_mask, confident_no_mask))
pseudo_audio = test_audio[pseudo_indices]
pseudo_labels = torch.cat((torch.ones(len(confident_mask)), torch.zeros(len(confident_no_mask))))

old = np.load(OUTPUT_DIR / "sincnet_long_pseudo_probabilities.npz")
old_labels = dict(zip(old["pseudo_indices"].tolist(), old["pseudo_labels"].tolist()))
shared = [index for index in pseudo_indices.tolist() if index in old_labels]
flips = sum(int(source_test[index] >= 0.5) != old_labels[index] for index in shared)
sure = (source_oof >= PSEUDO_THRESHOLD) | (source_oof <= low)
print(f"pseudo-labelled clips used: {len(confident_mask)} mask + {len(confident_no_mask)} no mask = "
      f"{len(pseudo_indices)}; {len(shared)} of them also among try 18's {len(old_labels)}, "
      f"{len(pseudo_indices) - len(shared)} new, {flips} with a different label")
print(f"labelled clips at the same confidence (out of fold): {sure.mean():.0%} of them, "
      f"ensemble accuracy {np.mean((source_oof[sure] >= 0.5) == labels[sure]):.4f}")


# %% [markdown]
# ## Gradient reversal, domain head, embedding
#
# As in try 23: `GradientReversal` (identity forward, gradient × (−λ) backward), `DomainHead` (C's 512-number embedding → P(test clip)), and `embed`, C's forward pass up to its pooling (mean and standard deviation over time of the 256 channels); `model.head(embed(model, x))` is exactly `model(x)` (checked below). The **domain-gap probe** is a fresh logistic regression on the frozen embeddings, held-out labelled clips vs test clips, AUC on halves it didn't fit (0.5 = indistinguishable).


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


def load_base(fold_number, fold_indices):
    """C's saved fold model (original, pseudo or DANN, per BASE)."""
    checkpoint = torch.load(OUTPUT_DIR / BASE_FOLD_MODEL.format(fold_number), map_location="cpu",
                            weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), "folds differ"
    model = SincNet().to(DEVICE)
    model.load_state_dict(checkpoint["swa_state"])
    return model


# embed + head must reproduce the model's own forward pass
check_model = load_base(1, folds[0]).eval()
with torch.no_grad():
    check_audio = all_audio[:8].to(DEVICE)
    assert torch.allclose(check_model.head(embed(check_model, check_audio)).squeeze(1),
                          check_model(check_audio), atol=1e-5)
del check_model
print("embed + head == forward: ok")


# %% [markdown]
# ## Fine-tuning one fold
#
# Each step: augmentation + mixup on a batch of the fold's labelled training clips **and the pseudo-labelled test clips** (as try 7b: augment first, then mix; mask loss with the class weight from both), augmentation on 16 labelled clips of this fold's training part + 16 test clips (domain loss). One forward pass for all 96 waveforms, one backward pass for the sum of both losses, as in try 23. The domain loss's "labelled" side uses labelled clips only, its "test" side all 3000 test clips. The held-out fold is never used for training.
#
# Logged per epoch: λ, the two losses, how often the domain head is right (≈ 50% = it can no longer tell the sets apart), and the held-out fold's accuracy (current weights, no TTA).


# %%
# ------------------------------------------------------------
# pseudo-labels + DANN fine-tuning of one fold model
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
    training_audio = torch.cat((source_audio, pseudo_audio))         # mask loss: + pseudo-labelled
    training_labels = torch.cat((all_labels[training_indices], pseudo_labels))
    loss_function = make_loss_function(training_labels)
    training_loader = DataLoader(TensorDataset(training_audio, training_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    fold_loader = DataLoader(TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = load_base(fold_number, fold_indices)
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
            audio, targets = mixup(augment_batch(audio.to(DEVICE)), targets.to(DEVICE))   # as try 7b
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
# Per fold: the domain gap of the base model, the fine-tuning, the domain gap of the fine-tuned SWA model, then predictions for the held-out fold (TTA) and the test set (TTA, and TTA + AdaBN; the latter goes into the ensemble). Each fold model is saved as a new file.


# %%
# ------------------------------------------------------------
# fine-tune all 5 folds
# ------------------------------------------------------------
out_of_fold = np.zeros(len(labels), dtype=np.float32)
test_predictions = {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": []}
gap_before, gap_after, histories = [], [], []
start = time.time()
print(f"C ({BASE}): {FOLDS} folds x {FINETUNE_EPOCHS} epochs, SWA over epochs {FINETUNE_SWA_START + 1}-"
      f"{FINETUNE_EPOCHS}, lambda -> {LAMBDA_MAX}, {len(pseudo_indices)} pseudo-labelled clips")

for fold_number, fold_indices in enumerate(folds, start=1):
    print(f"\nfold {fold_number}/{FOLDS}")
    held_out_audio = all_audio[fold_indices]
    base_model = load_base(fold_number, fold_indices)
    gap_before.append(domain_gap(base_model, held_out_audio, test_audio))
    del base_model

    averaged, domain_head, history = finetune_fold(fold_number, fold_indices)
    gap_after.append(domain_gap(averaged, held_out_audio, test_audio))
    histories.append(history)

    torch.save({"swa_state": averaged.state_dict(), "domain_head_state": domain_head.state_dict(),
                "fold_indices": fold_indices, "architecture": "SincNet",
                "base_model": BASE_FOLD_MODEL.format(fold_number),
                "pseudo_indices": pseudo_indices, "pseudo_threshold": PSEUDO_THRESHOLD,
                "settings": {"epochs": FINETUNE_EPOCHS, "swa_start": FINETUNE_SWA_START,
                             "lr": FINETUNE_LR, "lambda_max": LAMBDA_MAX, "domain_batch": DOMAIN_BATCH}},
               OUTPUT_DIR / NEW_FOLD_MODEL.format(fold_number))
    out_of_fold[fold_indices] = predict_tta(averaged, held_out_audio)
    test_predictions["swa_plain"].append(predict(averaged, test_audio))
    test_predictions["swa_tta"].append(predict_tta(averaged, test_audio))
    test_predictions["swa_tta_adabn"].append(predict_tta(adapt_batchnorm(averaged, test_audio), test_audio))

    fold_labels = labels[fold_indices]
    print(f"fold {fold_number}: held-out accuracy (SWA, TTA): original C "
          f"{accuracy(members['C'][0][fold_indices], fold_labels):.4f}, DANN-C "
          f"{accuracy(members['C-DANN'][0][fold_indices], fold_labels):.4f}, pseudo-C "
          f"{accuracy(members['C-PSEUDO'][0][fold_indices], fold_labels):.4f}, new "
          f"{accuracy(out_of_fold[fold_indices], fold_labels):.4f} | domain gap AUC "
          f"{gap_before[-1]:.3f} -> {gap_after[-1]:.3f} | {time.time() - start:.0f} s")
    del averaged, domain_head
    torch.cuda.empty_cache()

test_new = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}


# %% [markdown]
# ## Results: the four versions of C
#
# * **Out of fold** (9000 labelled clips, TTA): original C, DANN-C, try 18's pseudo-C and the new pseudo-DANN-C.
# * **Domain gap** of the base model and of the new one, per fold (DANN-C: 0.852 → 0.720).
# * **Test set**: share predicted masked (labelled data: 51.2%), and how many test clips each version disagrees with the original on. Disagreements on the pseudo-labelled clips are counted separately (there, the new C was trained on the ensemble's own label).


# %%
# ------------------------------------------------------------
# original C, DANN-C, pseudo-C, pseudo-DANN-C
# ------------------------------------------------------------
new_test = test_new["swa_tta_adabn"]
versions = {"original C (try 7b)": members["C"], "DANN-C (try 23)": members["C-DANN"],
            "pseudo-C (try 18)": members["C-PSEUDO"], "pseudo-DANN-C (this notebook)": (out_of_fold, new_test)}
pseudo = np.zeros(len(test_names), dtype=bool)
pseudo[pseudo_indices] = True
original_test = members["C"][1]
print("member C                          OOF acc   OOF log loss   test masked   test labels vs original (pseudo / other)")
for name, (oof, test) in versions.items():
    differ = (test >= 0.5) != (original_test >= 0.5)
    print(f"  {name:<31} {accuracy(oof, labels):.4f}   {log_loss(oof, labels):.4f}         "
          f"{np.mean(test >= 0.5):.3f}         {differ.sum()} ({np.sum(differ & pseudo)} / {np.sum(differ & ~pseudo)})")
print(f"\ndomain gap (probe AUC, held-out labelled clips vs test clips; 0.5 = indistinguishable)")
for fold_number, (before, after) in enumerate(zip(gap_before, gap_after), start=1):
    print(f"  fold {fold_number}: {before:.3f} ({BASE}) -> {after:.3f}")
print(f"  mean:   {np.mean(gap_before):.3f} -> {np.mean(gap_after):.3f}")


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
axes[0].set_title("C: domain head, share of clips placed in the right set")
axes[0].set_ylabel("accuracy (training batches)")
axes[1].axhline(accuracy(members["C"][0], labels), color=GRAY, linestyle="--",
                label="original C, out of fold (SWA, TTA)")
axes[1].set_title("C: held-out fold accuracy (current weights, no TTA)")
for axis in axes[:2]:
    axis.set_xlabel("fine-tuning epoch")
    axis.axvline(FINETUNE_SWA_START + 0.5, color=GRAY, linewidth=0.8)
    axis.legend(frameon=False, loc="lower left")
positions = np.arange(1, FOLDS + 1)
axes[2].bar(positions - 0.2, gap_before, width=0.4, color=GRAY, label=f"base ({BASE})")
axes[2].bar(positions + 0.2, gap_after, width=0.4, color=GREEN, label="pseudo-labels + DANN")
axes[2].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[2].set_ylim(0.4, 1.0)
axes[2].set_xticks(positions)
axes[2].set_xlabel("fold")
axes[2].set_ylabel("probe AUC")
axes[2].set_title("C: domain gap, labelled vs test clips (0.5 = none)")
axes[2].legend(frameon=False)
for axis in axes:
    axis.grid(True, alpha=0.25)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(NEW_PLOT, dpi=150)
plt.show()


# %% [markdown]
# ## The ensemble and the submission
#
# `submission26.csv` = A + pseudo-DANN-B + **pseudo-DANN-C** + DANN-D, 1/4 each, with AdaBN, where A is pseudo-DANN-A if try 26 has been run and the original A otherwise. It is compared with the same ensemble with **DANN-C**: that is submission 25 (with pseudo-DANN-A) or submission 24 (with the original A), rebuilt from the saved predictions and checked against its CSV file. So the difference is exactly what the pseudo-labels add to C. Printed: out-of-fold and test numbers of both ensembles (and, for reference, with try 18's pseudo-C), and the labels that change, split into pseudo-labelled clips and the rest.


# %%
# ------------------------------------------------------------
# A + pseudo-DANN-B + pseudo-DANN-C + DANN-D, submission26.csv
# ------------------------------------------------------------
a_key = "A-PSEUDO-DANN" if "A-PSEUDO-DANN" in members else "A"
compare_file = ROOT_DIR / ("submission25.csv" if a_key == "A-PSEUDO-DANN" else "submission24.csv")
print(f"A in the ensemble: {MEMBER_FILES[a_key][0]}; compared with {compare_file.name}")
fixed = [a_key, "B-PSEUDO-DANN", "D-DANN"]
fixed_oof = [members[key][0] for key in fixed]
fixed_test = [members[key][1] for key in fixed]
ensembles = {
    f"{compare_file.stem} (DANN-C)": members["C-DANN"],
    "not submitted (try 18's pseudo-C)": members["C-PSEUDO"],
    "submission26 (pseudo-DANN-C)": (out_of_fold, new_test),
}
ensemble_labels = {}
print("ensemble = A + pseudo-DANN-B + C version + DANN-D     OOF acc   OOF log loss   test masked")
for name, (c_oof, c_test) in ensembles.items():
    oof = np.mean(fixed_oof + [c_oof], axis=0)
    test = np.mean(fixed_test + [c_test], axis=0)
    ensemble_labels[name] = (test >= 0.5).astype(int)
    print(f"  {name:<48} {accuracy(oof, labels):.4f}   {log_loss(oof, labels):.4f}         "
          f"{ensemble_labels[name].mean():.3f}")
compare_name = f"{compare_file.stem} (DANN-C)"
if compare_file.exists():
    assert np.array_equal(ensemble_labels[compare_name], read_submission(compare_file)), \
        f"saved members don't reproduce {compare_file.name}"
    print(f"({compare_file.name} reproduced exactly)")
else:
    print(f"({compare_file.name} not found: comparison not checked against a file)")

submission = ensemble_labels["submission26 (pseudo-DANN-C)"]
for name in (compare_name, "not submitted (try 18's pseudo-C)"):
    changed = submission != ensemble_labels[name]
    print(f"submission 26 vs {name}: {changed.sum()} labels changed "
          f"({np.sum(changed & pseudo)} pseudo-labelled clips, {np.sum(changed & ~pseudo)} others; "
          f"{np.sum(changed & (submission == 1))} to mask, {np.sum(changed & (submission == 0))} to no mask)")

np.savez(NEW_PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold_swa=out_of_fold,
         **{f"test_{variant}": values for variant, values in test_new.items()},
         pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels.numpy(),
         domain_gap_before=np.asarray(gap_before), domain_gap_after=np.asarray(gap_after),
         ensemble_test=np.mean(fixed_test + [new_test], axis=0), base=BASE, a_member=a_key)
with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
print(f"saved {NEW_PROBABILITIES.name} and {SUBMISSION_FILE.name}")
