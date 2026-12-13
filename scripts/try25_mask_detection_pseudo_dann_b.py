# Script version of mask_detection_pseudo_dann_b.ipynb (try 25).
# Fine-tunes member B (try 9's CNN + transformer) with pseudo-labelled test clips AND
# domain-adversarial training (DANN) together, the combination member D has. The pseudo-labels
# are recomputed from submission 21's ensemble (the best so far). Saves the result as new files
# (transformer_swa_pseudo_dann_*; no existing member is touched) and writes submission24.csv:
# A + pseudo-DANN-B + DANN-C + DANN-D, with AdaBN.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try25_mask_detection_pseudo_dann_b.py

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
# # Surgical mask detection: try 25, pseudo-labels + DANN fine-tuning of member B
#
# | submission | method | public test |
# |---|---|---|
# | 17 | members A + B + C + D with AdaBN, D retrained with 828 pseudo-labelled test clips | 0.843 |
# | 20 | as 17, D fine-tuned with DANN | 0.844 |
# | 21 | as 20, C fine-tuned with DANN | **0.852** |
# | 22 | as 21, B fine-tuned with DANN | 0.850 |
# | 23 | as 22, A fine-tuned with DANN | 0.850 |
#
# ## Why we are doing this
#
# Member D, the strongest member, has two kinds of test-set adaptation: it was retrained with **pseudo-labelled test clips** (try 17) and then fine-tuned with **DANN** (try 22). B only got DANN (submission 22), and that alone didn't help: B's train/test gap shrank the most of all members (probe AUC 0.778 → 0.682) and its mask over-prediction largely disappeared (60.1% → 54.3% predicted masked), but it lost half a point on the labelled clips (0.887 → 0.882) and the public score stayed level (0.852 → 0.850, two clips).
#
# The two methods are complementary:
# * **DANN** makes the features of labelled and test recordings look alike, but it gives no *mask* information about the test recordings; it only removes what distinguishes them.
# * **Pseudo-labels** do give mask information about test recordings: confident test clips with the ensemble's label, trained on like labelled clips. The model sees what the test speakers sound like *with and without a mask*, which can anchor the mask decision in the test conditions while DANN aligns the features.
#
# So this notebook gives B the same combination D has, in one fine-tuning run.
#
# ## The pseudo-labels: recomputed from submission 21's ensemble
#
# Same rule as try 17: test clips with ensemble probability **≥ 0.85** are labelled *mask*, **≤ 0.15** *no mask*, and the same number is kept from each class (the most confident ones), because there are always more confident *mask* clips. The ensemble they come from is now **submission 21** (A + B + DANN-C + DANN-D, the best so far) instead of submission 16:
#
# | ensemble | confident (mask / no mask) | kept, balanced | same as before | new | labels that flip |
# |---|---|---|---|---|---|
# | submission 16 (used for D, try 17) | 642 / 414 | 828 | – | – | – |
# | **submission 21 (used here)** | 738 / 469 | **938** | 814 | 124 | 0 |
#
# No clip changes label; the DANN SincNets are a little more confident on the test set, so 110 more clips (net) pass the threshold. On labelled clips, the ensemble is right on 99.5% of those it is this sure about. Submission 23's ensemble would give more (1112), but it contains the DANN-B fine-tuned last night, so B would partly learn from its own predictions.
#
# ## What is done
#
# Exactly the DANN fine-tuning of try 24, plus the pseudo-labelled clips in the mask loss, per fold:
# 1. load the fold's SWA model of **B: the original** (try 9) by default, `BASE = "original"`. One run with pseudo-labels and DANN together is the combination D has, and it differs from DANN-B (submission 22) only by the pseudo-labels, so submission 24 vs 22 measures exactly what they add. (`BASE = "dann"` starts from last night's DANN-B instead and stacks a second fine-tuning on top.)
# 2. 30 epochs at B's SWA learning rate. Every step: 64 clips from the fold's 7200 labelled training clips **+ the 938 pseudo-labelled test clips** (mixup + augmentation, mask loss), then 16 labelled + 16 test clips (augmentation, domain loss through the gradient reversal); two forward/backward passes, one optimiser step;
# 3. λ rises from 0 to 0.5; epochs 16–30 are averaged (SWA); BatchNorm statistics recomputed on the clean training clips (labelled + pseudo-labelled, as in try 17);
# 4. held-out fold (TTA) and test set (TTA + AdaBN) predictions; domain gap before and after.
#
# The held-out folds contain only labelled clips, so the out-of-fold accuracy stays comparable with B's other versions (original 0.887, DANN-B 0.882).
#
# **Files:** `transformer_swa_pseudo_dann_fold_model_*.pt` and `transformer_swa_pseudo_dann_probabilities.npz`; nothing existing is overwritten. **Submission:** `submission24.csv` = A (original) + **pseudo-DANN-B** + DANN-C + DANN-D, 1/4 each, with AdaBN. Compared with submission 22 (same, with DANN-B) and submission 21 (same, with the original B).
#
# Runtime: about 2¼ hours on the GTX 1650 (about 50 s per epoch, 30 epochs, 5 folds).


# %%
"""Try 25: member B fine-tuned with pseudo-labels (from submission 21's ensemble) + DANN; submission24.csv."""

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
BASE = "original"            # B to start from: "original" (try 9) or "dann" (try 24's DANN-B)

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
B_SCRIPT = "try09_mask_detection_transformer_swa.py"   # B's model, features, augmentation, TTA, AdaBN

# input (read only)
BASE_FOLD_MODEL = {"original": "transformer_swa_fold_model_{}.pt",
                   "dann": "transformer_swa_dann_fold_model_{}.pt"}[BASE]
# output: new files only
NEW_FOLD_MODEL = "transformer_swa_pseudo_dann_fold_model_{}.pt"
NEW_PROBABILITIES = OUTPUT_DIR / "transformer_swa_pseudo_dann_probabilities.npz"
NEW_PLOT = OUTPUT_DIR / "transformer_swa_pseudo_dann_training.png"
SUBMISSION_FILE = ROOT_DIR / "submission24.csv"          # A + pseudo-DANN-B + DANN-C + DANN-D
PSEUDO_SOURCE_SUBMISSION = ROOT_DIR / "submission21.csv" # its ensemble gives the pseudo-labels (0.852)
COMPARE_SUBMISSION = ROOT_DIR / "submission22.csv"       # A + DANN-B + DANN-C + DANN-D (0.850)

# member versions: (name, file, out-of-fold key (None: try 7b layout), AdaBN test key)
MEMBER_FILES = {
    "A": ("A. CNN (try 8)", "cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "B": ("B. CNN + transformer (try 9)", "transformer_swa_probabilities.npz", "out_of_fold_swa",
          "test_swa_tta_adabn"),
    "B-DANN": ("B with DANN (try 24)", "transformer_swa_dann_probabilities.npz", "out_of_fold_swa",
               "test_swa_tta_adabn"),
    "C-DANN": ("C with DANN (try 23)", "sincnet_long_dann_probabilities.npz", "out_of_fold_swa",
               "test_swa_tta_adabn"),
    "D-DANN": ("D, pseudo-labels + DANN (try 22)", "sincnet_attention_dann_probabilities.npz",
               "out_of_fold_swa", "test_swa_tta_adabn"),
}
PSEUDO_SOURCE = ["A", "B", "C-DANN", "D-DANN"]   # = submission 21
PSEUDO_THRESHOLD = 0.85      # keep test clips with ensemble P(mask) >= 0.85 or <= 0.15
PSEUDO_BALANCE = True        # same number of mask and no-mask clips (the most confident ones)

FOLDS = 5
FINETUNE_EPOCHS = 30         # passes over a fold's training clips (labelled + pseudo-labelled)
FINETUNE_SWA_START = 15      # weights of epochs 16-30 are averaged
DOMAIN_HEAD_LR = 1e-3        # the new domain head starts from scratch
LAMBDA_MAX = 0.5             # strength of the gradient reversal at the end of the ramp (as tries 22-24)
LAMBDA_GAMMA = 10.0          # ramp shape: lambda = LAMBDA_MAX * (2 / (1 + exp(-10 p)) - 1)
DOMAIN_BATCH = 16            # labelled clips and test clips per step, each
PROBE_STEPS = 400            # logistic-regression probe of the domain gap
SEED = 42

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# ## Member B's own code
#
# The definition cells of try 9 (everything before its "Load audio" cell) are run in their own namespace: B's model class, features, augmentation, mixup, TTA and AdaBN, and its own weight decay (0.01), gradient clipping (1.0) and SWA learning rate (2e-4).


# %%
# ------------------------------------------------------------
# load try 9's definitions
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


m = load_definitions(B_SCRIPT)
DEVICE, BATCH_SIZE = m["DEVICE"], m["BATCH_SIZE"]
print(f"B: MaskTransformer, weight decay {m['WEIGHT_DECAY']}, gradient clip {m['GRAD_CLIP']}, "
      f"learning rate {m['SWA_LEARNING_RATE']}; base: {BASE} ({BASE_FOLD_MODEL}); device {DEVICE}")


# %% [markdown]
# ## Load the spectrograms
#
# 128-band log-mel spectrograms of every clip, with each clip's mean log power removed (as `load_split` in tries 4–9). Labelled clips in the order train.txt, then validation.txt, then the 3000 test clips.


# %%
# ------------------------------------------------------------
# spectrograms and folds
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
start = time.time()
train_names, train_labels = m["read_manifest"](m["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = m["read_manifest"](m["VALIDATION_LABELS"], has_labels=True)
test_names, _ = m["read_manifest"](m["TEST_NAMES"], has_labels=False)
filters = m["make_mel_filterbank"]()


def load_split(directory, names):
    features = torch.from_numpy(m["load_spectrograms"](directory, names, filters))
    return features - features.mean(dim=(1, 2, 3), keepdim=True)     # per-clip loudness


all_features = torch.cat((load_split(m["TRAIN_DIR"], train_names),
                          load_split(m["VALIDATION_DIR"], validation_names)))
test_features = load_split(m["TEST_DIR"], test_names)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
labels = all_labels.numpy()
folds = m["make_folds"](labels)
print(f"labelled {tuple(all_features.shape)}, test {tuple(test_features.shape)} | {time.time() - start:.0f} s")


# %% [markdown]
# ## Pseudo-labels from submission 21's ensemble
#
# The saved predictions of A, B, DANN-C and DANN-D (with AdaBN) are averaged; their labels must reproduce `submission21.csv` exactly. Then the confident clips are picked and balanced, as in try 17. Printed: how many there are, how they compare with the 828 clips D was trained on, and how often the same ensemble is right on *labelled* clips (out of fold) at the same confidence, an optimistic estimate of how correct the pseudo-labels are.


# %%
# ------------------------------------------------------------
# member predictions; pseudo-labelled test clips
# ------------------------------------------------------------
def load_member(key):
    _, file, oof_key, test_key = MEMBER_FILES[key]
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), key
    return (saved[oof_key] if oof_key else saved["out_of_fold"][2]), saved[test_key]


def read_submission(path):
    with path.open(encoding="utf-8") as file:
        rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    return np.array([rows[name] for name in test_names])


members = {key: load_member(key) for key in MEMBER_FILES}
source_oof = np.mean([members[key][0] for key in PSEUDO_SOURCE], axis=0)
source_test = np.mean([members[key][1] for key in PSEUDO_SOURCE], axis=0)
assert np.array_equal(read_submission(PSEUDO_SOURCE_SUBMISSION), source_test >= 0.5), \
    "saved members don't reproduce submission 21"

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
pseudo_features = test_features[pseudo_indices]
pseudo_labels = torch.cat((torch.ones(len(confident_mask)), torch.zeros(len(confident_no_mask))))

old = np.load(OUTPUT_DIR / "sincnet_attention_pseudo_probabilities.npz")
old_labels = dict(zip(old["pseudo_indices"].tolist(), old["pseudo_labels"].tolist()))
shared = [index for index in pseudo_indices.tolist() if index in old_labels]
flips = sum(int(source_test[index] >= 0.5) != old_labels[index] for index in shared)
sure = (source_oof >= PSEUDO_THRESHOLD) | (source_oof <= low)
print(f"pseudo-labelled clips used: {len(confident_mask)} mask + {len(confident_no_mask)} no mask = "
      f"{len(pseudo_indices)}; {len(shared)} of them also among try 17's {len(old_labels)}, "
      f"{len(pseudo_indices) - len(shared)} new, {flips} with a different label")
print(f"labelled clips at the same confidence (out of fold): {sure.mean():.0%} of them, "
      f"ensemble accuracy {np.mean((source_oof[sure] >= 0.5) == labels[sure]):.4f}")


# %% [markdown]
# ## Gradient reversal, domain head, embedding
#
# As in try 24: `GradientReversal` (identity forward, gradient × (−λ) backward), `DomainHead` (128-number embedding → P(test clip)), and B's forward pass split into `embed` (up to the attention pooling) and `classify` (the final dropout + linear layer); `classify(model, embed(model, x))` is exactly `model(x)` (checked below). The **domain-gap probe** is a fresh logistic regression on the frozen embeddings, held-out labelled clips vs test clips, AUC on halves it didn't fit (0.5 = indistinguishable).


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
    def __init__(self, inputs=128, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


def embed(model, inputs):
    """B's forward pass up to the attention pooling: (batch, 128). inputs: normalised spectrograms."""
    features = model.frontend(inputs)                              # (batch, C, bands, steps)
    tokens = features.flatten(1, 2).transpose(1, 2)
    tokens = model.encoder(model.project(tokens) + model.position)
    pooled, _ = model.pool(tokens)
    return pooled


def classify(model, embedding):
    """The rest of B's forward pass: embedding -> logit."""
    return model.head(embedding).squeeze(1)


def embeddings(model, features, mean, std):
    model.eval()
    values = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(features), batch_size=BATCH_SIZE, shuffle=False):
            values.append(embed(model, (batch.to(DEVICE) - mean) / std).cpu())
    return torch.cat(values)


def lambda_at(progress):
    """DANN schedule: 0 at the start, LAMBDA_MAX at the end, steepest early."""
    return LAMBDA_MAX * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


def auc(scores, positive):
    """Area under the ROC curve (Mann-Whitney), positive = boolean array."""
    ranks = np.argsort(np.argsort(scores)) + 1
    n_positive, n_negative = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def domain_gap(model, source_features, target_features, mean, std, seed=SEED):
    """AUC of a fresh logistic regression telling source from target embeddings (held-out halves)."""
    source = embeddings(model, source_features, mean, std)
    target = embeddings(model, target_features, mean, std)
    generator = torch.Generator().manual_seed(seed)
    source, target = source[torch.randperm(len(source), generator=generator)], \
        target[torch.randperm(len(target), generator=generator)]
    half_s, half_t = len(source) // 2, len(target) // 2
    fit_x = torch.cat((source[:half_s], target[:half_t]))
    fit_y = torch.cat((torch.zeros(half_s), torch.ones(half_t)))
    score_x = torch.cat((source[half_s:], target[half_t:]))
    score_y = np.concatenate((np.zeros(len(source) - half_s), np.ones(len(target) - half_t))).astype(bool)
    center, scale = fit_x.mean(0), fit_x.std(0).clamp_min(1e-5)
    fit_x, score_x = (fit_x - center) / scale, (score_x - center) / scale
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
    """B's saved fold model (original or DANN, per BASE) and the fold's per-band normalisation."""
    checkpoint = torch.load(OUTPUT_DIR / BASE_FOLD_MODEL.format(fold_number), map_location="cpu",
                            weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), "folds differ"
    assert checkpoint["architecture"] == "MaskTransformer"
    model = m["MaskTransformer"]().to(DEVICE)
    model.load_state_dict(checkpoint["swa_state"])
    return model, checkpoint["mean"].to(DEVICE), checkpoint["std"].to(DEVICE)


# embed + classify must reproduce B's own forward pass
check_model, check_mean, check_std = load_base(1, folds[0])
check_model.eval()
with torch.no_grad():
    check_inputs = (all_features[:8].to(DEVICE) - check_mean) / check_std
    assert torch.allclose(classify(check_model, embed(check_model, check_inputs)),
                          check_model(check_inputs), atol=1e-5)
del check_model
print("embed + classify == forward: ok")


# %% [markdown]
# ## Fine-tuning one fold
#
# Each step: mixup + augmentation on a batch of the fold's labelled training clips **and the pseudo-labelled test clips** (mask loss, class weight from both), then augmentation on 16 labelled clips of this fold's training part + 16 test clips (domain loss through the gradient reversal). Two forward/backward passes, one optimiser step (one pass over 96 spectrograms needs 3.9 GB on the 4 GB GPU and runs 8× slower). The domain loss's "labelled" side uses labelled clips only, its "test" side all 3000 test clips. The held-out fold is never used for training.
#
# Logged per epoch: λ, the two losses, how often the domain head is right (≈ 50% = it can no longer tell the sets apart), and the held-out fold's accuracy (current weights, no TTA).


# %%
# ------------------------------------------------------------
# pseudo-labels + DANN fine-tuning of one fold model
# ------------------------------------------------------------
def make_finetune_optimizers(model, domain_head):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():   # as try 9: no decay on biases, norms, position
        (no_decay if parameter.ndim <= 1 or name == "position" else decay).append(parameter)
    model_optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": m["WEIGHT_DECAY"]},
                                         {"params": no_decay, "weight_decay": 0.0}],
                                        lr=m["SWA_LEARNING_RATE"])
    head_optimizer = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return model_optimizer, head_optimizer


def finetune_fold(fold_number, fold_indices):
    torch.manual_seed(SEED + fold_number)
    generator = torch.Generator().manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(np.arange(len(labels)), fold_indices)
    source_features = all_features[training_indices]                  # domain 0: labelled recordings
    training_features = torch.cat((source_features, pseudo_features))   # mask loss: + pseudo-labelled
    training_labels = torch.cat((all_labels[training_indices], pseudo_labels))
    loss_function = m["make_loss_function"](training_labels)
    training_loader = DataLoader(TensorDataset(training_features, training_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    fold_loader = DataLoader(TensorDataset(all_features[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model, mean, std = load_base(fold_number, fold_indices)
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
        for spectrograms, targets in training_loader:
            strength = lambda_at(step / total_steps)
            raw, targets = m["mixup"](spectrograms.to(DEVICE), targets.to(DEVICE))   # as try 9: mix first
            inputs = m["augment_batch"](raw, mean, std)
            source = source_features[torch.randint(len(source_features), (DOMAIN_BATCH,), generator=generator)]
            target = test_features[torch.randint(len(test_features), (DOMAIN_BATCH,), generator=generator)]
            domain_inputs = m["augment_batch"](torch.cat((source, target)).to(DEVICE), mean, std)

            # two forward/backward passes, one optimiser step (see above)
            model_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            mask_loss = loss_function(classify(model, embed(model, inputs)), targets)
            mask_loss.backward()
            domain_logits = domain_head(GradientReversal.apply(embed(model, domain_inputs), strength))
            domain_loss = F.binary_cross_entropy_with_logits(domain_logits, domain_targets)
            domain_loss.backward()
            if m["GRAD_CLIP"]:
                nn.utils.clip_grad_norm_(model.parameters(), m["GRAD_CLIP"])
            model_optimizer.step()
            head_optimizer.step()

            step += 1
            sums["mask_loss"] += mask_loss.item()
            sums["domain_loss"] += domain_loss.item()
            sums["domain_correct"] += ((domain_logits >= 0) == domain_targets.bool()).sum().item()
            sums["domain_total"] += len(domain_targets)
        if epoch > FINETUNE_SWA_START:
            swa_model.update_parameters(model)

        _, held_out_accuracy, _ = m["evaluate"](model, fold_loader, loss_function, mean, std)
        history["lambda"].append(strength)
        history["mask_loss"].append(sums["mask_loss"] / len(training_loader))
        history["domain_loss"].append(sums["domain_loss"] / len(training_loader))
        history["domain_accuracy"].append(sums["domain_correct"] / sums["domain_total"])
        history["held_out_accuracy"].append(held_out_accuracy)
        print(f"  epoch {epoch:02} | lambda {strength:.2f} | mask loss {history['mask_loss'][-1]:.4f} | "
              f"domain loss {history['domain_loss'][-1]:.3f}, head right {history['domain_accuracy'][-1]:.1%} | "
              f"held-out acc {held_out_accuracy:.4f} | {time.time() - start:.0f} s"
              + ("  [averaging]" if epoch > FINETUNE_SWA_START else ""))

    # SWA model: averaged weights, BatchNorm statistics on the clean normalised training clips
    update_bn(DataLoader(TensorDataset((training_features - mean.cpu()) / std.cpu()),
                         batch_size=BATCH_SIZE, shuffle=False), swa_model, device=DEVICE)
    averaged = swa_model.module
    averaged.eval()
    return averaged, domain_head, history, mean, std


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
print(f"B ({BASE}): {FOLDS} folds x {FINETUNE_EPOCHS} epochs, SWA over epochs {FINETUNE_SWA_START + 1}-"
      f"{FINETUNE_EPOCHS}, lambda -> {LAMBDA_MAX}, {len(pseudo_indices)} pseudo-labelled clips")

for fold_number, fold_indices in enumerate(folds, start=1):
    print(f"\nfold {fold_number}/{FOLDS}")
    held_out_features = all_features[fold_indices]
    base_model, mean, std = load_base(fold_number, fold_indices)
    gap_before.append(domain_gap(base_model, held_out_features, test_features, mean, std))
    del base_model

    averaged, domain_head, history, mean, std = finetune_fold(fold_number, fold_indices)
    gap_after.append(domain_gap(averaged, held_out_features, test_features, mean, std))
    histories.append(history)

    torch.save({"swa_state": averaged.state_dict(), "domain_head_state": domain_head.state_dict(),
                "mean": mean.cpu(), "std": std.cpu(), "fold_indices": fold_indices,
                "architecture": "MaskTransformer", "base_model": BASE_FOLD_MODEL.format(fold_number),
                "pseudo_indices": pseudo_indices, "pseudo_threshold": PSEUDO_THRESHOLD,
                "settings": {"epochs": FINETUNE_EPOCHS, "swa_start": FINETUNE_SWA_START,
                             "lr": m["SWA_LEARNING_RATE"], "lambda_max": LAMBDA_MAX,
                             "domain_batch": DOMAIN_BATCH}},
               OUTPUT_DIR / NEW_FOLD_MODEL.format(fold_number))
    out_of_fold[fold_indices] = m["predict_tta"](averaged, held_out_features, mean, std)
    test_predictions["swa_plain"].append(m["predict"](averaged, test_features, mean, std))
    test_predictions["swa_tta"].append(m["predict_tta"](averaged, test_features, mean, std))
    adapted = m["adapt_batchnorm"](averaged, test_features, mean, std)
    test_predictions["swa_tta_adabn"].append(m["predict_tta"](adapted, test_features, mean, std))

    fold_labels = labels[fold_indices]
    print(f"fold {fold_number}: held-out accuracy (SWA, TTA): original B "
          f"{accuracy(members['B'][0][fold_indices], fold_labels):.4f}, DANN-B "
          f"{accuracy(members['B-DANN'][0][fold_indices], fold_labels):.4f}, new "
          f"{accuracy(out_of_fold[fold_indices], fold_labels):.4f} | domain gap AUC "
          f"{gap_before[-1]:.3f} -> {gap_after[-1]:.3f} | {time.time() - start:.0f} s")
    del averaged, domain_head, adapted
    torch.cuda.empty_cache()

test_new = {variant: np.mean(values, axis=0) for variant, values in test_predictions.items()}


# %% [markdown]
# ## Results: the three versions of B
#
# * **Out of fold** (9000 labelled clips, TTA): original B, DANN-B and the new pseudo-DANN-B.
# * **Domain gap** of the base model and of the new one, per fold (DANN-B: 0.778 → 0.682).
# * **Test set**: share predicted masked (labelled data: 51.2%), and how many test clips each version disagrees with the original on. Disagreements on the pseudo-labelled clips are counted separately (there, the new B was trained on the ensemble's own label).


# %%
# ------------------------------------------------------------
# original B, DANN-B, pseudo-DANN-B
# ------------------------------------------------------------
new_test = test_new["swa_tta_adabn"]
versions = {"original B (try 9)": members["B"], "DANN-B (try 24)": members["B-DANN"],
            "pseudo-DANN-B (this notebook)": (out_of_fold, new_test)}
pseudo = np.zeros(len(test_names), dtype=bool)
pseudo[pseudo_indices] = True
original_test = members["B"][1]
print("member B                          OOF acc   OOF log loss   test masked   test labels vs original (pseudo / other)")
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
axes[0].set_title("B: domain head, share of clips placed in the right set")
axes[0].set_ylabel("accuracy (training batches)")
axes[1].axhline(accuracy(members["B"][0], labels), color=GRAY, linestyle="--",
                label="original B, out of fold (SWA, TTA)")
axes[1].set_title("B: held-out fold accuracy (current weights, no TTA)")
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
axes[2].set_title("B: domain gap, labelled vs test clips (0.5 = none)")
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
# `submission24.csv` = A (original) + **pseudo-DANN-B** + DANN-C + DANN-D, 1/4 each, with AdaBN. It is compared with:
# * **submission 21** (original B, 0.852), which this notebook's pseudo-labels came from, and
# * **submission 22** (DANN-B, 0.850): the same fine-tuning without pseudo-labels, so 24 vs 22 is exactly what the pseudo-labels add.
#
# Both are rebuilt from the saved member predictions and checked against their CSV files. Printed: out-of-fold and test numbers of the three ensembles, and the labels that change, split into pseudo-labelled clips and the rest.


# %%
# ------------------------------------------------------------
# A + pseudo-DANN-B + DANN-C + DANN-D, submission24.csv
# ------------------------------------------------------------
fixed = ["A", "C-DANN", "D-DANN"]
fixed_oof = [members[key][0] for key in fixed]
fixed_test = [members[key][1] for key in fixed]
ensembles = {
    "submission 21 (original B)": (members["B"][0], members["B"][1]),
    "submission 22 (DANN-B)": (members["B-DANN"][0], members["B-DANN"][1]),
    "submission 24 (pseudo-DANN-B)": (out_of_fold, new_test),
}
ensemble_labels = {}
print("ensemble = A + B version + DANN-C + DANN-D     OOF acc   OOF log loss   test masked")
for name, (b_oof, b_test) in ensembles.items():
    oof = np.mean(fixed_oof + [b_oof], axis=0)
    test = np.mean(fixed_test + [b_test], axis=0)
    ensemble_labels[name] = (test >= 0.5).astype(int)
    print(f"  {name:<41} {accuracy(oof, labels):.4f}   {log_loss(oof, labels):.4f}         "
          f"{ensemble_labels[name].mean():.3f}")
assert np.array_equal(ensemble_labels["submission 21 (original B)"], read_submission(PSEUDO_SOURCE_SUBMISSION))
assert np.array_equal(ensemble_labels["submission 22 (DANN-B)"], read_submission(COMPARE_SUBMISSION))
print("(submissions 21 and 22 reproduced exactly)")

submission = ensemble_labels["submission 24 (pseudo-DANN-B)"]
for name in ("submission 21 (original B)", "submission 22 (DANN-B)"):
    changed = submission != ensemble_labels[name]
    print(f"submission 24 vs {name}: {changed.sum()} labels changed "
          f"({np.sum(changed & pseudo)} pseudo-labelled clips, {np.sum(changed & ~pseudo)} others; "
          f"{np.sum(changed & (submission == 1))} to mask, {np.sum(changed & (submission == 0))} to no mask)")

with SUBMISSION_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("name", "label"))
    writer.writerows(zip(test_names, submission))
np.savez(NEW_PROBABILITIES, names=np.asarray(test_names), labels=labels, out_of_fold_swa=out_of_fold,
         **{f"test_{variant}": values for variant, values in test_new.items()},
         pseudo_indices=pseudo_indices, pseudo_labels=pseudo_labels.numpy(),
         domain_gap_before=np.asarray(gap_before), domain_gap_after=np.asarray(gap_after),
         ensemble_test=np.mean(fixed_test + [new_test], axis=0), base=BASE)
print(f"saved {SUBMISSION_FILE.name} and {NEW_PROBABILITIES.name}")
