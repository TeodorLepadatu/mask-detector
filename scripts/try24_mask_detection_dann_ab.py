# Script version of mask_detection_dann_ab.ipynb (try 24).
# Fine-tunes members B (try 9's CNN + transformer) and then A (try 8's residual CNN) with
# domain-adversarial training (DANN), as tries 22 and 23 did for D and C, in one run. Saves
# the results as new files (transformer_swa_dann_*, cnn_swa_dann_*; the original members are
# not touched) and writes two submissions, each the full ensemble with AdaBN:
#     submission22.csv = A + DANN-B + DANN-C + DANN-D       (written as soon as B is done)
#     submission23.csv = DANN-A + DANN-B + DANN-C + DANN-D  (written at the end)
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try24_mask_detection_dann_ab.py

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
# # Surgical mask detection: try 24, domain-adversarial fine-tuning (DANN) of members B and A
#
# | submission | method | public test |
# |---|---|---|
# | 16 | members A + B + C + D, 1/4 each, AdaBN on the test audio | 0.836 |
# | 17 | as 16, D retrained with 828 pseudo-labelled test clips | 0.843 |
# | 20 | as 17, D fine-tuned with DANN (try 22) | 0.844 |
# | 21 | as 20, C fine-tuned with DANN (try 23) | **0.852** |
#
# **This notebook fine-tunes both spectrogram members in one run, B first, then A,** and writes a submission after each:
# * `submission22.csv` = A + DANN-B + DANN-C + DANN-D, written as soon as B is done (about halfway);
# * `submission23.csv` = DANN-A + DANN-B + DANN-C + DANN-D, written at the end.
#
# Submitting both separates the effect of each member. If the run stops after B, setting `MEMBERS_TO_RUN = ["A"]` and running the notebook again does A alone (it picks up the saved DANN-B).
#
# ## Why we are doing this
#
# The test set is different audio from the labelled clips (other speakers, microphones, rooms): a classifier separates the two with AUC 0.96. The models learned mask cues on the labelled recordings, and on the test recordings they can't tell *"damped by a mask"* from *"recorded that way"*: out of fold the ensemble is right on 93.5% of the clips, on the public test set on 85.2%.
#
# **Domain-adversarial training** (DANN, Ganin & Lempitsky 2015) attacks that directly. A small *domain head* learns to tell labelled clips from test clips by looking at the network's embedding, and a *gradient reversal layer* turns its learning signal around for the rest of the network, which is pushed to make the two sets indistinguishable, while the mask loss keeps the embedding useful for mask detection. Try 22 explains the method in detail.
#
# ## What DANN did for the two SincNets
#
# | | D (try 22) | C (try 23) |
# |---|---|---|
# | domain gap (probe AUC, 0.5 = none) | 0.838 → 0.716 | 0.852 → 0.720 |
# | out-of-fold accuracy | 0.9096 → 0.9110 | 0.900 → 0.901 |
# | public test score of the ensemble | 0.843 → 0.844 | 0.844 → **0.852** |
#
# Both times the train/test difference in the features shrank by about the same amount, at no cost on the labelled clips, and the leaderboard went up both times.
#
# ## Why A and B now
#
# The ensemble is two pairs. The SincNets C and D agree closely with each other (test correlation 0.95), and so do the spectrogram CNNs A and B (0.90); across the pairs much less (A–C 0.68). On **369 test clips** the two SincNets agree, the two CNNs agree, and the pairs disagree: two against two, decided by which pair is more confident. On those clips, it is still the *unadapted* pair, A and B, against the adapted one. A and B also predict the most masks on the test set (58.4% and 60.1%, against 51.2% in the labelled data), a sign that they are the furthest from the test conditions. With all four members adapted, those clips are decided by models that all have a smaller train/test gap.
#
# **B first**, because it is furthest off (60.1% masks); then A.
#
# ## What is different for the spectrogram models
#
# * **Input:** 128-band log-mel spectrograms with each clip's mean log power removed, normalised per mel band with the fold's mean and standard deviation (stored in each fold model, so the fine-tuning uses exactly the normalisation the model was trained with).
# * **Augmentation:** the member's own: mixup in the power domain first, then tilt/EQ, time stretch and shift, frequency warp and SpecAugment. The domain clips get the augmentation without mixup.
# * **Embedding** (where the domain head is attached): for B, the 128 numbers after the transformer's attention pooling, right before its last dropout + linear layer; for A, the 128 numbers of the CNN's hidden layer, right before its dropout + last linear layer.
# * **Settings:** each member's own weight decay and gradient clipping (try 8 and try 9 differ there), taken from its training script.
# * **Two passes per step:** the labelled batch and the domain batch go through the network one after the other, and their gradients add up before one optimiser step. That gives the same gradients as one pass over all 96 clips, but a single pass of 96 spectrograms needs 3.9 GB on the 4 GB GPU and runs 8× slower.
# * **A possible difference:** removing each clip's mean log power already strips part of the recording difference, so A and B start with a smaller gap than the SincNets (B 0.79, A 0.71, against 0.85), and may lose less of it. The probe will show it.
#
# Everything else is exactly tries 22 and 23: per fold, the saved SWA model is fine-tuned for `FINETUNE_EPOCHS` epochs at the low constant learning rate of its SWA phase; every step has 64 labelled clips (mask loss) and `DOMAIN_BATCH` labelled + `DOMAIN_BATCH` test clips (domain loss through the gradient reversal); λ rises from 0 to `LAMBDA_MAX` (0.5, as for C and D; settable per member); the second half of the epochs is averaged (SWA); predictions with TTA, and AdaBN on the test set. No pseudo-labels (A and B never had them).
#
# **Files:** the fine-tuned models are saved as new files, `<member>_dann_fold_model_*.pt` and `<member>_dann_probabilities.npz`; the original members are only read.
#
# Runtime: about 4 hours on the GTX 1650 (about 45 s per epoch, 30 epochs, 5 folds, 2 members).


# %%
"""Try 24: DANN fine-tuning of members B and A (spectrogram models); two full-ensemble submissions."""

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
MEMBERS_TO_RUN = ["B", "A"]  # in this order; ["A"] alone continues after an interrupted run

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "train.txt").exists():
    for parent in (ROOT_DIR, *ROOT_DIR.parents):
        if (parent / "train.txt").exists():
            ROOT_DIR = parent
            break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
SCRIPTS_DIR = ROOT_DIR / "scripts"

# member: (training script, model class, file prefix, submission written, reference submission =
#          the ensemble before this member is fine-tuned)
SPECTROGRAM_MEMBERS = {
    "B": ("try09_mask_detection_transformer_swa.py", "MaskTransformer", "transformer_swa",
          "submission22.csv", "submission21.csv"),
    "A": ("try08_mask_detection_cnn_swa.py", "MaskCNN", "cnn_swa", "submission23.csv", "submission22.csv"),
}
LAMBDA_MAX = {"B": 0.5, "A": 0.5}   # strength of the gradient reversal at the end of the ramp (C, D: 0.5)

# all four members: (name, original file, its out-of-fold key (None: try 7b layout),
#                    its AdaBN test key, DANN file)
ENSEMBLE = {
    "A": ("A. CNN (try 8)", "cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn",
          "cnn_swa_dann_probabilities.npz"),
    "B": ("B. CNN + transformer (try 9)", "transformer_swa_probabilities.npz", "out_of_fold_swa",
          "test_swa_tta_adabn", "transformer_swa_dann_probabilities.npz"),
    "C": ("C. SincNet (try 7b)", "sincnet_long_probabilities.npz", None, "sincnet_test_swa_tta_adabn",
          "sincnet_long_dann_probabilities.npz"),
    "D": ("D. SincNet + attention, pseudo-labels (try 17)", "sincnet_attention_pseudo_probabilities.npz",
          "out_of_fold_swa", "test_swa_tta_adabn", "sincnet_attention_dann_probabilities.npz"),
}

FOLDS = 5
FINETUNE_EPOCHS = 30         # passes over a fold's training clips
FINETUNE_SWA_START = 15      # weights of epochs 16-30 are averaged
DOMAIN_HEAD_LR = 1e-3        # the new domain head starts from scratch
LAMBDA_GAMMA = 10.0          # ramp shape: lambda = LAMBDA_MAX * (2 / (1 + exp(-10 p)) - 1)
DOMAIN_BATCH = 16            # labelled clips and test clips per step, each
PROBE_STEPS = 400            # logistic-regression probe of the domain gap
SEED = 42

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# ## The members' own code
#
# To fine-tune exactly the models that were trained, with the same features, augmentation, mixup, test-time augmentation and AdaBN, the definition cells of their training scripts (try 9 for B, try 8 for A: everything before the "Load audio" cell) are run here, each in its own namespace. Each member then uses its own pieces, including its own weight decay, gradient clipping and SWA learning rate. The two scripts share the feature code, so the spectrograms are computed once.


# %%
# ------------------------------------------------------------
# load the members' training definitions
# ------------------------------------------------------------
def load_definitions(script_name):
    """Run a training script's definition cells (up to its 'Load audio' cell) in a namespace."""
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    source = source[: source.index("# %% [markdown]\n# ## Load audio")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


definitions = {letter: load_definitions(SPECTROGRAM_MEMBERS[letter][0]) for letter in SPECTROGRAM_MEMBERS}
DEVICE = definitions["B"]["DEVICE"]
BATCH_SIZE = definitions["B"]["BATCH_SIZE"]
for letter, m in definitions.items():
    assert m["BATCH_SIZE"] == BATCH_SIZE and m["MEL_BINS"] == definitions["B"]["MEL_BINS"]
    print(f"member {letter}: {SPECTROGRAM_MEMBERS[letter][1]} from {SPECTROGRAM_MEMBERS[letter][0]}; "
          f"weight decay {m['WEIGHT_DECAY']}, gradient clip {m['GRAD_CLIP']}, "
          f"learning rate {m['SWA_LEARNING_RATE']}, lambda max {LAMBDA_MAX[letter]}")
print(f"device {DEVICE}")


# %% [markdown]
# ## Load the spectrograms
#
# 128-band log-mel spectrograms of every clip, with each clip's mean log power removed (as `load_split` in tries 4–9). Labelled clips in the order train.txt, then validation.txt (as every saved out-of-fold array), then the 3000 test clips.


# %%
# ------------------------------------------------------------
# spectrograms and folds (shared by both members)
# ------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
start = time.time()
shared = definitions["B"]
train_names, train_labels = shared["read_manifest"](shared["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = shared["read_manifest"](shared["VALIDATION_LABELS"], has_labels=True)
test_names, _ = shared["read_manifest"](shared["TEST_NAMES"], has_labels=False)
filters = shared["make_mel_filterbank"]()


def load_split(directory, names):
    features = torch.from_numpy(shared["load_spectrograms"](directory, names, filters))
    return features - features.mean(dim=(1, 2, 3), keepdim=True)     # per-clip loudness


all_features = torch.cat((load_split(shared["TRAIN_DIR"], train_names),
                          load_split(shared["VALIDATION_DIR"], validation_names)))
test_features = load_split(shared["TEST_DIR"], test_names)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
labels = all_labels.numpy()
folds = shared["make_folds"](labels)
print(f"labelled {tuple(all_features.shape)}, test {tuple(test_features.shape)} | {time.time() - start:.0f} s")


# %% [markdown]
# ## Gradient reversal, domain head, embedding
#
# * `GradientReversal`: identity forward, gradient × (−λ) backward.
# * `DomainHead`: a small network from the 128-number embedding to one logit, P(test clip).
# * `embed` / `classify`: a member's forward pass split in two. For B: everything up to the attention pooling / the final dropout + linear layer. For A: everything up to the hidden layer's activation / the final dropout + linear layer. `classify(model, embed(model, x))` is exactly `model(x)` (checked below for both).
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
    def __init__(self, inputs=128, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


def embed(model, inputs):
    """A member's forward pass up to the embedding: (batch, 128). inputs: normalised spectrograms."""
    if type(model).__name__ == "MaskTransformer":
        features = model.frontend(inputs)                          # (batch, C, bands, steps)
        tokens = features.flatten(1, 2).transpose(1, 2)
        tokens = model.encoder(model.project(tokens) + model.position)
        pooled, _ = model.pool(tokens)
        return pooled
    return model.classifier[:3](model.features(inputs))            # MaskCNN: flatten, linear, activation


def classify(model, embedding):
    """The rest of the forward pass: embedding -> logit."""
    if type(model).__name__ == "MaskTransformer":
        return model.head(embedding).squeeze(1)
    return model.classifier[3:](embedding).squeeze(1)              # MaskCNN: dropout, linear


def embeddings(model, features, mean, std):
    model.eval()
    values = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(features), batch_size=BATCH_SIZE, shuffle=False):
            values.append(embed(model, (batch.to(DEVICE) - mean) / std).cpu())
    return torch.cat(values)


def lambda_at(progress, lambda_max):
    """DANN schedule: 0 at the start, lambda_max at the end, steepest early."""
    return lambda_max * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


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


def load_base(letter, fold_number, fold_indices):
    """A member's saved SWA fold model and the fold's per-band normalisation."""
    _, model_class, prefix, _, _ = SPECTROGRAM_MEMBERS[letter]
    checkpoint = torch.load(OUTPUT_DIR / f"{prefix}_fold_model_{fold_number}.pt", map_location="cpu",
                            weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), f"{letter}: folds differ"
    assert checkpoint["architecture"] == model_class
    model = definitions[letter][model_class]().to(DEVICE)
    model.load_state_dict(checkpoint["swa_state"])
    return model, checkpoint["mean"].to(DEVICE), checkpoint["std"].to(DEVICE)


def load_original(letter):
    """(out-of-fold, AdaBN test) predictions of a member's original version."""
    _, file, oof_key, test_key, _ = ENSEMBLE[letter]
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), letter
    return (saved[oof_key] if oof_key else saved["out_of_fold"][2]), saved[test_key]


# embed + classify must reproduce each member's own forward pass
for letter in SPECTROGRAM_MEMBERS:
    check_model, check_mean, check_std = load_base(letter, 1, folds[0])
    check_model.eval()
    with torch.no_grad():
        check_inputs = (all_features[:8].to(DEVICE) - check_mean) / check_std
        assert torch.allclose(classify(check_model, embed(check_model, check_inputs)),
                              check_model(check_inputs), atol=1e-5), letter
    del check_model
print("embed + classify == forward: ok for A and B")


# %% [markdown]
# ## Fine-tuning one fold
#
# Each step: mixup + augmentation on the labelled batch (mask loss with the member's class weight), augmentation on `DOMAIN_BATCH` labelled clips of this fold's training part + `DOMAIN_BATCH` test clips (domain loss); the gradient reversal turns the domain loss's push on the network around. The two batches go through the network in two forward/backward passes whose gradients add up before one optimiser step. The held-out fold is never used for training.
#
# Logged per epoch: λ, the two losses, how often the domain head is right (≈ 50% means it can no longer tell the sets apart; it always stays a little above, since it keeps adapting), and the held-out fold's accuracy (current weights, no TTA; the final numbers below use the SWA weights with TTA).


# %%
# ------------------------------------------------------------
# DANN fine-tuning of one fold model
# ------------------------------------------------------------
def make_finetune_optimizers(letter, model, domain_head):
    m = definitions[letter]
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():   # as tries 8, 9: no decay on biases, norms, position
        (no_decay if parameter.ndim <= 1 or name == "position" else decay).append(parameter)
    model_optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": m["WEIGHT_DECAY"]},
                                         {"params": no_decay, "weight_decay": 0.0}],
                                        lr=m["SWA_LEARNING_RATE"])
    head_optimizer = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return model_optimizer, head_optimizer


def finetune_fold(letter, fold_number, fold_indices):
    m = definitions[letter]
    torch.manual_seed(SEED + fold_number)
    generator = torch.Generator().manual_seed(SEED + fold_number)
    training_indices = np.setdiff1d(np.arange(len(labels)), fold_indices)
    training_features = all_features[training_indices]                # also domain 0: labelled recordings
    training_labels = all_labels[training_indices]
    loss_function = m["make_loss_function"](training_labels)
    training_loader = DataLoader(TensorDataset(training_features, training_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    fold_loader = DataLoader(TensorDataset(all_features[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model, mean, std = load_base(letter, fold_number, fold_indices)
    domain_head = DomainHead().to(DEVICE)
    swa_model = AveragedModel(model)
    model_optimizer, head_optimizer = make_finetune_optimizers(letter, model, domain_head)
    domain_targets = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)
    total_steps, step = FINETUNE_EPOCHS * len(training_loader), 0
    history = {key: [] for key in ("lambda", "mask_loss", "domain_loss", "domain_accuracy",
                                   "held_out_accuracy")}

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        domain_head.train()
        sums = {"mask_loss": 0.0, "domain_loss": 0.0, "domain_correct": 0, "domain_total": 0}
        for spectrograms, targets in training_loader:
            strength = lambda_at(step / total_steps, LAMBDA_MAX[letter])
            raw, targets = m["mixup"](spectrograms.to(DEVICE), targets.to(DEVICE))   # as tries 8, 9: mix first
            inputs = m["augment_batch"](raw, mean, std)
            source = training_features[torch.randint(len(training_features), (DOMAIN_BATCH,), generator=generator)]
            target = test_features[torch.randint(len(test_features), (DOMAIN_BATCH,), generator=generator)]
            domain_inputs = m["augment_batch"](torch.cat((source, target)).to(DEVICE), mean, std)

            # two forward/backward passes, one optimiser step: the same gradients as one pass over
            # all 96 clips, but a 96-spectrogram pass needs 3.9 GB and runs 8x slower on the 4 GB GPU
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
        print(f"  {letter} epoch {epoch:02} | lambda {strength:.2f} | mask loss {history['mask_loss'][-1]:.4f} | "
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
# ## One member: 5 folds, results, figure
#
# `run_member` does, per fold: the domain gap of the original fold model, the fine-tuning, the domain gap of the fine-tuned SWA model, then predictions for the held-out fold (TTA) and the test set (TTA, and TTA + AdaBN; the latter goes into the ensemble). Each fold model is saved as a new file.
#
# `report_member` then prints:
# * **out of fold** (9000 labelled clips, TTA): the original member against its DANN version. Expect little change, as for C and D; a large drop would mean λ was too strong;
# * **domain gap**: the probe's AUC per fold, before and after (C: 0.852 → 0.720, D: 0.838 → 0.716);
# * **test set**: share predicted masked (labelled data: 51.2%), and test labels where the two versions disagree;
#
# and draws the training curves and the domain gap (saved as `<member>_dann_training.png`).


# %%
# ------------------------------------------------------------
# fine-tune all folds of one member; report it
# ------------------------------------------------------------
def run_member(letter):
    prefix = SPECTROGRAM_MEMBERS[letter][2]
    original_oof, _ = load_original(letter)
    result = {"out_of_fold": np.zeros(len(labels), dtype=np.float32), "gap_before": [], "gap_after": [],
              "histories": [], "test": {"swa_plain": [], "swa_tta": [], "swa_tta_adabn": []}}
    m = definitions[letter]
    print(f"\n==================== member {letter}: {FOLDS} folds x {FINETUNE_EPOCHS} epochs, SWA over epochs "
          f"{FINETUNE_SWA_START + 1}-{FINETUNE_EPOCHS}, lambda -> {LAMBDA_MAX[letter]}")
    for fold_number, fold_indices in enumerate(folds, start=1):
        print(f"\n{letter}, fold {fold_number}/{FOLDS}")
        held_out_features = all_features[fold_indices]
        original, mean, std = load_base(letter, fold_number, fold_indices)
        result["gap_before"].append(domain_gap(original, held_out_features, test_features, mean, std))
        del original

        averaged, domain_head, history, mean, std = finetune_fold(letter, fold_number, fold_indices)
        result["gap_after"].append(domain_gap(averaged, held_out_features, test_features, mean, std))
        result["histories"].append(history)

        torch.save({"swa_state": averaged.state_dict(), "domain_head_state": domain_head.state_dict(),
                    "mean": mean.cpu(), "std": std.cpu(), "fold_indices": fold_indices,
                    "architecture": SPECTROGRAM_MEMBERS[letter][1],
                    "base_model": f"{prefix}_fold_model_{fold_number}.pt",
                    "settings": {"epochs": FINETUNE_EPOCHS, "swa_start": FINETUNE_SWA_START,
                                 "lr": m["SWA_LEARNING_RATE"], "lambda_max": LAMBDA_MAX[letter],
                                 "domain_batch": DOMAIN_BATCH}},
                   OUTPUT_DIR / f"{prefix}_dann_fold_model_{fold_number}.pt")
        result["out_of_fold"][fold_indices] = m["predict_tta"](averaged, held_out_features, mean, std)
        result["test"]["swa_plain"].append(m["predict"](averaged, test_features, mean, std))
        result["test"]["swa_tta"].append(m["predict_tta"](averaged, test_features, mean, std))
        adapted = m["adapt_batchnorm"](averaged, test_features, mean, std)
        result["test"]["swa_tta_adabn"].append(m["predict_tta"](adapted, test_features, mean, std))

        fold_labels = labels[fold_indices]
        print(f"{letter}, fold {fold_number}: held-out accuracy (SWA, TTA) "
              f"{accuracy(original_oof[fold_indices], fold_labels):.4f} -> "
              f"{accuracy(result['out_of_fold'][fold_indices], fold_labels):.4f} | domain gap AUC "
              f"{result['gap_before'][-1]:.3f} -> {result['gap_after'][-1]:.3f} | {time.time() - start:.0f} s")
        del averaged, domain_head, adapted
        torch.cuda.empty_cache()
    result["test"] = {variant: np.mean(values, axis=0) for variant, values in result["test"].items()}
    return result


def report_member(letter, result):
    original_oof, original_test = load_original(letter)
    dann_test, out_of_fold = result["test"]["swa_tta_adabn"], result["out_of_fold"]
    print(f"\nmember {letter}                          OOF acc   OOF log loss   test masked (AdaBN)")
    print(f"  original                          {accuracy(original_oof, labels):.4f}   "
          f"{log_loss(original_oof, labels):.4f}         {np.mean(original_test >= 0.5):.3f}")
    print(f"  + DANN fine-tuning                {accuracy(out_of_fold, labels):.4f}   "
          f"{log_loss(out_of_fold, labels):.4f}         {np.mean(dann_test >= 0.5):.3f}")
    print(f"\ndomain gap of {letter} (probe AUC, held-out labelled clips vs test clips; 0.5 = indistinguishable)")
    for fold_number, (before, after) in enumerate(zip(result["gap_before"], result["gap_after"]), start=1):
        print(f"  fold {fold_number}: {before:.3f} -> {after:.3f}")
    print(f"  mean:   {np.mean(result['gap_before']):.3f} -> {np.mean(result['gap_after']):.3f}")
    disagree = (original_test >= 0.5) != (dann_test >= 0.5)
    print(f"\nthe two versions of {letter} disagree on {disagree.sum()} test clips "
          f"({np.sum(disagree & (dann_test >= 0.5))} DANN version says mask, "
          f"{np.sum(disagree & (dann_test < 0.5))} no mask)")

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.3), constrained_layout=True)
    epochs = np.arange(1, FINETUNE_EPOCHS + 1)
    for fold_number, history in enumerate(result["histories"], start=1):
        label = "per fold" if fold_number == 1 else None
        axes[0].plot(epochs, history["domain_accuracy"], color=ORANGE, alpha=0.7, label=label)
        axes[1].plot(epochs, history["held_out_accuracy"], color=BLUE, alpha=0.7, label=label)
    twin = axes[0].twinx()
    twin.plot(epochs, result["histories"][0]["lambda"], color=GRAY, linestyle="--", label="lambda")
    twin.set_ylabel("lambda", color=GRAY)
    axes[0].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
    axes[0].set_title(f"{letter}: domain head, share of clips placed in the right set")
    axes[0].set_ylabel("accuracy (training batches)")
    axes[1].axhline(accuracy(original_oof, labels), color=GRAY, linestyle="--",
                    label="original, out of fold (SWA, TTA)")
    axes[1].set_title(f"{letter}: held-out fold accuracy (current weights, no TTA)")
    for axis in axes[:2]:
        axis.set_xlabel("fine-tuning epoch")
        axis.axvline(FINETUNE_SWA_START + 0.5, color=GRAY, linewidth=0.8)
        axis.legend(frameon=False, loc="lower left")
    positions = np.arange(1, FOLDS + 1)
    axes[2].bar(positions - 0.2, result["gap_before"], width=0.4, color=GRAY, label="original")
    axes[2].bar(positions + 0.2, result["gap_after"], width=0.4, color=GREEN, label="after DANN")
    axes[2].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
    axes[2].set_ylim(0.4, 1.0)
    axes[2].set_xticks(positions)
    axes[2].set_xlabel("fold")
    axes[2].set_ylabel("probe AUC")
    axes[2].set_title(f"{letter}: domain gap, labelled vs test clips (0.5 = none)")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.grid(True, alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.savefig(OUTPUT_DIR / f"{SPECTROGRAM_MEMBERS[letter][2]}_dann_training.png", dpi=150)
    plt.show()


# %% [markdown]
# ## The ensemble and a submission
#
# `write_submission` builds the full ensemble with every other member in its newest version (its DANN file if it exists, otherwise the original; the versions used are printed), and this member once in its original version (the ensemble *before* it was fine-tuned, compared with the reference submission, which it should reproduce exactly) and once in its DANN version (the new submission). Printed: out-of-fold and test numbers of both, and the labels that change, by direction. The member's DANN predictions are saved first, with the same keys as DANN-C's and DANN-D's, so that the next member's ensemble picks them up.


# %%
# ------------------------------------------------------------
# full ensemble, newest versions; one submission
# ------------------------------------------------------------
def load_newest(letter):
    """(version, out-of-fold, AdaBN test) of a member: its DANN version if saved, else the original."""
    _, file, oof_key, test_key, dann_file = ENSEMBLE[letter]
    if (OUTPUT_DIR / dann_file).exists():
        saved = np.load(OUTPUT_DIR / dann_file)
        assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == list(test_names), letter
        return "DANN", saved["out_of_fold_swa"], saved["test_swa_tta_adabn"]
    return ("original", *load_original(letter))


def write_submission(letter, result):
    _, _, prefix, submission_name, reference_name = SPECTROGRAM_MEMBERS[letter]
    original_oof, original_test = load_original(letter)
    dann_test, out_of_fold = result["test"]["swa_tta_adabn"], result["out_of_fold"]
    others = {other: load_newest(other) for other in ENSEMBLE if other != letter}
    for other, (version, _, _) in others.items():
        print(f"  {ENSEMBLE[other][0]:<48} {version}")
    other_oof = [values for _, values, _ in others.values()]
    other_test = [values for _, _, values in others.values()]

    before_test = np.mean(other_test + [original_test], axis=0)
    before_oof = np.mean(other_oof + [original_oof], axis=0)
    ensemble_test = np.mean(other_test + [dann_test], axis=0)
    ensemble_oof = np.mean(other_oof + [out_of_fold], axis=0)
    submission = (ensemble_test >= 0.5).astype(int)
    before = (before_test >= 0.5).astype(int)
    reference_file = ROOT_DIR / reference_name
    if reference_file.exists():
        with reference_file.open(encoding="utf-8") as file:
            reference = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
        differing = int(np.sum(np.array([reference[name] for name in test_names]) != before))
        print(f"ensemble before fine-tuning {letter} vs {reference_name}: {differing} labels differ "
              + ("(reproduced exactly)" if differing == 0 else
                 "(WARNING: expected 0; were the members fine-tuned in a different order?)"))

    changed = submission != before
    print(f"\nensemble                                     OOF acc   OOF log loss   test masked")
    print(f"  before ({letter} original)                     {accuracy(before_oof, labels):.4f}   "
          f"{log_loss(before_oof, labels):.4f}         {before.mean():.3f}")
    print(f"  after  ({letter} with DANN, {submission_name})  {accuracy(ensemble_oof, labels):.4f}   "
          f"{log_loss(ensemble_oof, labels):.4f}         {submission.mean():.3f}")
    print(f"test labels changed: {changed.sum()} "
          f"({np.sum(changed & (submission == 1))} to mask, {np.sum(changed & (submission == 0))} to no mask)")

    np.savez(OUTPUT_DIR / f"{prefix}_dann_probabilities.npz", names=np.asarray(test_names), labels=labels,
             out_of_fold_swa=out_of_fold, **{f"test_{variant}": values for variant, values in result["test"].items()},
             domain_gap_before=np.asarray(result["gap_before"]), domain_gap_after=np.asarray(result["gap_after"]),
             ensemble_test=ensemble_test)
    with (ROOT_DIR / submission_name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, submission))
    print(f"saved {submission_name} and {prefix}_dann_probabilities.npz")


# %% [markdown]
# ## Run: B, then A
#
# For each member in `MEMBERS_TO_RUN`: fine-tune its 5 folds, report, and write its submission straight away, so `submission22.csv` (after B) exists even if the run stops during A. The results stay in `results` for inspection afterwards.


# %%
# ------------------------------------------------------------
# B -> submission22.csv, then A -> submission23.csv
# ------------------------------------------------------------
results = {}
start = time.time()
for letter in MEMBERS_TO_RUN:
    results[letter] = run_member(letter)
    report_member(letter, results[letter])
    write_submission(letter, results[letter])
    print(f"\nmember {letter} done after {(time.time() - start) / 3600:.1f} h")
