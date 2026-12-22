# try 25: member B (try 9's CNN + transformer) fine-tuned with pseudo-labels and DANN together, the
# combination member D has
# run: python scripts/try25_mask_detection_pseudo_dann_b.py

import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window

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



# ------------------------------------------------------------
# paths and settings
# ------------------------------------------------------------
BASE = "original"            # B to start from: "original" (try 9) or "dann" (try 24's DANN-B)

# the repository root is the first folder (here or above) that holds train.txt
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission24.csv"          # A + pseudo-DANN-B + DANN-C + DANN-D
PSEUDO_SOURCE_SUBMISSION = ROOT_DIR / "submissions" / "submission21.csv" # its ensemble gives the pseudo-labels (0.852)
COMPARE_SUBMISSION = ROOT_DIR / "submissions" / "submission22.csv"       # A + DANN-B + DANN-C + DANN-D (0.850)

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

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"





# ------------------------------------------------------------
# load try 9's definitions
# ------------------------------------------------------------
# to use exactly the same models, features and test-time augmentation as when a member was trained,
# the definitions of its training script
def load_definitions(script_name):
    # run a training script's definition parts (everything above its end-of-definitions marker) in a
    # namespace
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    # everything above the marker line
    source = source[: source.index("# ===== end of definitions: everything below loads the data and trains =====")]
    namespace = {"__name__": f"definitions of {script_name}"}
    exec(compile(source, script_name, "exec"), namespace)
    return namespace


m = load_definitions(B_SCRIPT)
DEVICE, BATCH_SIZE = m["DEVICE"], m["BATCH_SIZE"]
print(f"B: MaskTransformer, weight decay {m['WEIGHT_DECAY']}, gradient clip {m['GRAD_CLIP']}, "
      f"learning rate {m['SWA_LEARNING_RATE']}; base: {BASE} ({BASE_FOLD_MODEL}); device {DEVICE}")


# 128-band log-mel spectrograms minus each clip's mean log power (as load_split in tries 4-9):
# labelled clips (train.txt, then validation.txt), then the 3000 test clips


# ------------------------------------------------------------
# spectrograms and folds
# ------------------------------------------------------------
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


# Average the saved predictions of A, B, DANN-C and DANN-D (with AdaBN); they must reproduce
# submission21.csv exactly. Then pick and balance the confident clips, as in try 17.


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
# the ensemble over-predicts masks on the test set, so the two classes are balanced; an
# imbalance would teach the model to predict even more masks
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





# ------------------------------------------------------------
# DANN building blocks and the domain-gap probe
# ------------------------------------------------------------
# domain-adversarial training (DANN, Ganin & Lempitsky 2015)
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(context, inputs, strength):
        context.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(context, gradient):
        # reversed and scaled; no gradient for the strength itself
        return -context.strength * gradient, None


# a small network from the embedding to one logit: P(test clip)
class DomainHead(nn.Module):
    def __init__(self, inputs=128, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


def embed(model, inputs):
    # B's forward pass up to the attention pooling: (batch, 128)
    features = model.frontend(inputs)                              # (batch, C, bands, steps)
    tokens = features.flatten(1, 2).transpose(1, 2)
    tokens = model.encoder(model.project(tokens) + model.position)
    pooled, _ = model.pool(tokens)
    return pooled


def classify(model, embedding):
    # the rest of B's forward pass: embedding -> logit
    return model.head(embedding).squeeze(1)


def embeddings(model, features, mean, std):
    model.eval()
    values = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(features), batch_size=BATCH_SIZE, shuffle=False):
            values.append(embed(model, (batch.to(DEVICE) - mean) / std).cpu())
    return torch.cat(values)


# lambda(p) = LAMBDA_MAX (2 / (1 + exp(-10 p)) - 1), p = training progress in [0, 1]: it starts
# at 0 so the new domain head first learns to separate the sets, then rises
def lambda_at(progress):
    # DANN schedule: 0 at the start, LAMBDA_MAX at the end, steepest early
    return LAMBDA_MAX * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


def auc(scores, positive):
    # area under the ROC curve (Mann-Whitney), positive = boolean array
    ranks = np.argsort(np.argsort(scores)) + 1
    n_positive, n_negative = positive.sum(), (~positive).sum()
    # Mann-Whitney U / (n+ n-)
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


# the domain gap: a fresh logistic regression on the frozen embeddings, fitted on half of the
# held-out training clips and half of the test clips, scored (AUC) on the other halves
def domain_gap(model, source_features, target_features, mean, std):
    # AUC of a fresh logistic regression telling source from target embeddings (held-out halves)
    source = embeddings(model, source_features, mean, std)
    target = embeddings(model, target_features, mean, std)
    generator = torch.Generator()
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
    # both sets count equally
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
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)  # avoid log(0)
    return float(-np.mean(truth * np.log(probabilities) + (1 - truth) * np.log(1 - probabilities)))


def load_base(fold_number, fold_indices):
    # B's saved fold model (original or DANN, per BASE) and the fold's per-band normalisation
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


# each step: augmentation + mixup on a labelled + pseudo-labelled batch (mask loss), and
# augmentation on DOMAIN_BATCH training clips of this fold + DOMAIN_BATCH test clips (domain loss)


# ------------------------------------------------------------
# pseudo-labels + DANN fine-tuning of one fold model
# ------------------------------------------------------------
def make_finetune_optimizers(model, domain_head):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():   # as try 9: no decay on biases, norms, position
        # biases, norm weights and the position embedding are not decayed
        (no_decay if parameter.ndim <= 1 or name == "position" else decay).append(parameter)
    model_optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": m["WEIGHT_DECAY"]},
                                         {"params": no_decay, "weight_decay": 0.0}],
                                        lr=m["SWA_LEARNING_RATE"])
    head_optimizer = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return model_optimizer, head_optimizer


def finetune_fold(fold_number, fold_indices):
    generator = torch.Generator()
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
    # SWA (stochastic weight averaging): at a constant learning rate the weights keep moving around
    # a good region
    swa_model = AveragedModel(model)  # keeps the running average of the weights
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
            swa_model.update_parameters(model)  # add this epoch's weights to the average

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


# Per fold: the domain gap before, the fine-tuning, the gap after, then predictions for the
# held-out fold (TTA) and the test set (TTA, and TTA + AdaBN for the ensemble)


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


# Out-of-fold scores of every version of this member, its domain gap before and after per fold,
# and the test clips each version disagrees on (pseudo-labelled clips counted separately).


# ------------------------------------------------------------
# original B, DANN-B, pseudo-DANN-B
# ------------------------------------------------------------
new_test = test_new["swa_tta_adabn"]
versions = {"original B (try 9)": members["B"], "DANN-B (try 24)": members["B-DANN"],
            "pseudo-DANN-B (this script)": (out_of_fold, new_test)}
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
plt.close("all")
# submission24.csv = A + pseudo-DANN-B + DANN-C + DANN-D, 1/4 each, with AdaBN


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
