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



# ---------- paths and settings ----------
BASE = "original"            # C to start from: "original" (try 7b), "pseudo" (try 18) or "dann" (try 23)

# the repository root is the first folder (here or above) that holds train.txt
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission26.csv"          # A + pseudo-DANN-B + pseudo-DANN-C + DANN-D
PSEUDO_SOURCE_SUBMISSION = ROOT_DIR / "submissions" / "submission24.csv" # its ensemble gives the pseudo-labels (0.853)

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

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"





# ---------- load try 7b's definitions ----------
# to use exactly the same models, features and test-time augmentation as when a member was trained,
# the definitions of its training script
# runs the top part of another try's script so I get exactly the same model classes, augmentation and
# TTA. a bit hacky, but copying all that code again would be worse
def load_definitions(script_name):
    # run a training script's definition parts (everything above its end-of-definitions marker) in a
    # namespace
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    # everything above the marker line
    source = source[: source.index("# ===== end of definitions: everything below loads the data and trains =====")]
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


# ===== end of definitions: everything below loads the data and trains =====

# labelled clips (train.txt, then validation.txt) and the 3000 test clips, as loudness-normalized
# waveforms (as in try 7b)


# ---------- waveforms and folds ----------
start = time.time()
train_names, train_labels = c["read_manifest"](c["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = c["read_manifest"](c["VALIDATION_LABELS"], has_labels=True)
test_names, _ = c["read_manifest"](c["TEST_NAMES"], has_labels=False)


# every clip as a loudness-normalized waveform; SincNet needs no spectrogram
def load_waveforms(directory, names):
    audio = np.stack([c["load_audio"](directory / name) for name in names])
    return c["normalize_loudness"](torch.from_numpy(audio))


all_audio = torch.cat((load_waveforms(c["TRAIN_DIR"], train_names),
                       load_waveforms(c["VALIDATION_DIR"], validation_names)))
test_audio = load_waveforms(c["TEST_DIR"], test_names)
# print(test_audio.shape)  # should be (clips, 16000)
all_labels = torch.tensor(np.concatenate((train_labels, validation_labels)), dtype=torch.float32)
labels = all_labels.numpy()
folds = make_folds(labels)
print(f"labelled {tuple(all_audio.shape)}, test {tuple(test_audio.shape)} | {time.time() - start:.0f} s")


# Average the saved predictions of A, pseudo-DANN-B, DANN-C and DANN-D (with AdaBN); they must
# reproduce submission24.csv exactly. Then pick and balance the confident clips, as in try 17.


# ---------- member predictions; pseudo-labelled test clips ----------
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
# the ensemble over-predicts masks on the test set, so the two classes are balanced; an
# imbalance would teach the model to predict even more masks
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





# ---------- DANN building blocks and the domain-gap probe ----------
# domain-adversarial training (DANN)
# the whole DANN trick: forward = identity, backward = gradient * -lambda.
# so the feature extractor gets pushed to make the domain head WRONG. took me a while before
# this made sense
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
# small classifier: is this a labelled clip or a test clip? only used while training
class DomainHead(nn.Module):
    def __init__(self, inputs=512, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


# same as the model's forward pass but it stops before the head; the domain head needs this vector
def embed(model, audio):
    # C's forward pass up to its mean + std pooling: (batch, 512)
    if audio.dim() == 2:
        audio = audio.unsqueeze(1)
    features = model.blocks(model.after_sinc(model.sinc(audio)))
    return torch.cat((features.mean(dim=2), features.std(dim=2)), dim=1)


def embeddings(model, audio):
    # vars:
    #   chunks = embeddings of every batch, glued together at the end
    model.eval()
    chunks = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(audio), batch_size=BATCH_SIZE, shuffle=False):
            chunks.append(embed(model, batch.to(DEVICE)).cpu())
    return torch.cat(chunks)


# lambda(p) = LAMBDA_MAX (2 / (1 + exp(-10 p)) - 1), p = training progress 0..1.
# starts at 0 because the domain head is random at first (gradient = noise)
def lambda_at(progress):
    # DANN schedule: 0 at the start, LAMBDA_MAX at the end, steepest early
    return LAMBDA_MAX * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


# AUC = chance that a random positive gets a higher score than a random negative.
# computed from ranks (mann-whitney), so no sklearn needed here
def auc(scores, positive):
    # area under the ROC curve (Mann-Whitney), positive = boolean array
    # vars:
    #   rk = rank of every score, 1 = lowest
    #   n_pos = number of positives
    #   n_neg = number of negatives
    rk = np.argsort(np.argsort(scores)) + 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    # Mann-Whitney U / (n+ n-)
    return float((rk[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# did DANN work? train a fresh logistic regression to tell labelled from test clips on the embeddings.
# 0.5 = can't tell them apart (good), 1.0 = totally different. the domain head itself is a bad judge,
# it's trained against the network
def domain_gap(model, source_audio, target_audio):
    # AUC of a fresh logistic regression telling source from target embeddings (held-out halves)
    # vars:
    #   src_emb = embeddings of held-out labelled clips
    #   tgt_emb = embeddings of test clips
    #   gen = random generator for the shuffles
    #   hs = half of the labelled ones
    #   ht = half of the test ones
    #   x_fit = embeddings the probe is trained on
    #   y_fit = target: 0 for a labelled clip, 1 for a test clip
    #   x_eval = the other halves, only used to score the probe
    #   y_eval = true set of each x_eval row
    #   mu = mean of every feature (from x_fit)
    #   sd = std of every feature
    #   opt = adam for the probe
    #   loss_fn = weighted BCE so both sets count the same
    src_emb, tgt_emb = embeddings(model, source_audio), embeddings(model, target_audio)
    gen = torch.Generator()
    src_emb, tgt_emb = src_emb[torch.randperm(len(src_emb), generator=gen)], \
        tgt_emb[torch.randperm(len(tgt_emb), generator=gen)]
    hs, ht = len(src_emb) // 2, len(tgt_emb) // 2
    x_fit = torch.cat((src_emb[:hs], tgt_emb[:ht]))
    # print(x_fit.shape)
    y_fit = torch.cat((torch.zeros(hs), torch.ones(ht)))
    x_eval = torch.cat((src_emb[hs:], tgt_emb[ht:]))
    y_eval = np.concatenate((np.zeros(len(src_emb) - hs), np.ones(len(tgt_emb) - ht))).astype(bool)
    mu, sd = x_fit.mean(0), x_fit.std(0).clamp_min(1e-5)
    x_fit, x_eval = (x_fit - mu) / sd, (x_eval - mu) / sd
    probe = nn.Linear(x_fit.shape[1], 1)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    # both sets count equally
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(hs / ht))
    for _ in range(PROBE_STEPS):
        opt.zero_grad()
        loss_fn(probe(x_fit).squeeze(1), y_fit).backward()
        opt.step()
    with torch.no_grad():
        return auc(probe(x_eval).squeeze(1).numpy(), y_eval)


def accuracy(probabilities, truth):
    return float(np.mean((probabilities >= 0.5) == truth))


def log_loss(probabilities, truth):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)  # avoid log(0)
    return float(-np.mean(truth * np.log(probabilities) + (1 - truth) * np.log(1 - probabilities)))


def load_base(fold_number, fold_indices):
    # C's saved fold model (original, pseudo or DANN, per BASE)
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
    # check: head(embed(x)) must be exactly model(x)
    assert torch.allclose(check_model.head(embed(check_model, check_audio)).squeeze(1),
                          check_model(check_audio), atol=1e-5)
del check_model
print("embed + head == forward: ok")


# each step: augmentation + mixup on a labelled + pseudo-labelled batch (mask loss), and
# augmentation on DOMAIN_BATCH training clips of this fold + DOMAIN_BATCH test clips (domain loss)


# ---------- pseudo-labels + DANN fine-tuning of one fold model ----------
def make_finetune_optimizers(model, domain_head):
    # vars:
    #   with_wd = weight matrices, they get weight decay
    #   no_wd = biases, norms, sinc cutoffs: no weight decay
    #   p = one parameter tensor
    #   opt_model = AdamW for the network
    #   opt_head = Adam for the domain head (it's new, so higher lr)
    with_wd, no_wd = [], []
    for name, p in model.named_parameters():   # as try 7b: no decay on biases, norms, sinc cutoffs
        # (decay on the sinc cutoffs would pull them all towards 0 Hz)
        (no_wd if p.ndim <= 1 or name.startswith("sinc.") else with_wd).append(p)
    opt_model = torch.optim.AdamW([{"params": with_wd, "weight_decay": WEIGHT_DECAY},
                                         {"params": no_wd, "weight_decay": 0.0}], lr=FINETUNE_LR)
    opt_head = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return opt_model, opt_head


# one fold: start from the trained model and fine-tune with mask loss + reversed domain loss,
# then average the last epochs (swa again)
def finetune_fold(fold_number, fold_indices):
    # vars:
    #   gen = random generator for the domain batches
    #   train_idx = labelled clips NOT in this fold
    #   src_audio = their audio = domain 0
    #   train_audio = labelled (+ pseudo-labelled) clips for the mask loss
    #   train_labels = their labels (the pseudo ones are the ensemble's guesses)
    #   loss_fn = class-weighted BCE
    #   train_loader = batches for the mask loss
    #   val_loader = the held-out fold, only for checking
    #   dom_y = 0 for labelled clips, 1 for test clips
    #   n_steps = steps of the whole fine-tuning, for the lambda schedule
    #   lam = current lambda of the gradient reversal
    #   src = random labelled clips for the domain loss
    #   tgt = random test clips for the domain loss
    #   dom_audio = src + tgt, augmented
    #   emb = embeddings of the mask batch and the domain batch together
    #   mask_out = mask / no mask logits
    #   dom_out = labelled / test logits, after the reversal
    #   hist = numbers for the plots
    #   running = running sums for one epoch
    gen = torch.Generator()
    train_idx = np.setdiff1d(np.arange(len(labels)), fold_indices)
    src_audio = all_audio[train_idx]                       # domain 0: labelled recordings
    train_audio = torch.cat((src_audio, pseudo_audio))         # mask loss: + pseudo-labelled
    train_labels = torch.cat((all_labels[train_idx], pseudo_labels))
    loss_fn = make_loss_function(train_labels)
    train_loader = DataLoader(TensorDataset(train_audio, train_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = load_base(fold_number, fold_indices)
    domain_head = DomainHead().to(DEVICE)
    # SWA (stochastic weight averaging): at a constant learning rate the weights keep moving around
    # a good region
    swa_model = AveragedModel(model)  # keeps the running average of the weights
    model_optimizer, head_optimizer = make_finetune_optimizers(model, domain_head)
    dom_y = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)
    n_steps, step = FINETUNE_EPOCHS * len(train_loader), 0
    hist = {key: [] for key in ("lambda", "mask_loss", "domain_loss", "domain_accuracy",
                                   "held_out_accuracy")}

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        domain_head.train()
        running = {"mask_loss": 0.0, "domain_loss": 0.0, "domain_correct": 0, "domain_total": 0}
        for audio, targets in train_loader:
            lam = lambda_at(step / n_steps)
            audio, targets = mixup(augment_batch(audio.to(DEVICE)), targets.to(DEVICE))   # as try 7b
            src = src_audio[torch.randint(len(src_audio), (DOMAIN_BATCH,), generator=gen)]
            tgt = test_audio[torch.randint(len(test_audio), (DOMAIN_BATCH,), generator=gen)]
            dom_audio = augment_batch(torch.cat((src, tgt)).to(DEVICE))

            emb = embed(model, torch.cat((audio, dom_audio)))
            mask_out = model.head(emb[: len(targets)]).squeeze(1)
            # only the domain clips go through the reversal
            dom_out = domain_head(GradientReversal.apply(emb[len(targets):], lam))
            mask_loss = loss_fn(mask_out, targets)
            domain_loss = F.binary_cross_entropy_with_logits(dom_out, dom_y)

            model_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            # one backward pass; the reversal flips the domain loss's push on the network
            (mask_loss + domain_loss).backward()
            # limits the size of the gradient, against unstable steps
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            model_optimizer.step()
            head_optimizer.step()

            step += 1
            running["mask_loss"] += mask_loss.item()
            running["domain_loss"] += domain_loss.item()
            running["domain_correct"] += ((dom_out >= 0) == dom_y.bool()).sum().item()
            running["domain_total"] += len(dom_y)
        if epoch > FINETUNE_SWA_START:
            swa_model.update_parameters(model)  # add this epoch's weights to the average

        _, held_out_accuracy = evaluate(model, val_loader, loss_fn)
        hist["lambda"].append(lam)
        hist["mask_loss"].append(running["mask_loss"] / len(train_loader))
        hist["domain_loss"].append(running["domain_loss"] / len(train_loader))
        hist["domain_accuracy"].append(running["domain_correct"] / running["domain_total"])
        hist["held_out_accuracy"].append(held_out_accuracy)
        print(f"  epoch {epoch:02} | lambda {lam:.2f} | mask loss {hist['mask_loss'][-1]:.4f} | "
              f"domain loss {hist['domain_loss'][-1]:.3f}, head right {hist['domain_accuracy'][-1]:.1%} | "
              f"held-out acc {held_out_accuracy:.4f} | {time.time() - start:.0f} s"
              + ("  [averaging]" if epoch > FINETUNE_SWA_START else ""))

    # SWA model: averaged weights, BatchNorm statistics on the clean training clips (as try 7b)
    update_bn(DataLoader(TensorDataset(train_audio), batch_size=BATCH_SIZE, shuffle=False),
              swa_model, device=DEVICE)
    averaged = swa_model.module
    averaged.eval()
    return averaged, domain_head, hist


# Per fold: the domain gap before, the fine-tuning, the gap after, then predictions for the
# held-out fold (TTA) and the test set (TTA, and TTA + AdaBN for the ensemble)


# ---------- fine-tune all 5 folds ----------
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


# Out-of-fold scores of every version of this member, its domain gap before and after per fold,
# and the test clips each version disagrees on (pseudo-labelled clips counted separately).


# ---------- original C, DANN-C, pseudo-C, pseudo-DANN-C ----------
new_test = test_new["swa_tta_adabn"]
versions = {"original C (try 7b)": members["C"], "DANN-C (try 23)": members["C-DANN"],
            "pseudo-C (try 18)": members["C-PSEUDO"], "pseudo-DANN-C (this script)": (out_of_fold, new_test)}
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



# ---------- figure: domain head accuracy, held-out accuracy, domain gap ----------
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
plt.close("all")
# submission26.csv = A + pseudo-DANN-B + pseudo-DANN-C + DANN-D, 1/4 each, with AdaBN, compared
# with the same ensemble with DANN-C


# ---------- A + pseudo-DANN-B + pseudo-DANN-C + DANN-D, submission26.csv ----------
a_key = "A-PSEUDO-DANN" if "A-PSEUDO-DANN" in members else "A"
compare_file = ROOT_DIR / "submissions" / ("submission25.csv" if a_key == "A-PSEUDO-DANN" else "submission24.csv")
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
