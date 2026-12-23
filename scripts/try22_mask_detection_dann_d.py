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
# the repository root is the first folder (here or above) that holds train.txt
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
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission20.csv"         # A + B + C + DANN-D, with AdaBN
REFERENCE_SUBMISSION = ROOT_DIR / "submissions" / "submission17.csv"    # A + B + C + pseudo D, with AdaBN, 0.843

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

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"




# ---------- load try 17's definitions ----------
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


d = load_definitions(D_SCRIPT)
SincNet, augment_batch, mixup = d["SincNet"], d["augment_batch"], d["mixup"]
predict, predict_tta, adapt_batchnorm = d["predict"], d["predict_tta"], d["adapt_batchnorm"]
evaluate, make_loss_function, make_folds = d["evaluate"], d["make_loss_function"], d["make_folds"]
BATCH_SIZE, GRAD_CLIP, WEIGHT_DECAY, DEVICE = d["BATCH_SIZE"], d["GRAD_CLIP"], d["WEIGHT_DECAY"], d["DEVICE"]
print(f"device {DEVICE}, batch {BATCH_SIZE} labelled + {2 * DOMAIN_BATCH} domain clips, "
      f"TTA views {d['TTA_VIEWS']}")


# ===== end of definitions: everything below loads the data and trains =====

# labelled clips in the order train.txt, then validation.txt, as loudness-normalized waveforms


# ---------- waveforms, folds, pseudo-labels ----------
start = time.time()
train_names, train_labels = d["read_manifest"](d["TRAIN_LABELS"], has_labels=True)
validation_names, validation_labels = d["read_manifest"](d["VALIDATION_LABELS"], has_labels=True)
test_names, _ = d["read_manifest"](d["TEST_NAMES"], has_labels=False)


# every clip as a loudness-normalized waveform; SincNet needs no spectrogram
def load_waveforms(directory, names):
    audio = np.stack([d["load_audio"](directory / name) for name in names])
    return d["normalize_loudness"](torch.from_numpy(audio))


all_audio = torch.cat((load_waveforms(d["TRAIN_DIR"], train_names),
                       load_waveforms(d["VALIDATION_DIR"], validation_names)))
test_audio = load_waveforms(d["TEST_DIR"], test_names)
# print(test_audio.shape)  # should be (clips, 16000)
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


# the embedding the domain head reads: D's forward pass up to the attentive pooling
# same as the model's forward pass but it stops before the head; the domain head needs this vector
def embed(model, audio):
    # D's forward pass up to the attentive statistics pooling: (batch, 512)
    # vars:
    #   emb = the pooled embedding, the vector right before the classifier head
    if audio.dim() == 2:
        audio = audio.unsqueeze(1)
    emb, _ = model.pooling(model.blocks(model.after_sinc(model.sinc(audio))))
    return emb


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
    # check: head(embed(x)) must be exactly model(x)
    assert torch.allclose(check_model.head(embed(check_model, check_audio)).squeeze(1),
                          check_model(check_audio), atol=1e-5)
del check_model
print("embed + head == forward: ok")


# each step: augmentation + mixup on a labelled + pseudo-labelled batch (mask loss), and
# augmentation on DOMAIN_BATCH training clips of this fold + DOMAIN_BATCH test clips (domain loss)


# ---------- DANN fine-tuning of one fold model ----------
def make_finetune_optimizers(model, domain_head):
    # vars:
    #   with_wd = weight matrices, they get weight decay
    #   no_wd = biases, norms, sinc cutoffs: no weight decay
    #   p = one parameter tensor
    #   opt_model = AdamW for the network
    #   opt_head = Adam for the domain head (it's new, so higher lr)
    with_wd, no_wd = [], []
    for name, p in model.named_parameters():   # as try 17: no decay on biases, norms, sinc cutoffs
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
    src_audio = all_audio[train_idx]                       # domain 0: training recordings
    train_audio = torch.cat((src_audio, pseudo_audio))
    train_labels = torch.cat((all_labels[train_idx], pseudo_labels))
    loss_fn = make_loss_function(train_labels)
    train_loader = DataLoader(TensorDataset(train_audio, train_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(all_audio[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = load_pseudo_d(fold_number, fold_indices)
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
            audio, targets = mixup(augment_batch(audio.to(DEVICE)), targets.to(DEVICE))
            # random training clips (domain 0) and test clips (domain 1); no labels are needed for these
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

    # SWA model: averaged weights, BatchNorm statistics on the clean training clips (as try 17)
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
print(f"{FOLDS} folds x {FINETUNE_EPOCHS} epochs, SWA over epochs {FINETUNE_SWA_START + 1}-{FINETUNE_EPOCHS}, "
      f"lambda -> {LAMBDA_MAX}")

for fold_number, fold_indices in enumerate(folds, start=1):
    print(f"\nfold {fold_number}/{FOLDS}")
    held_out_audio = all_audio[fold_indices]
    original = load_pseudo_d(fold_number, fold_indices)
    # the gap of try 17's D, before fine-tuning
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


# Out-of-fold accuracy before and after (a large drop would mean lambda is too strong), the
# domain gap per fold before and after, and the test labels that change


# ---------- DANN-D against try 17's D ----------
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
plt.close("all")
# A, B and C as in submission 17, D replaced by DANN-D, 1/4 each, all with AdaBN. The saved
# members must first reproduce submission17.csv exactly.


# ---------- A + B + C + DANN-D, submission20.csv ----------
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
