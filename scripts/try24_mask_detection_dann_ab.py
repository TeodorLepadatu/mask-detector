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
MEMBERS_TO_RUN = ["B", "A"]  # in this order; ["A"] alone continues after an interrupted run

# the repository root is the first folder (here or above) that holds train.txt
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

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"





# ---------- load the members' training definitions ----------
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


definitions = {letter: load_definitions(SPECTROGRAM_MEMBERS[letter][0]) for letter in SPECTROGRAM_MEMBERS}
DEVICE = definitions["B"]["DEVICE"]
BATCH_SIZE = definitions["B"]["BATCH_SIZE"]
for letter, m in definitions.items():
    assert m["BATCH_SIZE"] == BATCH_SIZE and m["MEL_BINS"] == definitions["B"]["MEL_BINS"]
    print(f"member {letter}: {SPECTROGRAM_MEMBERS[letter][1]} from {SPECTROGRAM_MEMBERS[letter][0]}; "
          f"weight decay {m['WEIGHT_DECAY']}, gradient clip {m['GRAD_CLIP']}, "
          f"learning rate {m['SWA_LEARNING_RATE']}, lambda max {LAMBDA_MAX[letter]}")
print(f"device {DEVICE}")


# 128-band log-mel spectrograms minus each clip's mean log power (as load_split in tries 4-9):
# labelled clips (train.txt, then validation.txt), then the 3000 test clips


# ---------- spectrograms and folds (shared by both members) ----------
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
    def __init__(self, inputs=128, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU(0.01, inplace=True),
                                    nn.Linear(hidden, 1))

    def forward(self, embedding):
        return self.layers(embedding).squeeze(1)


# the embedding the domain head reads: for B, the 128 numbers after the attention pooling;
# for A, the 128 numbers of the CNN's hidden layer (both right before the last dropout + linear)
# same as the model's forward pass but it stops before the head; the domain head needs this vector
def embed(model, inputs):
    # A member's forward pass up to the embedding: (batch, 128)
    # vars:
    #   emb = the pooled embedding, the vector right before the classifier head
    if type(model).__name__ == "MaskTransformer":
        features = model.frontend(inputs)                          # (batch, C, bands, steps)
        tokens = features.flatten(1, 2).transpose(1, 2)
        tokens = model.encoder(model.project(tokens) + model.position)
        emb, _ = model.pool(tokens)
        return emb
    return model.classifier[:3](model.features(inputs))            # MaskCNN: flatten, linear, activation


def classify(model, embedding):
    # the rest of the forward pass: embedding -> logit
    if type(model).__name__ == "MaskTransformer":
        return model.head(embedding).squeeze(1)
    return model.classifier[3:](embedding).squeeze(1)              # MaskCNN: dropout, linear


def embeddings(model, features, mean, std):
    # vars:
    #   chunks = embeddings of every batch, glued together at the end
    model.eval()
    chunks = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(features), batch_size=BATCH_SIZE, shuffle=False):
            chunks.append(embed(model, (batch.to(DEVICE) - mean) / std).cpu())
    return torch.cat(chunks)


# starts at 0 because the domain head is
# random at the beginning and its gradient is just noise
def lambda_at(progress, lambda_max):
    # DANN schedule: 0 at the start, lambda_max at the end, steepest early
    return lambda_max * (2.0 / (1.0 + np.exp(-LAMBDA_GAMMA * progress)) - 1.0)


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
def domain_gap(model, source_features, target_features, mean, std):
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
    #   opt = adam for the probe
    #   loss_fn = weighted BCE so both sets count the same
    src_emb = embeddings(model, source_features, mean, std)
    tgt_emb = embeddings(model, target_features, mean, std)
    gen = torch.Generator()
    src_emb, tgt_emb = src_emb[torch.randperm(len(src_emb), generator=gen)], \
        tgt_emb[torch.randperm(len(tgt_emb), generator=gen)]
    hs, ht = len(src_emb) // 2, len(tgt_emb) // 2
    x_fit = torch.cat((src_emb[:hs], tgt_emb[:ht]))
    # print(x_fit.shape)
    y_fit = torch.cat((torch.zeros(hs), torch.ones(ht)))
    x_eval = torch.cat((src_emb[hs:], tgt_emb[ht:]))
    y_eval = np.concatenate((np.zeros(len(src_emb) - hs), np.ones(len(tgt_emb) - ht))).astype(bool)
    center, scale = x_fit.mean(0), x_fit.std(0).clamp_min(1e-5)
    x_fit, x_eval = (x_fit - center) / scale, (x_eval - center) / scale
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


def load_base(letter, fold_number, fold_indices):
    # A member's saved SWA fold model and the fold's per-band normalisation
    _, model_class, prefix, _, _ = SPECTROGRAM_MEMBERS[letter]
    checkpoint = torch.load(OUTPUT_DIR / f"{prefix}_fold_model_{fold_number}.pt", map_location="cpu",
                            weights_only=False)
    assert np.array_equal(checkpoint["fold_indices"], fold_indices), f"{letter}: folds differ"
    assert checkpoint["architecture"] == model_class
    model = definitions[letter][model_class]().to(DEVICE)
    model.load_state_dict(checkpoint["swa_state"])
    return model, checkpoint["mean"].to(DEVICE), checkpoint["std"].to(DEVICE)


def load_original(letter):
    # (out-of-fold, AdaBN test) predictions of a member's original version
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


# each step: augmentation + mixup on a labelled + pseudo-labelled batch (mask loss), and
# augmentation on DOMAIN_BATCH training clips of this fold + DOMAIN_BATCH test clips (domain loss)


# ---------- DANN fine-tuning of one fold model ----------
def make_finetune_optimizers(letter, model, domain_head):
    # vars:
    #   with_wd = weight matrices, they get weight decay
    #   no_wd = biases, norms, sinc cutoffs: no weight decay
    #   p = one parameter tensor
    #   opt_model = AdamW for the network
    #   opt_head = Adam for the domain head (it's new, so higher lr)
    m = definitions[letter]
    with_wd, no_wd = [], []
    for name, p in model.named_parameters():   # as tries 8, 9: no decay on biases, norms, position
        # biases, norm weights and the position embedding are not decayed
        (no_wd if p.ndim <= 1 or name == "position" else with_wd).append(p)
    opt_model = torch.optim.AdamW([{"params": with_wd, "weight_decay": m["WEIGHT_DECAY"]},
                                         {"params": no_wd, "weight_decay": 0.0}],
                                        lr=m["SWA_LEARNING_RATE"])
    opt_head = torch.optim.Adam(domain_head.parameters(), lr=DOMAIN_HEAD_LR)
    return opt_model, opt_head


# one fold: start from the trained model and fine-tune with mask loss + reversed domain loss,
# then average the last epochs (swa again)
def finetune_fold(letter, fold_number, fold_indices):
    # vars:
    #   gen = random generator for the domain batches
    #   train_idx = labelled clips NOT in this fold
    #   train_labels = their labels (the pseudo ones are the ensemble's guesses)
    #   loss_fn = class-weighted BCE
    #   train_loader = batches for the mask loss
    #   val_loader = the held-out fold, only for checking
    #   dom_y = 0 for labelled clips, 1 for test clips
    #   n_steps = steps of the whole fine-tuning, for the lambda schedule
    #   lam = current lambda of the gradient reversal
    #   src = random labelled clips for the domain loss
    #   tgt = random test clips for the domain loss
    #   dom_out = labelled / test logits, after the reversal
    #   hist = numbers for the plots
    #   running = running sums for one epoch
    m = definitions[letter]
    gen = torch.Generator()
    train_idx = np.setdiff1d(np.arange(len(labels)), fold_indices)
    training_features = all_features[train_idx]                # also domain 0: labelled recordings
    train_labels = all_labels[train_idx]
    loss_fn = m["make_loss_function"](train_labels)
    train_loader = DataLoader(TensorDataset(training_features, train_labels),
                                 batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(all_features[fold_indices], all_labels[fold_indices]),
                             batch_size=BATCH_SIZE, shuffle=False)

    model, mean, std = load_base(letter, fold_number, fold_indices)
    domain_head = DomainHead().to(DEVICE)
    # SWA (stochastic weight averaging): at a constant learning rate the weights keep moving around
    # a good region
    swa_model = AveragedModel(model)  # keeps the running average of the weights
    model_optimizer, head_optimizer = make_finetune_optimizers(letter, model, domain_head)
    dom_y = torch.cat((torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH))).to(DEVICE)
    n_steps, step = FINETUNE_EPOCHS * len(train_loader), 0
    hist = {key: [] for key in ("lambda", "mask_loss", "domain_loss", "domain_accuracy",
                                   "held_out_accuracy")}

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        domain_head.train()
        running = {"mask_loss": 0.0, "domain_loss": 0.0, "domain_correct": 0, "domain_total": 0}
        for spectrograms, targets in train_loader:
            lam = lambda_at(step / n_steps, LAMBDA_MAX[letter])
            raw, targets = m["mixup"](spectrograms.to(DEVICE), targets.to(DEVICE))   # as tries 8, 9: mix first
            inputs = m["augment_batch"](raw, mean, std)
            src = training_features[torch.randint(len(training_features), (DOMAIN_BATCH,), generator=gen)]
            tgt = test_features[torch.randint(len(test_features), (DOMAIN_BATCH,), generator=gen)]
            domain_inputs = m["augment_batch"](torch.cat((src, tgt)).to(DEVICE), mean, std)

            # two forward/backward passes, one optimiser step: the same gradients as one pass over
            # all 96 clips, but a 96-spectrogram pass needs 3.9 GB and runs 8x slower on the 4 GB GPU
            model_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            mask_loss = loss_fn(classify(model, embed(model, inputs)), targets)
            # two passes per step (labelled batch, then domain batch) whose gradients add up before one
            # optimizer step: the same gradients as one pass over all clips, with less GPU memory
            mask_loss.backward()
            dom_out = domain_head(GradientReversal.apply(embed(model, domain_inputs), lam))
            domain_loss = F.binary_cross_entropy_with_logits(dom_out, dom_y)
            domain_loss.backward()
            if m["GRAD_CLIP"]:
                nn.utils.clip_grad_norm_(model.parameters(), m["GRAD_CLIP"])
            model_optimizer.step()
            head_optimizer.step()

            step += 1
            running["mask_loss"] += mask_loss.item()
            running["domain_loss"] += domain_loss.item()
            running["domain_correct"] += ((dom_out >= 0) == dom_y.bool()).sum().item()
            running["domain_total"] += len(dom_y)
        if epoch > FINETUNE_SWA_START:
            swa_model.update_parameters(model)  # add this epoch's weights to the average

        _, held_out_accuracy, _ = m["evaluate"](model, val_loader, loss_fn, mean, std)
        hist["lambda"].append(lam)
        hist["mask_loss"].append(running["mask_loss"] / len(train_loader))
        hist["domain_loss"].append(running["domain_loss"] / len(train_loader))
        hist["domain_accuracy"].append(running["domain_correct"] / running["domain_total"])
        hist["held_out_accuracy"].append(held_out_accuracy)
        print(f"  {letter} epoch {epoch:02} | lambda {lam:.2f} | mask loss {hist['mask_loss'][-1]:.4f} | "
              f"domain loss {hist['domain_loss'][-1]:.3f}, head right {hist['domain_accuracy'][-1]:.1%} | "
              f"held-out acc {held_out_accuracy:.4f} | {time.time() - start:.0f} s"
              + ("  [averaging]" if epoch > FINETUNE_SWA_START else ""))

    # SWA model: averaged weights, BatchNorm statistics on the clean normalised training clips
    update_bn(DataLoader(TensorDataset((training_features - mean.cpu()) / std.cpu()),
                         batch_size=BATCH_SIZE, shuffle=False), swa_model, device=DEVICE)
    averaged = swa_model.module
    averaged.eval()
    return averaged, domain_head, hist, mean, std


# run_member: per fold, the domain gap of the original model, the fine-tuning, the gap after, and
# the held-out (TTA) and test (TTA, TTA + AdaBN) predictions


# ---------- fine-tune all folds of one member; report it ----------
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
    plt.close("all")
# write_submission: the full ensemble, every other member in its newest version (its DANN file
# if it exists), and this member's DANN version


# ---------- full ensemble, newest versions; one submission ----------
def load_newest(letter):
    # (version, out-of-fold, AdaBN test) of a member: its DANN version if saved, else the original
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
    reference_file = ROOT_DIR / "submissions" / reference_name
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
    with (ROOT_DIR / "submissions" / submission_name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, submission))
    print(f"saved {submission_name} and {prefix}_dann_probabilities.npz")


# fine-tune each member in MEMBERS_TO_RUN and write its submission straight away, so
# submission22.csv (after B) exists even if the run stops during A


# ---------- B -> submission22.csv, then A -> submission23.csv ----------
results = {}
start = time.time()
for letter in MEMBERS_TO_RUN:
    results[letter] = run_member(letter)
    report_member(letter, results[letter])
    write_submission(letter, results[letter])
    print(f"\nmember {letter} done after {(time.time() - start) / 3600:.1f} h")
