"""Make the summary figures of the report from the saved predictions.

Run from the repository root:  python docs/make_figures.py
Reads the predictions saved in mask_model_output/ by tries 4-30 (sincnet_attention_probabilities.npz,
written by try 11, holds the out-of-fold predictions of the four members of submission 16) and
writes docs/figures/*.pdf. Also copies two notebook figures into docs/figures/.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

MEMBER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8a5cd6"]   # categorical slots 1-5
ENSEMBLE_COLOR = "#3d3d3d"
TEXT = "#191919"
MUTED = "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False,
})

saved = np.load(ROOT / "mask_model_output" / "sincnet_attention_probabilities.npz")
labels = saved["labels"]
out_of_fold = saved["members_out_of_fold"]                  # (4, 9000)
members = ["CNN", "CNN + transformer", "SincNet", "SincNet + attention"]


def make_folds(labels, folds=5, seed=42):                   # same as the notebooks
    rng = np.random.default_rng(seed)
    result = [[] for _ in range(folds)]
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            result[position % folds].append(index)
    return [np.asarray(sorted(fold)) for fold in result]


def accuracy(probabilities, truth):
    return float(np.mean((probabilities >= 0.5) == truth))


# The final ensemble (submission 30): (name, file, out-of-fold key, test key)
OUTPUT = ROOT / "mask_model_output"
FINAL = [
    ("A. CNN", "cnn_swa", "out_of_fold_swa", "test_swa_tta_adabn"),
    ("B. CNN + transformer", "transformer_swa_pseudo_dann", "out_of_fold_swa", "test_swa_tta_adabn"),
    ("C. SincNet", "sincnet_long_dann", "out_of_fold_swa", "test_swa_tta_adabn"),
    ("D. SincNet + attention", "sincnet_attention_dann", "out_of_fold_swa", "test_swa_tta_adabn"),
    ("F. Fisher network", "fisher_network", "out_of_fold", "test"),
]


def load(name):
    return np.load(OUTPUT / f"{name}_probabilities.npz" if "probabilities" not in name else OUTPUT / f"{name}.npz")


final_oof_members = np.stack([load(file)[oof] for _, file, oof, _ in FINAL])       # (5, 9000)
final_test_members = np.stack([load(file)[test] for _, file, _, test in FINAL])    # (5, 3000)

# 1. public and private leaderboard score of every submission (there is no submission 27)
scores = {1: 0.757, 2: 0.730, 3: 0.744, 4: 0.759, 5: 0.770, 6: 0.800, 7: 0.782, 8: 0.803, 9: 0.814,
          10: 0.813, 11: 0.820, 12: 0.768, 13: 0.813, 14: 0.830, 15: 0.813, 16: 0.836, 17: 0.843,
          18: 0.834, 19: 0.840, 20: 0.844, 21: 0.852, 22: 0.850, 23: 0.850, 24: 0.853, 25: 0.850,
          26: 0.847, 28: 0.850, 29: 0.853, 30: 0.856, 31: 0.859, 32: 0.902,
          33: 0.910, 34: 0.911}
private = {1: 0.750, 2: 0.736, 3: 0.780, 4: 0.781, 5: 0.780, 6: 0.802, 7: 0.786, 8: 0.807, 9: 0.815,
           10: 0.817, 11: 0.812, 12: 0.735, 13: 0.812, 14: 0.828, 15: 0.822, 16: 0.831, 17: 0.836,
           18: 0.830, 19: 0.836, 20: 0.835, 21: 0.840, 22: 0.839, 23: 0.837, 24: 0.840, 25: 0.844,
           26: 0.838, 28: 0.840, 29: 0.840, 30: 0.841, 31: 0.850, 32: 0.886,
           33: 0.898, 34: 0.896}
numbers = np.array(list(scores))
figure, axis = plt.subplots(figsize=(6.4, 2.8), constrained_layout=True)
for table, color, marker, name in ((scores, MEMBER_COLORS[0], "o", "public (900 clips)"),
                                   (private, MEMBER_COLORS[1], "s", "private (2100 clips)")):
    values = np.array([table[number] for number in numbers])
    axis.plot(numbers, values, color=color, linewidth=1, alpha=0.5, zorder=1)
    axis.scatter(numbers, values, s=24, color=color, marker=marker, edgecolors="white",
                 linewidths=1, zorder=2, label=name)
for number, text, offset in ((16, "AdaBN", (0, 8)), (21, "DANN", (0, 8)),
                             (30, "Fisher", (0, 8)), (33, "speakers", (-14, 8))):
    axis.annotate(text, (number, scores[number]), xytext=offset, textcoords="offset points",
                  ha="center", color=TEXT, fontsize=7.5)
axis.set_xticks(np.arange(2, 35, 2))
axis.set_xlabel("submission")
axis.set_ylabel("test accuracy")
axis.set_ylim(0.72, 0.93)
axis.grid(True, axis="y")
axis.legend(loc="lower right")
figure.savefig(FIGURES / "leaderboard.pdf")

# 2. held-out accuracy per fold: the five final members and their average
folds = make_folds(labels)
series = [(name, values, color) for (name, *_), values, color in zip(FINAL, final_oof_members, MEMBER_COLORS)]
series.append(("ensemble (1/5 each)", final_oof_members.mean(axis=0), ENSEMBLE_COLOR))
groups = [f"fold {k}" for k in range(1, 6)] + ["all 9000"]
figure, axis = plt.subplots(figsize=(6.4, 3.0), constrained_layout=True)
offsets = np.linspace(-0.3, 0.3, len(series))
print("held-out accuracy per fold and overall")
for offset, (name, values, color) in zip(offsets, series):
    points = [accuracy(values[f], labels[f]) for f in folds] + [accuracy(values, labels)]
    print(f"  {name:24s} " + "  ".join(f"{point:.4f}" for point in points))
    axis.scatter(np.arange(len(groups)) + offset, points, s=28, color=color,
                 marker="D" if color == ENSEMBLE_COLOR else "o", edgecolors="white",
                 linewidths=1, label=name, zorder=2)
axis.axvline(4.5, color="#c9c9c9", linewidth=0.8)
axis.set_xticks(np.arange(len(groups)), groups)
axis.set_ylabel("held-out accuracy")
axis.grid(True, axis="y")
axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8,
            handletextpad=0.2, columnspacing=1.0)
figure.savefig(FIGURES / "member_folds.pdf")

# 3. how correlated the final members' mistakes are (out of fold)
wrong = (final_oof_members >= 0.5) != labels
correlation = np.corrcoef(wrong.astype(float))
figure, axis = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
image = axis.imshow(correlation, cmap="Blues", vmin=0, vmax=1)
axis.set_xticks(range(5), "ABCDF")
axis.set_yticks(range(5), "ABCDF")
for row in range(5):
    for column in range(5):
        value = correlation[row, column]
        axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                  color="white" if value > 0.6 else TEXT)
axis.spines[:].set_visible(False)
figure.colorbar(image, ax=axis, shrink=0.8, label="error correlation")
figure.savefig(FIGURES / "error_correlation.pdf")


# ------------------------------------------------------------------------------------------
# Everything below uses the other saved prediction files, so it needs tries 4-11 to have run.
# ------------------------------------------------------------------------------------------
try5 = load("ensemble_probabilities")              # try 4 CNN and try 5 transformer (OOF)
try6 = load("sincnet_probabilities")               # try 6 SincNet (validation.txt only)
try7b = load("sincnet_long_probabilities")         # member C
try8 = load("cnn_swa_probabilities")               # member A
try9 = load("transformer_swa_probabilities")       # member B
try10 = load("sincnet_single_swa_probabilities")   # single SincNet, validation.txt only
try11 = saved                                      # member D (+ all members' OOF)
try4_test = load("test_probabilities")             # try 4 test variants

# Out-of-fold rows are ordered train.txt (8000 clips) then validation.txt (1000 clips), so
# rows 8000-8999 are the validation.txt clips, each predicted by a fold model that never
# trained on it.
VALIDATION = slice(8000, 9000)
validation_labels = labels[VALIDATION].astype(int)
cnn4, transformer5 = try5["cnn_out_of_fold"], try5["transformer_out_of_fold"]
A, B, C, D = out_of_fold                            # members, OOF over all 9000 clips


def scores(probabilities, truth):
    """accuracy, precision, recall, F1 of the 'mask' class at threshold 0.5"""
    predicted = probabilities >= 0.5
    true_positive = np.sum(predicted & (truth == 1))
    precision = true_positive / max(np.sum(predicted), 1)
    recall = true_positive / max(np.sum(truth == 1), 1)
    return (float(np.mean(predicted == truth)), precision, recall,
            2 * precision * recall / (precision + recall))


v = VALIDATION
validation_rows = [   # (name, probabilities on the 1000 validation.txt clips, is an ensemble)
    ("CNN, early stop. (try 4)", cnn4[v], False),
    ("CNN + transf., early stop. (try 5)", transformer5[v], False),
    ("SincNet, single run (try 6)*", try6["validation_probabilities"][2], False),
    ("SincNet, single, SWA (try 10)", try10["validation_swa"], False),
    ("A. CNN, SWA (try 8)", A[v], False),
    ("B. CNN + transf., SWA (try 9)", B[v], False),
    ("C. SincNet, SWA (try 7b)", C[v], False),
    ("D. SincNet + att., SWA (try 11)", D[v], False),
    ("sub. 5: tries 4 + 5", (cnn4[v] + transformer5[v]) / 2, True),
    ("sub. 6: tries 4 + 5 + 6*", try6["validation_probabilities"].mean(axis=0), True),
    ("sub. 8: tries 4 + 5 + C", (cnn4[v] + transformer5[v] + C[v]) / 3, True),
    ("sub. 10: A + try 5 + C", (A[v] + transformer5[v] + C[v]) / 3, True),
    ("sub. 11: A + B + C", (A[v] + B[v] + C[v]) / 3, True),
    ("sub. 15: C + D", (C[v] + D[v]) / 2, True),
    ("sub. 14/16: A + B + C + D", (A[v] + B[v] + C[v] + D[v]) / 4, True),
    ("B, pseudo-labels + DANN (try 25)", final_oof_members[1][v], False),
    ("C, DANN (try 23)", final_oof_members[2][v], False),
    ("D, pseudo-labels + DANN (try 22)", final_oof_members[3][v], False),
    ("F. Fisher vectors + SVM (try 29)", load("fisher_vector")["out_of_fold_pseudo"][v], False),
    ("F. Fisher vectors + MLP (try 30)", final_oof_members[4][v], False),
    ("sub. 24: four adapted members", final_oof_members[:4, v].mean(axis=0), True),
    ("sub. 30: five members", final_oof_members[:, v].mean(axis=0), True),
]
print("\nvalidation.txt (1000 clips)            accuracy precision recall  F1")
for name, probabilities, _ in validation_rows:
    print(f"  {name:36s} " + "  ".join(f"{x:.4f}" for x in scores(probabilities,
                                                                     validation_labels)))

# 4. validation.txt metrics, one panel per metric
figure, axes = plt.subplots(1, 4, figsize=(6.6, 5.6), sharey=True, layout="constrained")
rows = np.arange(len(validation_rows))[::-1]
values = np.array([scores(p, validation_labels) for _, p, _ in validation_rows])
ensemble_flags = np.array([flag for *_, flag in validation_rows])
for column, (axis, title) in enumerate(zip(axes, ("accuracy", "precision", "recall", "F1"))):
    for flag, color, marker, label in ((False, MEMBER_COLORS[0], "o", "single architecture"),
                                       (True, ENSEMBLE_COLOR, "D", "ensemble")):
        axis.scatter(values[ensemble_flags == flag, column], rows[ensemble_flags == flag],
                     s=26, color=color, marker=marker, edgecolors="white", linewidths=1,
                     zorder=2, label=label)
    axis.set_title(title, fontsize=9, color=TEXT)
    axis.set_xlim(0.80, 0.97)
    axis.set_xticks([0.84, 0.92])
    axis.grid(True, axis="x")
axes[0].set_yticks(rows, [name for name, *_ in validation_rows], fontsize=7.5)
handles, legend_labels = axes[0].get_legend_handles_labels()
figure.legend(handles, legend_labels, loc="outside lower center", ncol=2, fontsize=8)
figure.savefig(FIGURES / "validation_metrics.pdf")

# 5. ensemble weight: try 4 CNN + try 5 transformer, OOF on all 9000 clips
weights = np.linspace(0, 1, 11)
blends = [(1 - w) * cnn4 + w * transformer5 for w in weights]
eps = 1e-7
log_loss = [float(-np.mean(labels * np.log(np.clip(b, eps, 1)) +
                           (1 - labels) * np.log(np.clip(1 - b, eps, 1)))) for b in blends]
blend_accuracy = [accuracy(b, labels) for b in blends]
print("\ntransformer weight  OOF accuracy  OOF log loss")
for w, a, l in zip(weights, blend_accuracy, log_loss):
    print(f"  {w:.1f}               {a:.4f}        {l:.4f}")
figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), constrained_layout=True)
for axis, series, label in ((axes[0], blend_accuracy, "OOF accuracy"),
                            (axes[1], log_loss, "OOF log loss")):
    axis.plot(weights, series, color=MEMBER_COLORS[0], linewidth=2, marker="o", markersize=4)
    axis.axvline(0.5, color="#c9c9c9", linewidth=0.8, linestyle=":")
    axis.set_xlabel("transformer weight $w$ (CNN: $1-w$)")
    axis.set_ylabel(label)
    axis.grid(True, axis="y")
figure.savefig(FIGURES / "weight_sweep.pdf")

# 6. decision threshold: OOF accuracy, and the share of test clips predicted as masked
thresholds = np.linspace(0.3, 0.7, 41)
final_oof = out_of_fold.mean(axis=0)
test_tta = np.mean([try8["test_swa_tta"], try9["test_swa_tta"],
                    try7b["sincnet_test_swa_tta"], try11["test_swa_tta"]], axis=0)
test_adabn = np.mean([try8["test_swa_tta_adabn"], try9["test_swa_tta_adabn"],
                      try7b["sincnet_test_swa_tta_adabn"], try11["test_swa_tta_adabn"]], axis=0)
figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), constrained_layout=True)
axes[0].plot(thresholds, [np.mean((final_oof >= t) == labels) for t in thresholds],
             color=MEMBER_COLORS[0], linewidth=2)
axes[0].set_ylabel("OOF accuracy (9000 clips)")
for series, color, name in ((test_tta, MEMBER_COLORS[0], "TTA (sub. 14)"),
                            (test_adabn, MEMBER_COLORS[1], "TTA + AdaBN (sub. 16)")):
    axes[1].plot(thresholds, [np.mean(series >= t) for t in thresholds], color=color,
                 linewidth=2, label=name)
axes[1].axhline(np.mean(labels), color=MUTED, linewidth=0.8, linestyle="--")
axes[1].text(0.3, np.mean(labels) - 0.035, "labelled data: 51.2%", ha="left", fontsize=7.5,
             color=MUTED)
axes[1].set_ylabel("test clips predicted masked")
axes[1].legend(loc="upper right", fontsize=7.5)
for axis in axes:
    axis.axvline(0.5, color="#c9c9c9", linewidth=0.8, linestyle=":")
    axis.set_xlabel("decision threshold")
    axis.grid(True, axis="y")
figure.savefig(FIGURES / "threshold_sweep.pdf")
print("\nthreshold  OOF accuracy")
for t in (0.4, 0.45, 0.5, 0.55, 0.6):
    print(f"  {t:.2f}     {np.mean((final_oof >= t) == labels):.4f}")

# 7. AdaBN: share of test clips predicted as masked, without and with AdaBN
adabn_rows = [
    ("CNN, early stopping (try 4)", try4_test["tta"], try4_test["tta_adabn"]),
    ("CNN + transf., early stop. (try 5)", try5["transformer_test_tta"],
     try5["transformer_test_tta_adabn"]),
    ("SincNet, early stopping (try 6)", try6["sincnet_test_tta"], try6["sincnet_test_tta_adabn"]),
    ("SincNet, single, SWA (try 10)", try10["test_swa_tta"], try10["test_swa_tta_adabn"]),
    ("A. CNN, SWA", try8["test_swa_tta"], try8["test_swa_tta_adabn"]),
    ("B. CNN + transformer, SWA", try9["test_swa_tta"], try9["test_swa_tta_adabn"]),
    ("C. SincNet, SWA", try7b["sincnet_test_swa_tta"], try7b["sincnet_test_swa_tta_adabn"]),
    ("D. SincNet + attention, SWA", try11["test_swa_tta"], try11["test_swa_tta_adabn"]),
    ("ensemble A+B+C+D", test_tta, test_adabn),
]
print("\nmodel                               mask% TTA  mask% AdaBN  labels changed")
for name, before, after in adabn_rows:
    print(f"  {name:34s} {np.mean(before >= 0.5):.3f}      {np.mean(after >= 0.5):.3f}"
          f"        {np.sum((before >= 0.5) != (after >= 0.5))}")
figure, axis = plt.subplots(figsize=(6.4, 2.8), constrained_layout=True)
rows = np.arange(len(adabn_rows))[::-1]
for row, (name, before, after) in zip(rows, adabn_rows):
    axis.annotate("", xy=(np.mean(after >= 0.5), row), xytext=(np.mean(before >= 0.5), row),
                  arrowprops=dict(arrowstyle="->", color="#9a9a9a", linewidth=1))
axis.scatter([np.mean(b >= 0.5) for _, b, _ in adabn_rows], rows, s=30,
             color=MEMBER_COLORS[0], edgecolors="white", zorder=2, label="TTA")
axis.scatter([np.mean(a >= 0.5) for *_, a in adabn_rows], rows, s=30, marker="s",
             color=MEMBER_COLORS[1], edgecolors="white", zorder=2, label="TTA + AdaBN")
axis.axvline(np.mean(labels), color=MUTED, linewidth=0.8, linestyle="--")
axis.text(np.mean(labels) + 0.003, rows[0] + 0.3, "labelled data", fontsize=7.5, color=MUTED)
axis.set_yticks(rows, [name for name, *_ in adabn_rows], fontsize=7.5)
axis.set_xlabel("test clips predicted masked")
axis.grid(True, axis="x")
axis.legend(loc="lower right", fontsize=7.5)
figure.savefig(FIGURES / "adabn_mask_fraction.pdf")

# 8. domain gap (probe AUC) of every member before and after fine-tuning
gap_rows = [("A. CNN", "cnn_swa_dann", "cnn_swa_pseudo_dann"),
            ("B. CNN + transformer", "transformer_swa_dann", "transformer_swa_pseudo_dann"),
            ("C. SincNet", "sincnet_long_dann", "sincnet_long_pseudo_dann"),
            ("D. SincNet + attention", None, "sincnet_attention_dann")]
figure, axis = plt.subplots(figsize=(6.4, 2.5), constrained_layout=True)
positions = np.arange(len(gap_rows))
print("\ndomain gap       before   DANN   pseudo-labels + DANN")
for position, (name, dann, both) in zip(positions, gap_rows):
    before = load(both)["domain_gap_before"].mean()
    values = [before, load(dann)["domain_gap_after"].mean() if dann else np.nan, load(both)["domain_gap_after"].mean()]
    print(f"  {name:24s}" + "  ".join(f"{value:.3f}" for value in values))
    for shift, value, color, label in zip((-0.25, 0, 0.25), values, (MUTED, MEMBER_COLORS[0], MEMBER_COLORS[1]),
                                          ("before", "DANN", "pseudo-labels + DANN")):
        if np.isfinite(value):
            axis.bar(position + shift, value - 0.5, bottom=0.5, width=0.23, color=color,
                     label=label if position == 0 else None)
            axis.text(position + shift, value + 0.006, f"{value:.2f}", ha="center", fontsize=7.5, color=TEXT)
axis.set_xticks(positions, [name for name, *_ in gap_rows])
axis.set_ylim(0.5, 0.93)
axis.set_ylabel("probe AUC (0.5 = no gap)")
axis.grid(True, axis="y")
axis.set_axisbelow(True)
axis.legend(loc="upper left", ncol=3, fontsize=8)
figure.savefig(FIGURES / "domain_gap.pdf")

# 9. weight of the Fisher network next to the four members of submission 24 (weight 1 each)
weights = np.linspace(0, 2, 17)
four_oof, four_test = final_oof_members[:4].mean(axis=0), final_test_members[:4].mean(axis=0)
blends = [(4 * four_oof + w * final_oof_members[4]) / (4 + w) for w in weights]
changes = [np.sum(((4 * four_test + w * final_test_members[4]) / (4 + w) >= 0.5) != (four_test >= 0.5)) for w in weights]
figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), constrained_layout=True)
for axis, series, label in ((axes[0], [accuracy(b, labels) for b in blends], "OOF accuracy"),
                            (axes[1], changes, "test labels changed")):
    axis.plot(weights, series, color=MEMBER_COLORS[0], linewidth=2, marker="o", markersize=4)
    axis.axvline(1.0, color="#c9c9c9", linewidth=0.8, linestyle=":")
    axis.set_xlabel("weight of F (A-D: 1 each)")
    axis.set_ylabel(label)
    axis.grid(True, axis="y")
figure.savefig(FIGURES / "fisher_weight.pdf")

# notebook figures used in the report
for name in ("sincnet_long_dann_training.png", "fisher_vector_dictionary.png", "clip_links_joins.png",
             "clip_links_check.png", "clip_links_speakers.png"):
    shutil.copyfile(OUTPUT / name, FIGURES / name)
    Image.open(OUTPUT / name).convert("RGB").save(FIGURES / name.replace(".png", ".jpg"), quality=92)   # used by the report

print("\nwrote", *sorted(p.name for p in FIGURES.glob("*.pdf")))
