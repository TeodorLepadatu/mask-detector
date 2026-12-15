# Script version of mask_detection_clip_links.ipynb (try 31).
# The one-second clips were cut from longer recordings. Part 1: a small network, trained from
# scratch without labels, recognises from the sound which clips directly continue each other, and
# the ensemble's predictions of linked clips are combined (submission31.csv). Part 2: the clips
# are sorted by speaker, and each speaker's tilt towards "mask" or "no mask" is removed before the
# links are applied (submission32.csv). Both start from submission 30's five members.
#
# Every "# %%" line starts one notebook cell, in the notebook's order; "# %% [markdown]"
# cells hold the notebook's markdown text as comments. The only addition is the block
# right below.
#
# Run it from the repository root, or from any folder inside it:
#     python scripts/try31_mask_detection_clip_links.py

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
# # Surgical mask detection: try 31, listening to whole recordings
#
# | submission | method | public test |
# |---|---|---|
# | 24 | A + B + C + D, adapted to the test recordings | 0.853 |
# | 30 | as 24, + F (Fisher vectors + network), all five with equal weight | **0.856** |
#
# ## The idea
#
# So far every one-second clip was judged alone. But the clips were cut from longer recordings, and that gives two kinds of extra evidence. Both can be found from the sound alone.
#
# **Part 1: neighbours (submission 31).** Some clips directly continue others: one starts exactly where the other ends. Nobody puts on a mask between two consecutive seconds, so neighbours must have the same label. If the ensemble says *mask, 55%* for one second and *no mask, 95%* for the next, the first answer is probably wrong.
#
# **Part 2: speakers (submission 32).** The test speakers are new to the models, and some voices simply *sound* masked. Submission 30 calls 91% of one man's 280 clips *mask*, while every labelled speaker was recorded about half of the time without one. Once the clips of each speaker are known, this **tilt** can be measured and removed.
#
# ## How it works
#
# 1. A small network, the **matcher**, learns from scratch which sound can follow which, from cuts made *inside* clips, where the right answer is known. Applied to the real beginnings and ends of the clips, it finds neighbours, or decides that a clip has none.
# 2. The predictions of linked clips are **combined**: the surer one wins.
# 3. Linked clips also show what stays the same within a recording (the voice) and what changes (the words). With that, the clips are sorted by **speaker**.
# 4. Each speaker's tilt is **removed**, similar clips of the same speaker give a vote, and the links are applied again.
#
# **No extra data, no pretrained model, and no test labels.** The matcher and the voice comparison use no mask labels at all. Only the labelled speakers' mask labels are used, to learn how the recordings of one person can differ.
#
# ## What kind of method this is
#
# It is not a better mask detector, and it wouldn't help with a single, isolated clip. It uses how this data set was made: many clips come from the same recordings and speakers. That is in the same spirit as AdaBN, pseudo-labels and DANN, which also learn from the unlabelled test audio, but it goes a step further. It should be described openly wherever the result is reported.
#
# ## What the tests showed
#
# The usual folds can't test this: their speakers are all known to the models. But with the 12 labelled speakers found here, a fair test became possible. Three kinds of model (SincNet, mel CNN, Fisher vectors) were trained on part of the speakers and tested on people they had **never heard**, with as few links as in the test set, and with nothing known about the speakers:
#
# | nine unseen speakers, average of 24 random samples | accuracy | gain (worst to best sample) |
# |---|---|---|
# | ensemble of the three models | 0.746 | |
# | + links (as submission 31) | 0.756 | +1.0 (-0.5 to +2.1) |
# | + tilt removed, votes and links (as submission 32) | **0.781** | **+3.4** (+0.3 to +8.2) |
# | the same if the true speakers were known | 0.799 | +5.2 |
#
# The settings were chosen on six of the nine speakers. Samples that include the other three gained 2.8 and 3.7 points, so the gain is not a product of the tuning. Nine speakers are still few: how much a method helps depends on the person.
#
# And on the data of this notebook:
#
# | check | result |
# |---|---|
# | labelled clips linked with p > 0.5: do they have the same label? | 97% do (unrelated clips: 50%) |
# | the five-model ensemble on the labelled clips, out of fold, with links | 0.943 → 0.968 |
# | test set: links (p > 0.5), and how often submission 30 contradicts itself across them | about 510 links, 105 contradictions |
#
# **What to expect on the leaderboard.** The ensemble of submission 30 is better than the one in the table, so there are fewer errors left to fix. A fair guess is **up to +1 point for submission 31** and **+1 to +4 for submission 32**. The second is bolder: it changes about 350 labels, a third of them for one speaker, so it could also lose if that speaker was judged wrongly.
#
# **Files:** `clip_link_matcher.pt` (the trained matcher; if it exists, the training is skipped), `clip_links.npz`, three figures, `submission31.csv` and `submission32.csv`. Nothing existing is overwritten. **Runtime:** about 45 minutes on the GTX 1650.


# %%
"""Try 31: link consecutive clips, find the speakers, and judge clips together instead of one by one."""

import csv
import math
import time
import warnings
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.fft import dct
from scipy.linalg import eigh
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from torch import nn
from torch.nn import functional as F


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
SPLITS = (("train.txt", ROOT_DIR / "train" / "train"),
          ("validation.txt", ROOT_DIR / "validation" / "validation"),
          ("test.txt", ROOT_DIR / "test" / "test"))

# output: new files only
MATCHER_FILE = OUTPUT_DIR / "clip_link_matcher.pt"       # reused if it exists: delete it to train again
LINKS_FILE = OUTPUT_DIR / "clip_links.npz"
JOIN_FIGURE = OUTPUT_DIR / "clip_links_joins.png"
LINKS_FIGURE = OUTPUT_DIR / "clip_links_check.png"
SPEAKERS_FIGURE = OUTPUT_DIR / "clip_links_speakers.png"
SUBMISSION_FILE = ROOT_DIR / "submission31.csv"          # submission 30 + links
SPEAKER_SUBMISSION_FILE = ROOT_DIR / "submission32.csv"  # submission 30 + speakers + links

# the ensemble whose predictions are combined: submission 30, five members with equal weight
BASE_SUBMISSION = ROOT_DIR / "submission30.csv"          # 0.856
MEMBERS = {                                              # file, out-of-fold key, test key
    "A. CNN (try 8)": ("cnn_swa_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "B. CNN + transformer (try 25)": ("transformer_swa_pseudo_dann_probabilities.npz", "out_of_fold_swa",
                                      "test_swa_tta_adabn"),
    "C. SincNet (try 23)": ("sincnet_long_dann_probabilities.npz", "out_of_fold_swa", "test_swa_tta_adabn"),
    "D. SincNet + attention (try 22)": ("sincnet_attention_dann_probabilities.npz", "out_of_fold_swa",
                                        "test_swa_tta_adabn"),
    "F. Fisher network (try 30)": ("fisher_network_probabilities.npz", "out_of_fold", "test"),
}

SAMPLES = 16_000             # one second
CONTEXT = 2048               # samples looked at on each side of a cut (128 ms)
HELD_OUT = 1500              # clips the matcher is never trained on, to measure it honestly

# stage 1: two networks that turn the sound before / after a cut into comparable vectors
STAGE1_STEPS, STAGE1_BATCH, STAGE1_LEARNING_RATE = 14_400, 1536, 2e-3
VECTOR, STAGE1_HIDDEN = 384, 1536

# stage 2: a network that looks at both sides of a candidate join together
STAGE2_STEPS, STAGE2_BATCH, STAGE2_LEARNING_RATE = 5_000, 192, 1.5e-3
STAGE2_HIDDEN, RIVALS, POOL = 1024, 7, 4096      # rivals: the hardest wrong partners, out of a pool
PREDICTOR = 24               # order of the linear predictor (AR model) that checks the join
PREDICTOR_WINDOW = 480       # samples it is fitted on (30 ms)

CANDIDATES = 20              # best partners per clip that stage 2 looks at
MIN_LINK = 0.1               # weaker links are ignored

# whole-clip voice comparison
VOICE_DIRECTIONS = 30        # numbers per clip after the comparison has been learned
VOICE_WEIGHT = 0.75          # below 1, because clips of one recording sound alike without being neighbours
OWN_LINK_WEIGHT = 20.0       # a set's own (few) links count more than those of the other set

# speakers (chosen on left-out labelled speakers, by sound only)
GROUP_SIZE = 60              # clips per small group
GROUPINGS = 4                # small groups are formed several times; clips that usually end up together belong together
SAME_PERSON = 12.0           # groups closer than this (Ward distance) are one person
SMALLEST_SPEAKER = 40        # smaller ones are left as they are
BORDER_SUPPORT = 0.62        # a speaker's border is only moved if this share of his linked clips stays together
BORDER_LINKS = 15            # with fewer links inside a speaker there is no such check
VOTERS = 15                  # most similar clips of the same speaker that give a vote
SEED = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#2a9d5c"


# %% [markdown]
# # Part 1: neighbours
#
# ## Audio, labels and the ensemble
#
# All 12 000 clips in the order train.txt, validation.txt, test.txt, as 16-bit samples. The five members must reproduce `submission30.csv` exactly.


# %%
# ------------------------------------------------------------
# clips, labels, saved predictions
# ------------------------------------------------------------
def read_manifest(path):
    """(names, labels); labels is empty for the test set."""
    names, labels = [], []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.reader(file):
            if row and row[0].strip().endswith(".wav"):
                names.append(row[0].strip())
                labels += [int(row[1])] if len(row) > 1 else []
    return names, labels


def read_audio(path):
    with wave.open(str(path), "rb") as file:
        audio = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    assert len(audio) == SAMPLES, path
    return audio


start = time.time()
manifests = [(directory, *read_manifest(ROOT_DIR / manifest)) for manifest, directory in SPLITS]
audio = np.stack([read_audio(directory / name) for directory, names, _ in manifests for name in names])
labels = np.array(manifests[0][2] + manifests[1][2])
test_names = manifests[2][1]
LABELLED, CLIPS = len(labels), len(audio)
labelled_rows, test_rows = np.arange(LABELLED), np.arange(LABELLED, CLIPS)


def accuracy(probabilities, truth):
    return float(np.mean((probabilities >= 0.5) == truth))


out_of_fold, test = [], []
for name, (file, oof_key, test_key) in MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == test_names, name
    out_of_fold.append(saved[oof_key])
    test.append(saved[test_key])
ensemble_oof, ensemble_test = np.mean(out_of_fold, axis=0), np.mean(test, axis=0)
with BASE_SUBMISSION.open(encoding="utf-8") as file:
    rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
assert np.array_equal([rows[name] for name in test_names], ensemble_test >= 0.5), "submission 30 not reproduced"
print(f"{LABELLED} labelled and {len(test_names)} test clips | submission 30 reproduced, out of fold "
      f"{accuracy(ensemble_oof, labels):.4f} | {time.time() - start:.0f} s | {DEVICE}")


# %% [markdown]
# ## Stage 1: what could come next?
#
# **Training without labels.** Cut any clip at a random moment $t$: the sound right after the cut truly continues the sound right before it. That gives an unlimited number of examples with a known answer. No mask label is used, and the clips' real beginnings and ends, where the matcher is applied later, are never used as training cuts.
#
# **The networks.** One network reads the 128 ms *before* a cut and one the 128 ms *after* it. Each turns its side into a vector of length 1. What they get is the same sound at several zoom levels, always starting at the cut: the nearest samples (does the wave continue at the right height and slope?), smoothed versions reaching further out (does the pitch period continue in step?) and spectra (is it the same vowel of the same voice?). Every view is scaled to the same loudness, because every clip was normalised separately.
#
# **The loss (InfoNCE).** In a batch of $B$ cuts with vectors $a_i$ (before) and $b_i$ (after), each $a_i$ has to pick its own $b_i$ out of all $B$, and the other way round:
#
# $$\mathcal{L} = -\frac{1}{2B}\sum_{i=1}^{B}\left[\log\frac{e^{\tau a_i\cdot b_i}}{\sum_j e^{\tau a_i\cdot b_j}} + \log\frac{e^{\tau a_i\cdot b_i}}{\sum_j e^{\tau a_j\cdot b_i}}\right]$$
#
# with a learned sharpness $\tau$. Afterwards, finding the continuation of a clip among thousands is a single matrix product.


# %%
# ------------------------------------------------------------
# stage 1: views of the sound next to a cut, and the two networks
# ------------------------------------------------------------
def before(clips, cuts):
    """The CONTEXT samples before each cut, nearest first."""
    return waves[clips[:, None], cuts[:, None] - 1 - offsets[None]].float() / 32768


def after(clips, cuts):
    """The CONTEXT samples from each cut on, nearest first."""
    return waves[clips[:, None], cuts[:, None] + offsets[None]].float() / 32768


def unit(x, smallest=1e-5):
    """Scale every row to root mean square 1 (removes the loudness)."""
    return x / x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(smallest)


def log_spectrum(x):
    """128 log magnitudes of windowed rows of 256, 512 or 1024 samples."""
    size = x.shape[1]
    magnitude = torch.fft.rfft(x * torch.hann_window(size, device=x.device)).abs()[:, : size // 2]
    return magnitude if size == 256 else F.avg_pool1d(magnitude[:, None], size // 256)[:, 0]


def views(x):
    """The sound next to a cut at several zoom levels: (batch, 2048) -> (batch, 1216)."""
    sharpened = x.clone()
    sharpened[:, :-1] = x[:, :-1] - 0.95 * x[:, 1:]
    parts = [unit(x[:, :64]), unit(x[:, :256]), unit(F.avg_pool1d(x[:, None, :768], 3)[:, 0]),
             unit(F.avg_pool1d(x[:, None], 8)[:, 0]), unit(sharpened[:, :128])]
    for size, first in ((256, 0), (256, 128), (512, 0), (512, 512), (1024, 0), (1024, 1024)):
        spectrum = log_spectrum(x[:, first : first + size])
        spectrum = torch.log(spectrum + 1e-4 * spectrum.amax(1, keepdim=True) + 1e-7)
        parts.append((spectrum - spectrum.mean(1, keepdim=True)) / 2)
    return torch.cat(parts, 1)


def layer(inputs, outputs, dropout):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.BatchNorm1d(outputs), nn.GELU(), nn.Dropout(dropout))


class SideNetwork(nn.Module):
    """One side of a cut -> a vector of length 1."""

    def __init__(self):
        super().__init__()
        self.first = layer(views(torch.ones(1, CONTEXT)).shape[1], STAGE1_HIDDEN, 0.1)
        self.blocks = nn.ModuleList(layer(STAGE1_HIDDEN, STAGE1_HIDDEN, 0.1) for _ in range(2))
        self.last = nn.Linear(STAGE1_HIDDEN, VECTOR)

    def forward(self, x):
        hidden = self.first(views(x))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return F.normalize(self.last(hidden), dim=1)


def optimizer_and_schedule(parameters, peak, steps, no_decay=()):
    optimizer = torch.optim.AdamW([{"params": list(parameters), "weight_decay": 0.05},
                                   {"params": list(no_decay), "weight_decay": 0.0}], lr=peak)
    return optimizer, torch.optim.lr_scheduler.OneCycleLR(optimizer, peak, total_steps=steps, pct_start=0.05)


def random_cuts(count):
    return torch.randint(CONTEXT, SAMPLES - CONTEXT, (count,), device=DEVICE)


def recall_stage1():
    """Share of held-out cuts whose true continuation is ranked first / in the first 10 of 9000."""
    before_net.eval()
    after_net.eval()
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    cuts = torch.randint(CONTEXT, SAMPLES - CONTEXT, (9000,), device=DEVICE, generator=generator)
    clips = torch.cat((held_out, training[: 9000 - HELD_OUT]))
    with torch.no_grad():
        left = before_net(before(clips[:HELD_OUT], cuts[:HELD_OUT]))
        right = torch.cat([after_net(after(a, b)) for a, b in zip(clips.split(1500), cuts.split(1500))])
    similarity = left @ right.T
    better = (similarity > similarity.diagonal()[:, None]).sum(1)
    return [(better < k).float().mean().item() for k in (1, 10)]


torch.manual_seed(SEED)
waves = torch.from_numpy(audio.astype(np.int16)).to(DEVICE)
offsets = torch.arange(CONTEXT, device=DEVICE)
order = torch.from_numpy(np.random.default_rng(SEED).permutation(CLIPS)).to(DEVICE)
held_out, training = order[:HELD_OUT], order[HELD_OUT:]
before_net, after_net = SideNetwork().to(DEVICE), SideNetwork().to(DEVICE)
sharpness = nn.Parameter(torch.tensor(math.log(15.0), device=DEVICE))
saved_matcher = torch.load(MATCHER_FILE, map_location=DEVICE) if MATCHER_FILE.exists() else None
start = time.time()

if saved_matcher is not None:
    before_net.load_state_dict(saved_matcher["before"])
    after_net.load_state_dict(saved_matcher["after"])
    print(f"matcher loaded from {MATCHER_FILE.name}")
else:
    parameters = [*before_net.parameters(), *after_net.parameters()]
    optimizer, schedule = optimizer_and_schedule(parameters, STAGE1_LEARNING_RATE, STAGE1_STEPS, [sharpness])
    target, total = torch.arange(STAGE1_BATCH, device=DEVICE), 0.0
    for step in range(1, STAGE1_STEPS + 1):
        before_net.train()
        after_net.train()
        clips, cuts = training[torch.randperm(len(training), device=DEVICE)[:STAGE1_BATCH]], random_cuts(STAGE1_BATCH)
        similarity = sharpness.exp().clamp(max=100) * before_net(before(clips, cuts)) @ after_net(after(clips, cuts)).T
        loss = (F.cross_entropy(similarity, target) + F.cross_entropy(similarity.T, target)) / 2
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        schedule.step()
        total += loss.detach()
        if step % (STAGE1_STEPS // 8) == 0:
            first, ten = recall_stage1()
            print(f"stage 1, step {step:5d} | loss {total.item() / (STAGE1_STEPS // 8):.3f} | true continuation ranked "
                  f"first of 9000: {first:.1%}, in the first 10: {ten:.1%} | {time.time() - start:.0f} s")
            total = 0.0
before_net.eval()
after_net.eval()
first, ten = recall_stage1()
print(f"held-out cuts: true continuation ranked first of 9000 for {first:.1%}, in the first 10 for {ten:.1%}")


# %% [markdown]
# ## Stage 2: does this pair really fit, or is there no continuation at all?
#
# Most test clips have **no** continuation in the test set, because only some of each recording's seconds ended up in it. Stage 1 always names a best partner, so a second network looks at each candidate pair closely and may answer "none of them".
#
# It sees the two sides joined together, after their loudness has been matched:
# * **A linear-prediction check.** Speech is so smooth that each sample $x_n$ can be predicted well from the 24 before it, $\hat x_n = \sum_k c_k x_{n-k}$. The coefficients are fitted on one side and used to predict *across* the join. At a true join the errors stay as small as elsewhere; at a wrong one there is a jump. This is done from both sides, and it also gives the loudness ratio $g$ that makes the two sides fit best.
# * the joined wave at three zoom levels, the spectra before, across and after the join, and the stage 1 vectors.
#
# It is trained on each cut together with its 7 most similar *wrong* partners out of 4096. In half of the examples the true partner is left out, so that "none" (score 0) is the right answer.


# %%
# ------------------------------------------------------------
# stage 2: features of a candidate join, and the pair network
# ------------------------------------------------------------
row, column = torch.arange(PREDICTOR)[:, None], torch.arange(PREDICTOR)[None]
OWN_LAG, OWN_MASK = (row - column - 1).clamp(min=0).to(DEVICE), (row > column).to(DEVICE)
PAST_LAG = (row - column + PREDICTOR - 1).clamp(max=PREDICTOR - 1).to(DEVICE)
PAST_MASK = (row - column + PREDICTOR - 1 < PREDICTOR).to(DEVICE)
FIT_ROWS = (torch.arange(PREDICTOR, PREDICTOR_WINDOW)[:, None] - torch.arange(1, PREDICTOR + 1)[None]).to(DEVICE)


class Side:
    """Everything stage 2 needs to know about one side of a cut."""

    def __init__(self, x, is_before):
        self.x = x                                                    # nearest sample first
        chronological = x[:, :PREDICTOR_WINDOW].double()
        chronological = chronological.flip(1) if is_before else chronological
        self.edge = chronological[:, -PREDICTOR:] if is_before else chronological[:, :PREDICTOR]
        past, now = chronological[:, FIT_ROWS], chronological[:, PREDICTOR:, None]
        gram = past.transpose(1, 2) @ past
        ridge = 1e-5 * gram.diagonal(dim1=1, dim2=2).mean(1) + 1e-17
        gram = gram + ridge[:, None, None] * torch.eye(PREDICTOR, device=DEVICE, dtype=gram.dtype)
        coefficients = torch.linalg.solve(gram, past.transpose(1, 2) @ now)
        self.error = (now - past @ coefficients).pow(2).mean((1, 2)).sqrt() + 1e-9
        c = coefficients[..., 0]
        # prediction errors of the first samples after the join = own @ (samples after) + past @ (samples before)
        self.own = torch.eye(PREDICTOR, device=DEVICE, dtype=c.dtype) - c[:, OWN_LAG] * OWN_MASK
        self.past = -(c[:, PAST_LAG] * PAST_MASK)

    def take(self, rows):
        side = object.__new__(Side)
        side.__dict__ = {key: value[rows] for key, value in self.__dict__.items()}
        return side

    @staticmethod
    def join(sides):
        side = object.__new__(Side)
        side.__dict__ = {key: torch.cat([s.__dict__[key] for s in sides]) for key in sides[0].__dict__}
        return side


def best_scale(fixed, scaled):
    """The loudness factor that makes fixed + factor * scaled as small as possible."""
    return (-(fixed * scaled).sum(1) / (scaled.pow(2).sum(1) + 1e-18)).clamp(0.15, 6.5)


def pair_features(left, right, left_vector, right_vector):
    """left, right: Side objects of the same length, one row per candidate pair."""
    apply = lambda matrix, vector: (matrix @ vector[..., None])[..., 0]
    fixed, scaled = apply(right.own, right.edge), apply(right.past, left.edge)       # predictor of the right side
    scale_left = best_scale(fixed, scaled)
    error_right = (fixed + scale_left[:, None] * scaled) / right.error[:, None]
    fixed, scaled = apply(left.past, left.edge), apply(left.own, right.edge)         # predictor of the left side
    scale_right = best_scale(fixed, scaled)
    error_left = (fixed + scale_right[:, None] * scaled) / left.error[:, None]
    summary = torch.stack((error_right.pow(2).mean(1), error_left.pow(2).mean(1), scale_left * scale_right,
                           error_right[:, :4].pow(2).mean(1), error_left[:, :4].pow(2).mean(1)), 1).log() / 2

    gain = (scale_left / scale_right).sqrt().float()[:, None]
    joined = torch.cat((left.x[:, :1024].flip(1) * gain, right.x[:, :1024]), 1)      # chronological, join at 1024
    parts = [torch.asinh(error_right).float(), torch.asinh(error_left).float(), summary.float(),
             unit(joined[:, 960:1088], 1e-7), unit(F.avg_pool1d(joined[:, None, 640:1408], 3)[:, 0], 1e-7),
             unit(F.avg_pool1d(joined[:, None], 8)[:, 0], 1e-7)]
    spectra = [torch.log(log_spectrum(joined[:, first : first + size]) + 1e-7)
               for size, first in ((512, 512), (512, 768), (512, 1024), (256, 768), (256, 896), (256, 1024))]
    level = (spectra[0] + spectra[2]).mean(1, keepdim=True) / 2
    parts += [(spectrum - level) / 2.5 for spectrum in spectra]
    parts += [(spectra[0] - spectra[2]) / 2, (spectra[3] - spectra[5]) / 2]
    parts += [left_vector * right_vector * 20, (left_vector * right_vector).sum(1, keepdim=True) * 5]
    return torch.nan_to_num(torch.cat(parts, 1)).clamp(-12, 12)


class PairNetwork(nn.Module):
    """Features of a candidate join -> log-odds against 'no continuation'."""

    def __init__(self, inputs):
        super().__init__()
        self.first = nn.Sequential(nn.BatchNorm1d(inputs), layer(inputs, STAGE2_HIDDEN, 0.2))
        self.blocks = nn.ModuleList(layer(STAGE2_HIDDEN, STAGE2_HIDDEN, 0.2) for _ in range(2))
        self.last = nn.Linear(STAGE2_HIDDEN, 1)

    def forward(self, features):
        hidden = self.first(features)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.last(hidden).squeeze(1)


@torch.no_grad()
def cut_batch(clips, queries, extra=None):
    """Cuts of these clips; the first `queries` are asked for their partner among all of them."""
    cuts = random_cuts(len(clips))
    left, right = before(clips[:queries], cuts[:queries]), after(clips, cuts)
    return left, right, before_net(left), after_net(right)


@torch.no_grad()
def candidate_features(left, right, left_vector, right_vector, candidates):
    """candidates: (queries, k) indices into right -> features of all queries * k pairs."""
    queries, k = candidates.shape
    unique, inverse = torch.unique(candidates, return_inverse=True)
    left_side = Side(left, True).take(torch.arange(queries, device=DEVICE).repeat_interleave(k))
    right_side = Side(right[unique], False).take(inverse.flatten())
    return pair_features(left_side, right_side, left_vector.repeat_interleave(k, 0), right_vector[candidates.flatten()])


@torch.no_grad()
def recall_stage2(rounds=6, queries=250, false_alarms=(0.01, 0.03, 0.10)):
    """Held-out cuts among 7500 candidates: partners found, at fixed rates of false alarms when there is none."""
    pair_net.eval()
    found, score, alarm = [], [], []
    rows = torch.arange(queries, device=DEVICE)
    for _ in range(rounds):
        clips = torch.cat((held_out[torch.randperm(HELD_OUT, device=DEVICE)[:queries]],
                           training[torch.randperm(len(training), device=DEVICE)[: 7500 - queries]]))
        left, right, left_vector, right_vector = cut_batch(clips, queries)
        similarity = left_vector @ right_vector.T
        for true_partner_present in (True, False):
            if not true_partner_present:
                similarity[rows, rows] = -2
            candidates = similarity.topk(CANDIDATES, 1)[1]
            scores = pair_net(candidate_features(left, right, left_vector, right_vector, candidates)).view(queries, -1)
            best, position = scores.max(1)
            if true_partner_present:
                score.append(best)
                found.append(candidates[rows, position] == rows)
            else:
                alarm.append(best)
    found, score, alarm = torch.cat(found), torch.cat(score), torch.cat(alarm).sort(descending=True)[0]
    return [(found & (score > alarm[int(rate * len(alarm))])).float().mean().item() for rate in false_alarms]


torch.manual_seed(SEED)
probe = candidate_features(*cut_batch(training[:64], 4), torch.arange(8, device=DEVICE).view(4, 2))
pair_net = PairNetwork(probe.shape[1]).to(DEVICE)
start = time.time()

if saved_matcher is not None:
    pair_net.load_state_dict(saved_matcher["pair"])
    print(f"pair network loaded from {MATCHER_FILE.name}")
else:
    optimizer, schedule = optimizer_and_schedule(pair_net.parameters(), STAGE2_LEARNING_RATE, STAGE2_STEPS)
    queries, total = torch.arange(STAGE2_BATCH, device=DEVICE), 0.0
    for step in range(1, STAGE2_STEPS + 1):
        clips = training[torch.randperm(len(training), device=DEVICE)[:POOL]]
        left, right, left_vector, right_vector = cut_batch(clips, STAGE2_BATCH)
        similarity = left_vector @ right_vector.T
        similarity[queries, queries] = -2                                    # rivals are wrong partners only
        candidates = similarity.topk(RIVALS + 1, 1)[1]
        present = torch.rand(STAGE2_BATCH, device=DEVICE) < 0.5              # half of the time with the true partner
        candidates[present, -1] = queries[present]
        target = torch.where(present, RIVALS, RIVALS + 1)                    # last answer: no continuation
        features = candidate_features(left, right, left_vector, right_vector, candidates)
        pair_net.train()
        scores = pair_net(features).view(STAGE2_BATCH, -1)
        loss = F.cross_entropy(torch.cat((scores, torch.zeros(STAGE2_BATCH, 1, device=DEVICE)), 1), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        total += loss.detach()
        if step % (STAGE2_STEPS // 5) == 0:
            recalls = recall_stage2()
            print(f"stage 2, step {step:5d} | loss {total.item() / (STAGE2_STEPS // 5):.3f} | true continuations found at "
                  f"1% / 3% / 10% false alarms: {' / '.join(f'{value:.0%}' for value in recalls)} | {time.time() - start:.0f} s")
            total = 0.0
    torch.save({"before": before_net.state_dict(), "after": after_net.state_dict(), "pair": pair_net.state_dict()},
               MATCHER_FILE)
    print(f"saved {MATCHER_FILE.name}")
pair_net.eval()


# %% [markdown]
# ## The real clips: who continues whom?
#
# Now the matcher is applied to the real ends and beginnings of the clips. For every clip, stage 2 scores the 20 most likely partners of stage 1. A score $s_{ij}$ is the log-odds that clip $j$ continues clip $i$ rather than nothing.
#
# The scores are turned into probabilities under two rules: a clip has **at most one** successor and at most one predecessor. With $\pi$ the share of clips that have a successor at all,
#
# $$p_{ij} \propto \frac{\pi}{1-\pi}\, e^{s_{ij}} \cdot P(i \text{ has no other successor}) \cdot P(j \text{ has no other predecessor}),$$
#
# solved by a few rounds of belief propagation. $\pi$ isn't known, so it is estimated from the data: start with a guess, compute the $p_{ij}$, replace $\pi$ by their average per clip, repeat.


# %%
# ------------------------------------------------------------
# link probabilities between real clips
# ------------------------------------------------------------
@torch.no_grad()
def prepare_clips():
    """Both real edges of every clip: vectors and stage 2 data."""
    ends, starts = torch.full((CLIPS,), SAMPLES, device=DEVICE), torch.zeros(CLIPS, dtype=torch.long, device=DEVICE)
    left_vectors, right_vectors, left_sides, right_sides = [], [], [], []
    for clips in torch.arange(CLIPS, device=DEVICE).split(1000):
        left, right = before(clips, ends[clips]), after(clips, starts[clips])
        left_vectors.append(before_net(left))
        right_vectors.append(after_net(right))
        left_sides.append(Side(left, True))
        right_sides.append(Side(right, False))
    return torch.cat(left_vectors), torch.cat(right_vectors), Side.join(left_sides), Side.join(right_sides)


@torch.no_grad()
def score_pairs(left_clips, right_clips):
    """Candidate pairs (position in left_clips, position in right_clips) and their stage 2 scores."""
    left = torch.as_tensor(left_clips, device=DEVICE)
    right = torch.as_tensor(right_clips, device=DEVICE)
    similarity = left_vectors[left] @ right_vectors[right].T
    similarity[left[:, None] == right[None]] = -2                            # a clip can't continue itself
    by_left, by_right = similarity.topk(CANDIDATES, 1)[1], similarity.topk(CANDIDATES, 0)[1].T
    pairs = torch.cat((
        torch.stack((torch.arange(len(left), device=DEVICE).repeat_interleave(CANDIDATES), by_left.flatten())),
        torch.stack((by_right.flatten(), torch.arange(len(right), device=DEVICE).repeat_interleave(CANDIDATES)))), 1)
    pairs, scores = torch.unique(pairs, dim=1), []
    for chunk in pairs.split(1500, 1):
        i, j = left[chunk[0]], right[chunk[1]]
        scores.append(pair_net(pair_features(left_sides.take(i), right_sides.take(j), left_vectors[i], right_vectors[j])))
    return pairs[0].cpu().numpy(), pairs[1].cpu().numpy(), torch.cat(scores).double().cpu().numpy()


def link_probabilities(i, j, scores, left_count, right_count, share=None):
    """One-to-one matching with 'none' allowed. share: part of the clips with a successor (None: estimate it)."""
    estimate, share = share is None, 0.3 if share is None else share
    for _ in range(25 if estimate else 1):
        weight = np.exp(np.clip(scores, -30, 30)) * share / (1 - share)
        left_free, right_free = np.ones(len(scores)), np.ones(len(scores))
        for _ in range(30):
            left_sum = np.bincount(i, weight * right_free, left_count)
            right_sum = np.bincount(j, weight * left_free, right_count)
            left_free = 1 / (1 + np.maximum(left_sum[i] - weight * right_free, 0))
            right_free = 1 / (1 + np.maximum(right_sum[j] - weight * left_free, 0))
        odds = weight * left_free * right_free
        links = odds / (1 + odds)
        if estimate:
            share = float(np.clip(links.sum() / left_count, 0.01, 0.95))
    return links, share


left_vectors, right_vectors, left_sides, right_sides = prepare_clips()
pairs, first_links, shares = {}, {}, {}
for name, rows in (("labelled", labelled_rows), ("test", test_rows)):
    pairs[name] = score_pairs(rows, rows)
    first_links[name], shares[name] = link_probabilities(*pairs[name], len(rows), len(rows))
    values = first_links[name]
    print(f"{name:8s} clips: links with p > 0.5: {np.sum(values > 0.5)}, p > 0.9: {np.sum(values > 0.9)}; about "
          f"{shares[name]:.0%} of the clips have a successor in the set")


# %% [markdown]
# ## Second opinion: do both clips have the same voice?
#
# The matcher only hears 128 ms on each side of a join. If the cut falls into a pause, many clips fit equally well. But two consecutive clips also come from the same person in the same recording, and that can be heard in the *whole* clips.
#
# **Learning what makes a voice.** Each clip is described by 3076 numbers: how its frames differ from 128 typical sounds (as in try 29's Fisher vectors), its average spectrum while speaking and in its quiet moments, and its pitch. They are reduced to 200 by principal component analysis. Most of them also depend on *what* is being said. The links found so far show the difference: two linked clips share voice, microphone and mask, but not the words. With
#
# $$S_w = \frac{1}{2|\mathcal{E}|}\sum_{(i,j)\in\mathcal{E}} (x_i-x_j)(x_i-x_j)^\top, \qquad S_t = \mathrm{Cov}(x),$$
#
# linear discriminant analysis looks for directions $w$ that maximise $w^\top S_t w \,/\, w^\top S_w w$: large differences between clips in general, small ones between linked clips. The 30 best directions are kept, and clips are compared by the cosine of the angle between them.
#
# **Using it.** A logistic curve turns a cosine into evidence (how much more often do linked clips reach this similarity than random ones?), which is added to the matcher's score $s_{ij}$ with weight 0.75. In a test with unseen speakers and as few links as in the test set, this found about 10% more real links at the same reliability.


# %%
# ------------------------------------------------------------
# voice description of whole clips, comparison learned from links
# ------------------------------------------------------------
def describe_clip(samples, filters, window):
    """(frames, 20) cepstra; average spectra while speaking and in quiet moments; pitch statistics."""
    x = samples.astype(np.float32) / 32768
    power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 512)[::160] * window, axis=1)) ** 2
    level = 10 * np.log10(power.sum(1) + 1e-9)
    loud = level > level.max() - 30
    bands = np.log(power @ filters.T + 1e-8)
    cepstra = dct(bands - bands[loud].mean(), norm="ortho", axis=1)[loud, :20].astype(np.float32)
    logs = np.log(power + 1e-10)
    spectra = np.r_[logs[loud].mean(0)[2:], logs[np.argsort(level)[:15]].mean(0)[2:]] - logs[loud].mean()
    # pitch: highest autocorrelation peak between 60 and 400 Hz in 64 ms frames
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::320]
    frames = (frames - frames.mean(1, keepdims=True)) * np.hanning(1024)
    correlation = np.fft.irfft(np.abs(np.fft.rfft(frames, 2048, axis=1)) ** 2, axis=1)[:, :400]
    periodic = correlation[:, 40:267] / (correlation[:, :1] + 1e-12)
    lag = periodic.argmax(1)
    voiced = periodic[np.arange(len(lag)), lag] > 0.45
    pitch = np.log2(SAMPLES / (lag[voiced] + 40))
    percentiles = np.percentile(pitch, [10, 25, 50, 75, 90]) if len(pitch) > 4 else np.full(5, np.nan)
    return cepstra, spectra, np.r_[percentiles, voiced.mean()]


def voice_numbers():
    """(clips, 200) principal components of the voice descriptions, and (clips, 6) pitch statistics. No labels are used."""
    frequencies = np.fft.rfftfreq(512, 1 / SAMPLES)
    mel = np.linspace(*(2595 * np.log10(1 + np.array([60, 7800]) / 700)), 38)
    edges = 700 * (10 ** (mel / 2595) - 1)
    filters = np.stack([np.clip(np.minimum((frequencies - low) / (center - low), (high - frequencies) / (high - center)), 0, None)
                        for low, center, high in zip(edges[:-2], edges[1:-1], edges[2:])]).astype(np.float32)
    cepstra, spectra, pitch = zip(*(describe_clip(clip, filters, np.hanning(512).astype(np.float32)) for clip in audio))
    frames = np.concatenate(cepstra)
    frames = frames[np.random.default_rng(SEED).choice(len(frames), 200_000, replace=False)]
    center, scale = frames.mean(0), frames.std(0)
    sounds = GaussianMixture(128, covariance_type="diag", max_iter=40, reg_covar=1e-3, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # 40 iterations are enough here
        sounds.fit((frames - center) / scale)
    shifts = []
    for clip in cepstra:                          # how this clip's version of every typical sound is shifted
        x = (clip - center) / scale
        member = sounds.predict_proba(x)
        count = member.sum(0)[:, None]
        shift = (member.T @ x - count * sounds.means_) / (count + 4) / np.sqrt(sounds.covariances_)
        shifts.append((shift * np.sqrt(sounds.weights_)[:, None]).ravel())
    pitch = np.array(pitch)
    pitch = np.where(np.isnan(pitch), np.nanmedian(pitch, 0), pitch)
    blocks = [np.array(shifts), np.array(spectra), pitch]
    blocks = [(b - b.mean(0)) / b.std(0) / np.sqrt(b.shape[1]) * weight for b, weight in zip(blocks, (1, 1, 0.5))]
    numbers = PCA(200, random_state=SEED).fit_transform(np.hstack(blocks).astype(np.float32))
    return numbers / numbers[:, 0].std(), pitch


def voice_space(links, rows):
    """links: [(left clips, right clips, weight)] -> unit vectors in which linked clips are close."""
    within, total = 0.0, 0.0
    for left, right, weight in links:
        difference = voices[left] - voices[right]
        within, total = within + weight * difference.T @ difference / 2, total + weight * len(difference)
    within = within / total
    within = within + 0.02 * np.trace(within) / len(within) * np.eye(len(within))
    ratio, directions = eigh(np.cov(voices[rows].T), within)
    ratio, directions = ratio[::-1][:VOICE_DIRECTIONS], directions[:, ::-1][:, :VOICE_DIRECTIONS]
    space = (voices - voices[rows].mean(0)) @ directions * np.sqrt(np.clip(1 - 1 / ratio, 0, 1))
    return space / np.linalg.norm(space, axis=1, keepdims=True)


def voice_evidence(space, left, right, linked):
    """Log-odds of 'linked' against 'random pair' for the voice similarity of the pairs (left, right)."""
    powers = lambda a, b: np.stack([(space[a] * space[b]).sum(1) ** k for k in (1, 2, 3)], 1)
    generator = np.random.default_rng(SEED)
    random_pairs = powers(*generator.choice(labelled_rows, (2, 40_000)))
    real_pairs = powers(*linked)
    weight = np.r_[np.full(len(real_pairs), 0.5), np.full(len(random_pairs), 0.5 * len(real_pairs) / len(random_pairs))]
    curve = LogisticRegression().fit(np.r_[real_pairs, random_pairs],
                                          np.r_[np.ones(len(real_pairs)), np.zeros(len(random_pairs))], sample_weight=weight)
    return curve.decision_function(powers(left, right))


start = time.time()
voices, pitch = voice_numbers()
sure = {}
for name, rows in (("labelled", labelled_rows), ("test", test_rows)):
    i, j, _ = pairs[name]
    chosen = first_links[name] > 0.9
    sure[name] = (rows[i[chosen]], rows[j[chosen]])
final_links = {}
for name, rows in (("labelled", labelled_rows), ("test", test_rows)):
    i, j, scores = pairs[name]
    links = [(*sure["labelled"], 1.0)] + ([(*sure["test"], OWN_LINK_WEIGHT)] if name == "test" else [])
    evidence = voice_evidence(voice_space(links, rows), rows[i], rows[j], sure["labelled"])
    p, shares[name] = link_probabilities(i, j, scores + VOICE_WEIGHT * evidence, len(rows), len(rows))
    final_links[name] = (i, j, p)
    print(f"{name:8s} clips, with voice: links with p > 0.5: {np.sum(p > 0.5)}, p > 0.9: {np.sum(p > 0.9)}; about "
          f"{shares[name]:.0%} of the clips have a successor in the set | {time.time() - start:.0f} s")
labelled_links, test_links = final_links["labelled"], final_links["test"]
np.savez(LINKS_FILE, names=np.asarray(test_names), **{f"{name}_{key}": values for name, links in final_links.items()
                                                      for key, values in zip(("left", "right", "p"), links)})
print(f"saved {LINKS_FILE.name}")


# %% [markdown]
# ## Two independent checks
#
# **1. Labels.** The matcher has never seen a mask label. If two labelled clips really are consecutive, they must have the same label; unrelated clips agree only half of the time. So a label agreement $a$ means that a share of about $2a - 1$ of the links is real. (Slightly less in fact: a wrong partner with a similar voice agrees a little more often than half of the time.)
#
# **2. Impossible links in the test set.** The test speakers are not in the labelled data, so no test clip can continue a labelled one. Searching for such links anyway, with equally many clips, shows how many *false* links to expect among the test links. (Here only the sound at the join is used: the voice comparison would reject these pairs far too easily.)


# %%
# ------------------------------------------------------------
# check 1: label agreement; check 2: impossible links
# ------------------------------------------------------------
i, j, p = labelled_links
same = labels[i] == labels[j]
print("labelled clips (the matcher never saw the labels)")
edges = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
for low in edges:
    chosen = p > low
    print(f"  links with p > {low:<4}: {chosen.sum():5d}, same label {same[chosen].mean():.1%} -> real {2 * same[chosen].mean() - 1:.1%}"
          f" (predicted by the matcher: {p[chosen].mean():.1%})")

random, impossible = np.random.default_rng(SEED), []
for _ in range(5):
    sample = np.sort(random.choice(LABELLED, len(test_rows), replace=False))
    a, b, scores = score_pairs(sample, test_rows)
    impossible.append(link_probabilities(a, b, scores, len(sample), len(test_rows), shares["test"])[0])
print("\ntest clips: links found from the join alone, and impossible links (labelled -> test) found the same way")
for low in edges:
    real, false = np.sum(first_links["test"] > low), np.mean([np.sum(values > low) for values in impossible])
    print(f"  p > {low:<4}: {real:4d} links, {false:5.1f} impossible ones | with voice: {np.sum(test_links[2] > low)} links")


# %% [markdown]
# ## What a join looks like


# %%
# ------------------------------------------------------------
# figure: real joins against wrong ones
# ------------------------------------------------------------
i, j, p = test_links
strong = np.flatnonzero(p > 0.99)
examples = random.choice(strong, 3, replace=False)
figure, axes = plt.subplots(2, 3, figsize=(15, 5), constrained_layout=True, sharex=True)
milliseconds = np.arange(-320, 320) / 16
for column, example in enumerate(examples):
    left, right = test_rows[i[example]], test_rows[j[example]]
    other = test_rows[random.integers(len(test_rows))]
    for axis, follower, title in ((axes[0, column], right, f"linked test clips (p = {p[example]:.3f})"),
                                  (axes[1, column], other, "the same clip, followed by a random one")):
        a, b = audio[left, -320:].astype(float), audio[follower, :320].astype(float)
        axis.plot(milliseconds[:320], a / np.abs(a).max(), color=BLUE)
        axis.plot(milliseconds[320:], b / np.abs(b).max(), color=ORANGE)
        axis.axvline(0, color=GRAY, linestyle=":", linewidth=1)
        axis.set_title(title, fontsize=10)
        axis.set_yticks([])
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
for axis in axes[1]:
    axis.set_xlabel("ms from the join (blue: end of one clip, orange: start of the next)")
figure.savefig(JOIN_FIGURE, dpi=140)
plt.show()


# %% [markdown]
# ## Combining the predictions of linked clips
#
# Let $u_i = \log\frac{\hat p_i}{1-\hat p_i}$ be the ensemble's log-odds of *mask* for clip $i$. Two clips linked with probability $p_{ij}$ have the same label with probability $q_{ij} = \tfrac12 + \tfrac12 p_{ij}$ (certain if the link is real, a coin flip if not). Each clip tells its neighbours what it believes, weakened by the uncertainty of the link:
#
# $$m_{j\to i} = 2\,\mathrm{artanh}\!\left((2q_{ij}-1)\tanh\frac{u_j + \sum_{k\ne i} m_{k\to j}}{2}\right), \qquad u_i' = u_i + \sum_j m_{j\to i}.$$
#
# This is belief propagation, which gives exact probabilities on chains. For a certain link it simply adds the two log-odds: if one second says "probably mask" and the next "certainly not", the surer one wins. Clips without links keep their prediction.


# %%
# ------------------------------------------------------------
# belief propagation over the links
# ------------------------------------------------------------
def combine(probabilities, links, rounds=30):
    """Ensemble probabilities -> probabilities that also use the linked clips."""
    i, j, p = links
    chosen = p > MIN_LINK
    i, j, strength = i[chosen], j[chosen], np.clip(p[chosen], 0, 0.995)                # strength = 2q - 1
    own = np.log(np.clip(probabilities, 1e-4, 1 - 1e-4) / np.clip(1 - probabilities, 1e-4, 1 - 1e-4))
    source, target, strength = np.r_[i, j], np.r_[j, i], np.r_[strength, strength]
    reverse = np.r_[np.arange(len(i), 2 * len(i)), np.arange(len(i))]
    messages = np.zeros(len(source))
    for _ in range(rounds):
        belief = own + np.bincount(target, messages, len(own))
        messages = 2 * np.arctanh(strength * np.tanh(np.clip(belief[source] - messages[reverse], -30, 30) / 2))
    return 1 / (1 + np.exp(-(own + np.bincount(target, messages, len(own)))))


def contradictions(probabilities, links, low=0.5):
    i, j, p = links
    chosen = p > low
    return int(np.sum((probabilities[i[chosen]] >= 0.5) != (probabilities[j[chosen]] >= 0.5))), int(chosen.sum())


combined_oof = combine(ensemble_oof, labelled_links)
before_right, after_right = (ensemble_oof >= 0.5) == labels, (combined_oof >= 0.5) == labels
print(f"labelled clips, out of fold: {before_right.mean():.4f} -> {after_right.mean():.4f} with links "
      f"(fixes {np.sum(after_right & ~before_right)}, breaks {np.sum(before_right & ~after_right)})")
for name, values in zip(MEMBERS, out_of_fold):
    print(f"  {name:32s} {accuracy(values, labels):.4f} -> {accuracy(combine(values, labelled_links), labels):.4f}")

# the labelled set contains more of each recording than the test set: repeat with as few links as the test set has
results = []
for _ in range(8):
    sample = np.sort(random.choice(LABELLED, int(LABELLED * shares["test"] / shares["labelled"]), replace=False))
    i, j, scores = score_pairs(sample, sample)
    links = (i, j, link_probabilities(i, j, scores, len(sample), len(sample))[0])
    results.append((accuracy(ensemble_oof[sample], labels[sample]), accuracy(combine(ensemble_oof[sample], links), labels[sample])))
thin_before, thin_after = np.mean(results, axis=0)
print(f"labelled clips thinned out to the link density of the test set: {thin_before:.4f} -> {thin_after:.4f}, "
      f"{(thin_after - thin_before) / (1 - thin_before):.0%} of the errors removed")

wrong, total = contradictions(ensemble_test, test_links)
print(f"\ntest set: submission 30 contradicts itself on {wrong} of {total} links (p > 0.5)")
combined_test = combine(ensemble_test, test_links)
wrong, total = contradictions(combined_test, test_links)
print(f"          after combining: {wrong}")


# %% [markdown]
# ## Figure: the checks and the changed clips


# %%
# ------------------------------------------------------------
# figure: label agreement by link probability; the changed test predictions
# ------------------------------------------------------------
figure, axes = plt.subplots(1, 2, figsize=(13, 4.3), constrained_layout=True)
i, j, p = labelled_links
borders = np.array([0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97, 0.995, 1.0001])
middle, agreement = [], []
for low, high in zip(borders[:-1], borders[1:]):
    chosen = (p >= low) & (p < high)
    middle.append(p[chosen].mean())
    agreement.append(2 * np.mean(labels[i[chosen]] == labels[j[chosen]]) - 1)
axes[0].plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1, label="perfectly calibrated")
axes[0].plot(middle, agreement, color=BLUE, marker="o", linewidth=2, label="labelled clips")
axes[0].set_xlabel("link probability (matcher, no labels used)")
axes[0].set_ylabel("share of real links (from the labels)")
axes[0].set_title("Are the link probabilities honest?")
changed = (combined_test >= 0.5) != (ensemble_test >= 0.5)
axes[1].scatter(ensemble_test[~changed], combined_test[~changed], s=6, color="#c9c9c9", edgecolors="none", label="same label")
axes[1].scatter(ensemble_test[changed], combined_test[changed], s=18, color=ORANGE, edgecolors="none",
                label=f"changed ({changed.sum()})")
axes[1].axhline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[1].axvline(0.5, color=GRAY, linewidth=0.8, linestyle=":")
axes[1].set_xlabel("P(mask), ensemble of submission 30")
axes[1].set_ylabel("P(mask), with links")
axes[1].set_title("Test clips")
for axis in axes:
    axis.legend(frameon=False, loc="upper left")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(LINKS_FIGURE, dpi=150)
plt.show()


# %% [markdown]
# ## Submission 31: the ensemble + links
#
# The careful version: it only changes clips that contradict a neighbour.


# %%
# ------------------------------------------------------------
# submission31.csv
# ------------------------------------------------------------
def write_submission(path, probabilities):
    answer = (probabilities >= 0.5).astype(int)
    different = answer != (ensemble_test >= 0.5)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, answer))
    print(f"saved {path.name}: {different.sum()} labels changed against submission 30 ({np.sum(different & (answer == 1))} "
          f"to mask, {np.sum(different & (answer == 0))} to no mask); predicted masked {answer.mean():.3f}")


write_submission(SUBMISSION_FILE, combined_test)


# %% [markdown]
# # Part 2: one speaker at a time
#
# Links compare a clip with one or two neighbours. But a test speaker has hundreds of clips, and looking at all of them together shows a different kind of mistake: the **tilt**. To a model that has never heard him, one man's normal voice may sound "masked". Then *all* his clips get too much *mask* evidence, and the model is sure of itself and wrong. A link can't repair that, because the neighbour has the same tilt.
#
# In the labelled data every speaker was recorded with and without a mask, about equally often: between 41% and 67% of each speaker's clips are masked. So if the ensemble calls 90% of one test speaker's clips *mask*, it is hearing the voice and not the mask.
#
# **Who is speaking isn't given, so it has to be found from the sound.** There is a trap: the masked and the unmasked recordings of *one* person also sound different. Taking them for two people and "balancing" each would destroy correct answers. So the speakers are found in two steps:
#
# 1. **Small groups** of about 60 clips that sound alike (k-means on the voice comparison from above). Such a group is usually a part of one recording.
# 2. **Joining the groups of one person.** How different can two recordings of the same person sound? The labelled speakers show it: for each of them, the small groups' averages differ by some amount in every direction, the mask's effect included. With $S_r$ the covariance of these differences, two groups with averages $c_1, c_2$ are compared by $d^2 = (c_1-c_2)^\top (2S_r + \dots)^{-1} (c_1-c_2)$ (plus a term for the noise of an average of 60 clips). Differences that also occur *within* one person hardly count. Hierarchical clustering (Ward) joins the groups up to a fixed distance.
#
# The settings were chosen on labelled speakers that were left out, judging only how well the speakers were found: about 9 of 10 clips ended up with the right person, and the true mask share of a found speaker was off by 0.01 on average. Two similar voices are sometimes taken for one person, which does little harm.


# %%
# ------------------------------------------------------------
# finding speakers
# ------------------------------------------------------------
def linked_space(name, rows):
    """Voice vectors of one set's clips, averaged a little over linked neighbours."""
    links = [(*sure["labelled"], 1.0)] + ([(*sure["test"], OWN_LINK_WEIGHT)] if name == "test" else [])
    space = voice_space(links, rows)[rows]
    position = np.full(CLIPS, -1)
    position[rows] = np.arange(len(rows))
    left, right = (position[side] for side in sure[name])
    for _ in range(2):
        mixed = space.copy()
        np.add.at(mixed, left, 0.7 * space[right])
        np.add.at(mixed, right, 0.7 * space[left])
        space = mixed / np.linalg.norm(mixed, axis=1, keepdims=True)
    return space


def small_groups(space, count, seed, restarts=10):
    return KMeans(count, n_init=restarts, random_state=seed).fit(space).labels_


def averages(values, groups):
    return np.stack([values[groups == k].mean(0) for k in range(groups.max() + 1)]), np.bincount(groups)


def person_statistics(speakers):
    """How much recordings of one labelled speaker differ (covariance of group averages), and the spread of single clips."""
    between, clips = [], []
    for speaker in np.unique(speakers):
        for seed in range(2):
            rows = np.flatnonzero(speakers == speaker)
            rows = np.sort(np.random.default_rng(seed).choice(rows, min(len(rows), 300), replace=False))
            groups = small_groups(labelled_space[rows], max(2, len(rows) // GROUP_SIZE), seed)
            means, sizes = averages(voice_profile[rows], groups)
            difference = means - np.average(means, axis=0, weights=sizes)
            between.append((difference * sizes[:, None]).T @ difference / sizes.sum() * len(sizes) / (len(sizes) - 1))
            clips.append(np.cov(voice_profile[rows].T, bias=True))
    return np.mean(between, axis=0), np.mean(clips, axis=0)


def find_speakers(space, profile, between, clips):
    """Speaker number of every clip."""
    together = np.zeros((len(space), len(space)), dtype=np.float32)
    for number in range(GROUPINGS):
        groups = small_groups(space, round(len(space) / GROUP_SIZE) + 2 * number, number)
        means, sizes = averages(profile, groups)
        spread = 2 * between + 2 * clips / np.median(sizes) + 0.5 * np.trace(between) / len(between) * np.eye(len(between))
        difference = means[:, None] - means[None]
        distance = np.sqrt(np.einsum("abi,ij,abj->ab", difference, np.linalg.inv(spread), difference))
        people = fcluster(linkage(squareform(distance, checks=False), "ward"), SAME_PERSON, "distance")[groups]
        together += (people[:, None] == people[None]) / GROUPINGS
    return fcluster(linkage(squareform(1 - together, checks=False), "average"), 0.5, "distance") - 1


start = time.time()
labelled_space, test_space = linked_space("labelled", labelled_rows), linked_space("test", test_rows)
# how many labelled speakers? The silhouette (how clearly the groups are separated) rises up to the right number and then
# stays flat, because further groups only split people. So the smallest count that reaches the plateau is taken.
groupings = {count: small_groups(labelled_space, count, SEED, restarts=50) for count in range(8, 17)}
silhouettes = {count: silhouette_score(labelled_space, groups) for count, groups in groupings.items()}
speaker_count = min(count for count, value in silhouettes.items() if value >= max(silhouettes.values()) - 0.005)
labelled_speakers = groupings[speaker_count]
print("silhouette by number of groups: " + ", ".join(f"{count}: {value:.3f}" for count, value in silhouettes.items()))
left, right = sure["labelled"]
print(f"labelled clips: {speaker_count} speakers; linked clips in the same group: "
      f"{np.mean(labelled_speakers[left] == labelled_speakers[right]):.1%}")
labelled_shares = np.array([labels[labelled_speakers == k].mean() for k in range(speaker_count)])
print(f"  their true mask shares: {np.round(np.sort(labelled_shares), 2)}")

# what a voice sounds like: 40 principal components + pitch (25, 50, 75%), so that pitch counts enough
pitch_part = (pitch[:, 1:4] - pitch[:, 2].mean()) / pitch[:, 2].std() * 2
voice_profile = np.hstack((voices[:, :40], pitch_part))
between, clips = person_statistics(labelled_speakers)
test_speakers = find_speakers(test_space, voice_profile[test_rows], between, clips)
print(f"\ntest clips: {np.sum(np.bincount(test_speakers) >= SMALLEST_SPEAKER)} speakers with at least {SMALLEST_SPEAKER} clips "
      f"| {time.time() - start:.0f} s")
for speaker in sorted(np.unique(test_speakers), key=lambda k: np.median(pitch[test_rows][test_speakers == k, 2])):
    own = test_speakers == speaker
    if own.sum() >= SMALLEST_SPEAKER:
        print(f"  {own.sum():4d} clips, pitch {2 ** np.median(pitch[test_rows][own, 2]):3.0f} Hz: submission 30 calls "
              f"{np.mean(ensemble_test[own] >= 0.5):.0%} of them masked")


# %% [markdown]
# ## Removing the tilt, and asking the rest of the recording
#
# **The tilt.** A speaker's log-odds $u_i$ are a mixture of his masked and his unmasked clips. Two overlapping bell curves with averages $a < b$ and the same width are fitted to them (expectation–maximisation; the two shares are pulled gently towards one half). The border between mask and no mask then belongs halfway between the two averages, not at 0:
#
# $$u_i \leftarrow u_i - \tfrac{a+b}{2}.$$
#
# **Votes.** Without the tilt, other clips of the same speaker become useful witnesses. The 15 that sound most like clip $i$ mostly come from the same recording, with the same mask label. Each gives a vote between $-1$ and $1$, depending on how sure it is, and their average is added:
#
# $$u_i \leftarrow u_i + \frac{1}{15}\sum_{j \in N(i)} \tanh\frac{u_j}{2}.$$
#
# Finally the links are applied as before.
#
# **A safety check.** What if a found "speaker" is only one half of a person, say all masked? Then there is nothing to separate, and a border through the middle would cut at random. The links reveal it: two consecutive seconds belong on the same side. On left-out labelled speakers, linked clips stayed together in 74% of the cases for whole speakers, but only in 59% if all clips had the same label. So a speaker's tilt is only removed if at least 62% of his linked pairs end up on the same side of the new border.


# %%
# ------------------------------------------------------------
# tilt, votes, links
# ------------------------------------------------------------
def two_curves(values):
    """Averages of two bell curves of equal width fitted to one speaker's log-odds."""
    middle = np.median(values)
    low, high = values[values <= middle].mean(), values[values > middle].mean()
    width, share, count = max(values.std() / 2, 1e-3), 0.5, len(values)
    for _ in range(200):
        evidence = ((values - low) ** 2 - (values - high) ** 2) / (2 * width**2) + np.log(share / (1 - share))
        masked = 1 / (1 + np.exp(-np.clip(evidence, -50, 50)))
        share = (masked.sum() + 0.25 * count) / (1.5 * count)
        high, low = (masked * values).sum() / masked.sum(), ((1 - masked) * values).sum() / (1 - masked).sum()
        width = max(np.sqrt((masked * (values - high) ** 2 + (1 - masked) * (values - low) ** 2).mean()), 1e-3)
    return low, high


def listen_to_speakers(probabilities, speakers, space, links):
    """Ensemble probabilities -> probabilities without each speaker's tilt and with the votes of similar clips."""
    log_odds = np.log(np.clip(probabilities, 1e-4, 1 - 1e-4) / np.clip(1 - probabilities, 1e-4, 1 - 1e-4))
    left, right = (side[links[2] > 0.7] for side in links[:2])
    tilts, support = np.zeros(len(log_odds)), {}
    for speaker in np.unique(speakers):
        own = speakers == speaker
        if own.sum() >= SMALLEST_SPEAKER:
            border = np.mean(two_curves(log_odds[own]))
            inside = own[left] & own[right]
            together = np.mean((log_odds[left[inside]] >= border) == (log_odds[right[inside]] >= border)) if inside.any() else 1.0
            support[speaker] = (together, int(inside.sum()))
            if inside.sum() < BORDER_LINKS or together >= BORDER_SUPPORT:
                tilts[own] = border
    log_odds, votes = log_odds - tilts, np.zeros(len(log_odds))
    for speaker in np.unique(speakers):
        own = np.flatnonzero(speakers == speaker)
        if len(own) >= SMALLEST_SPEAKER:
            similarity = space[own] @ space[own].T
            np.fill_diagonal(similarity, -9)
            votes[own] = np.tanh(log_odds[own[np.argsort(-similarity, axis=1)[:, :VOTERS]]] / 2).mean(1)
    return 1 / (1 + np.exp(-(log_odds + votes))), tilts, support


speaker_test, tilts, support = listen_to_speakers(ensemble_test, test_speakers, test_space, test_links)
final_test = combine(speaker_test, test_links)
speaker_oof = listen_to_speakers(ensemble_oof, labelled_speakers, labelled_space, labelled_links)[0]
print(f"labelled clips, out of fold (known speakers, so there is little tilt to remove): links {accuracy(combined_oof, labels):.4f}, "
      f"speakers + links {accuracy(combine(speaker_oof, labelled_links), labels):.4f}")
wrong, total = contradictions(speaker_test, test_links)
print(f"test set: contradictions between linked clips {contradictions(ensemble_test, test_links)[0]} -> {wrong} of {total} "
      "after removing the tilt and adding the votes, before the links are used")
print("\nspeaker: clips, pitch | called masked by submission 30 -> finally | border moved to (log-odds) | linked pairs on the same "
      "side of it | labels changed")
for speaker in sorted(np.unique(test_speakers), key=lambda k: np.median(pitch[test_rows][test_speakers == k, 2])):
    own = test_speakers == speaker
    if own.sum() >= SMALLEST_SPEAKER:
        print(f"  {own.sum():4d} clips, {2 ** np.median(pitch[test_rows][own, 2]):3.0f} Hz | {np.mean(ensemble_test[own] >= 0.5):.0%} -> "
              f"{np.mean(final_test[own] >= 0.5):.0%} | {tilts[own][0]:+.2f} | {support[speaker][0]:.0%} of {support[speaker][1]} | "
              f"{np.sum((final_test[own] >= 0.5) != (ensemble_test[own] >= 0.5))}")


# %% [markdown]
# ## Figure: the test speakers


# %%
# ------------------------------------------------------------
# figure: mask share per speaker; log-odds of the test speakers
# ------------------------------------------------------------
people = [k for k in np.unique(test_speakers) if np.sum(test_speakers == k) >= SMALLEST_SPEAKER]
people = sorted(people, key=lambda k: np.median(pitch[test_rows][test_speakers == k, 2]))
figure, axes = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": (1, 1.6)})
axes[0].axhspan(labelled_shares.min(), labelled_shares.max(), color="#e8f0fb", label="range of the labelled speakers (truth)")
for position, speaker in enumerate(people):
    own = test_speakers == speaker
    shares_shown = np.mean(ensemble_test[own] >= 0.5), np.mean(final_test[own] >= 0.5)
    axes[0].plot([position, position], shares_shown, color="#c9c9c9", zorder=1)
    axes[0].scatter(position, shares_shown[0], color=ORANGE, zorder=2, label="submission 30" if position == 0 else None)
    axes[0].scatter(position, shares_shown[1], color=GREEN, marker="s", zorder=2, label="speakers + links" if position == 0 else None)
names_shown = [f"{2 ** np.median(pitch[test_rows][test_speakers == k, 2]):.0f} Hz\n{np.sum(test_speakers == k)}" for k in people]
axes[0].set_xticks(range(len(people)), names_shown, fontsize=8)
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("share of clips called masked")
axes[0].set_title("Test speakers (pitch, number of clips)")
axes[0].legend(frameon=False, loc="lower right", fontsize=8)
log_odds = np.log(np.clip(ensemble_test, 1e-4, 1 - 1e-4) / np.clip(1 - ensemble_test, 1e-4, 1 - 1e-4))
for position, speaker in enumerate(people):
    own = test_speakers == speaker
    heights, borders = np.histogram(log_odds[own], bins=40, range=(-5, 5))
    heights = heights / heights.max() * 0.85
    axes[1].fill_between((borders[:-1] + borders[1:]) / 2, position, position + heights, color=BLUE, alpha=0.6, step="mid")
    axes[1].plot([tilts[own][0]] * 2, [position, position + 0.9], color=ORANGE, linewidth=2,
                 label="border between mask and no mask for this speaker" if position == 0 else None)
axes[1].axvline(0, color=GRAY, linestyle=":", linewidth=1, label="border used by submission 30")
axes[1].set_yticks(np.arange(len(people)) + 0.3, [name.split("\n")[0] for name in names_shown], fontsize=8)
axes[1].set_xlabel("log-odds of mask, submission 30")
axes[1].set_title("Each speaker's predictions: the middle is not always at 0")
axes[1].legend(frameon=False, loc="upper left", fontsize=8)
for axis in axes:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(SPEAKERS_FIGURE, dpi=150)
plt.show()


# %% [markdown]
# ## Submission 32: speakers + links
#
# The bold version: it also corrects whole speakers. The main risk is a speaker group that is really only the masked (or unmasked) half of a person, which the check above should catch.


# %%
# ------------------------------------------------------------
# submission32.csv
# ------------------------------------------------------------
write_submission(SPEAKER_SUBMISSION_FILE, final_test)
print(f"submissions 31 and 32 differ on {np.sum((final_test >= 0.5) != (combined_test >= 0.5))} test clips")
