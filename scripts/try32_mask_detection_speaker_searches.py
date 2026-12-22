# try 32: submission 32 sorted the test clips by speaker once, with a random search; on labelled
# speakers the models never heard, one search scored up to 2 points better or worse than another
# run: python scripts/try32_mask_detection_speaker_searches.py

import matplotlib

matplotlib.use("Agg")     # figures are saved to files, never shown in a window


# ------------------------------------------------------------
# paths, settings and try 31's code
# ------------------------------------------------------------
import ast
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import silhouette_score

# the repository root is the first folder (here or above) that holds train.txt
ROOT_DIR = Path.cwd().resolve()
for parent in (ROOT_DIR, *ROOT_DIR.parents):
    if (parent / "train.txt").exists():
        ROOT_DIR = parent
        break
OUTPUT_DIR = ROOT_DIR / "mask_model_output"
TRY31_SCRIPT = ROOT_DIR / "scripts" / "try31_mask_detection_clip_links.py"


def load_try31(functions):
    # run try 31's imports, its settings (upper-case names with plain values, such as VOTERS = 15 or
    # MEMBERS) and the named functions, so that both tries use the very same code
    tree = ast.parse(TRY31_SCRIPT.read_text(encoding="utf-8"))

    def is_setting(node):
        if not isinstance(node, ast.Assign):
            return False
        names = [name for target in node.targets for name in ast.walk(target) if isinstance(name, ast.Name)]
        try:
            ast.literal_eval(node.value)                  # paths and devices are not plain values
        except (ValueError, TypeError, SyntaxError):
            return False
        return all(name.id.isupper() for name in names)

    chosen = [node for node in tree.body
              if isinstance(node, (ast.Import, ast.ImportFrom)) or is_setting(node)
              or (isinstance(node, ast.FunctionDef) and node.name in functions)]
    found = {node.name for node in chosen if isinstance(node, ast.FunctionDef)}
    assert found == set(functions), f"not in try 31: {set(functions) - found}"
    exec(compile(ast.Module(chosen, type_ignores=[]), str(TRY31_SCRIPT), "exec"), globals())


load_try31(["read_manifest", "read_audio", "accuracy", "describe_clip", "voice_numbers", "voice_space",
            "combine", "contradictions", "linked_space", "small_groups", "averages", "person_statistics",
            "find_speakers", "two_curves", "listen_to_speakers"])

SPLITS = (("train.txt", ROOT_DIR / "train" / "train"),
          ("validation.txt", ROOT_DIR / "validation" / "validation"),
          ("test.txt", ROOT_DIR / "test" / "test"))
LINKS_FILE = OUTPUT_DIR / "clip_links.npz"                # written by try 31: the links submission 32 used
FIGURE = OUTPUT_DIR / "speaker_searches.png"
BASE_SUBMISSION = ROOT_DIR / "submissions" / "submission30.csv"           # the five members, 0.856
LINKS_SUBMISSION = ROOT_DIR / "submissions" / "submission31.csv"          # 30 + links, 0.859
SPEAKER_SUBMISSION = ROOT_DIR / "submissions" / "submission32.csv"        # 30 + one speaker search + links, 0.902
SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission33.csv"           # 10 searches averaged, then links
TWO_ROUNDS_SUBMISSION_FILE = ROOT_DIR / "submissions" / "submission34.csv"  # the same, then a second round

SEARCHES = 10              # speaker searches, each as random as the one of submission 32
SURE_LINK = 0.9            # links this likely teach the voice comparison which clips share a recording


# The five members must reproduce submission 30, and with the saved links submission 31 exactly:
# then the links are the ones submission 32 used.


# ------------------------------------------------------------
# the clips, the five members, the links
# ------------------------------------------------------------
start = time.time()
manifests = [(directory, *read_manifest(ROOT_DIR / manifest)) for manifest, directory in SPLITS]
audio = np.stack([read_audio(directory / name) for directory, names, _ in manifests for name in names])
labels = np.array(manifests[0][2] + manifests[1][2])
test_names = manifests[2][1]
LABELLED, CLIPS = len(labels), len(audio)
labelled_rows, test_rows = np.arange(LABELLED), np.arange(LABELLED, CLIPS)


def read_labels(path):
    # a submission's labels, in the order of test.txt
    with path.open(encoding="utf-8") as file:
        rows = {row["name"]: int(row["label"]) for row in csv.DictReader(file)}
    return np.array([rows[name] for name in test_names])


out_of_fold, test = [], []
for name, (file, oof_key, test_key) in MEMBERS.items():
    saved = np.load(OUTPUT_DIR / file)
    assert np.array_equal(saved["labels"], labels) and list(saved["names"]) == test_names, name
    out_of_fold.append(saved[oof_key])
    test.append(saved[test_key])
ensemble_oof, ensemble_test = np.mean(out_of_fold, axis=0), np.mean(test, axis=0)
assert np.array_equal(read_labels(BASE_SUBMISSION), ensemble_test >= 0.5), "submission 30 not reproduced"

# links (left clip, right clip, probability), numbered within their own set
saved = np.load(LINKS_FILE)
assert list(saved["names"]) == test_names
labelled_links, test_links = ((saved[f"{name}_left"], saved[f"{name}_right"], saved[f"{name}_p"])
                              for name in ("labelled", "test"))
assert np.array_equal(read_labels(LINKS_SUBMISSION), combine(ensemble_test, test_links) >= 0.5), \
    "submission 31 not reproduced from the saved links"
submission32 = read_labels(SPEAKER_SUBMISSION)
print(f"{LABELLED} labelled and {len(test_names)} test clips | submissions 30 and 31 reproduced | "
      f"test links with p > 0.5: {np.sum(test_links[2] > 0.5)} | {time.time() - start:.0f} s")


# as in try 31


# ------------------------------------------------------------
# voices, and the twelve labelled speakers
# ------------------------------------------------------------
start = time.time()
voices, pitch = voice_numbers()
sure = {}
for name, rows, (i, j, p) in (("labelled", labelled_rows, labelled_links), ("test", test_rows, test_links)):
    chosen = p > SURE_LINK
    sure[name] = (rows[i[chosen]], rows[j[chosen]])
labelled_space, test_space = linked_space("labelled", labelled_rows), linked_space("test", test_rows)

# how many labelled speakers? The silhouette rises up to the right number and then stays flat,
# so the smallest count that reaches the plateau is taken
groupings = {count: small_groups(labelled_space, count, restarts=50) for count in range(8, 17)}
silhouettes = {count: silhouette_score(labelled_space, groups) for count, groups in groupings.items()}
speaker_count = min(count for count, value in silhouettes.items() if value >= max(silhouettes.values()) - 0.005)
labelled_speakers = groupings[speaker_count]
labelled_shares = np.array([labels[labelled_speakers == k].mean() for k in range(speaker_count)])
print(f"labelled clips: {speaker_count} speakers, true mask shares {np.round(np.sort(labelled_shares), 2)} "
      f"| {time.time() - start:.0f} s")

# what a voice sounds like: 40 principal components + pitch (25, 50, 75%), so that pitch counts enough
pitch_part = (pitch[:, 1:4] - pitch[:, 2].mean()) / pitch[:, 2].std() * 2
voice_profile = np.hstack((voices[:, :40], pitch_part))


# each search is try 31's: small groups of similar clips joined into people, then per person the
# tilt removed (with the safety check) and the votes of the 15 most similar clips


# ------------------------------------------------------------
# ten speaker searches
# ------------------------------------------------------------
def log_odds(probabilities):
    clipped = np.clip(probabilities, 1e-4, 1 - 1e-4)
    return np.log(clipped / (1 - clipped))


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


start = time.time()
searches = []
for search in range(SEARCHES):
    # how much recordings of one labelled speaker differ is estimated anew for every search
    between, spread = person_statistics(labelled_speakers)
    speakers = find_speakers(test_space, voice_profile[test_rows], between, spread)
    corrected, tilts, support = listen_to_speakers(ensemble_test, speakers, test_space, test_links)
    alone = combine(corrected, test_links) >= 0.5          # this search alone, as submission 32
    searches.append({"speakers": speakers, "corrected": corrected, "alone": alone})
    people = np.sum(np.bincount(speakers) >= SMALLEST_SPEAKER)
    print(f"search {search + 1:2d}: {people} speakers with at least {SMALLEST_SPEAKER} clips, borders moved for "
          f"{sum(1 for k in support if support[k][1] < BORDER_LINKS or support[k][0] >= BORDER_SUPPORT)} | alone: "
          f"{np.sum(alone != submission32):3d} labels differ from submission 32, called masked {alone.mean():.3f} "
          f"| {time.time() - start:.0f} s")

alone = np.array([s["alone"] for s in searches])
pairs = [(a, b) for a in range(SEARCHES) for b in range(a + 1, SEARCHES)]
print(f"\ntwo single searches disagree on {np.mean([np.sum(alone[a] != alone[b]) for a, b in pairs]):.0f} test clips "
      f"on average; {np.sum(alone.min(0) != alone.max(0))} clips get both answers from some searches")


# submission 33: u_i = (1/10) sum_s w_i^(s), the log-odds after search s, then the links (belief
# propagation)


# ------------------------------------------------------------
# Submission 33: the searches averaged, then the links
# ------------------------------------------------------------
average = sigmoid(np.mean([log_odds(s["corrected"]) for s in searches], axis=0))     # before the links
round_one = combine(average, test_links)
# the second round starts from the average before the links, so that the links count only once
second = [listen_to_speakers(average, s["speakers"], test_space, test_links)[0] for s in searches]
round_two = combine(sigmoid(np.mean([log_odds(values) for values in second], axis=0)), test_links)

# on the labelled clips the speakers are known to the models, so there is little to correct (try
# 31: 0.970 with links, 0.968 with speakers and links); this shows what a second round costs there
oof_links = combine(ensemble_oof, labelled_links)
oof_corrected = listen_to_speakers(ensemble_oof, labelled_speakers, labelled_space, labelled_links)[0]
oof_one = combine(oof_corrected, labelled_links)
oof_second = listen_to_speakers(oof_corrected, labelled_speakers, labelled_space, labelled_links)[0]
oof_two = combine(oof_second, labelled_links)
print(f"labelled clips, out of fold: ensemble {accuracy(ensemble_oof, labels):.4f}, "
      f"links {accuracy(oof_links, labels):.4f}, speakers + links {accuracy(oof_one, labels):.4f}, "
      f"second round {accuracy(oof_two, labels):.4f}")

for name, values in (("submission 33", round_one), ("submission 34", round_two)):
    answer = values >= 0.5
    wrong, total = contradictions(values, test_links)
    print(f"{name}: {np.sum(answer != submission32)} labels differ from submission 32, "
          f"{np.sum(answer != (ensemble_test >= 0.5))} from submission 30; contradictions between linked clips "
          f"(p > 0.5): {wrong} of {total}; called masked {answer.mean():.3f}")
print(f"submissions 33 and 34 differ on {np.sum((round_one >= 0.5) != (round_two >= 0.5))} test clips")


# Left: the share of searches that call a disputed clip masked; right: how far every single search
# and submissions 33 and 34 are from submission 32.


# ------------------------------------------------------------
# how much the searches agree
# ------------------------------------------------------------
share = alone.mean(0)
disputed = (share > 0) & (share < 1)
figure, axes = plt.subplots(1, 2, figsize=(13, 4.3), constrained_layout=True)
axes[0].hist(share[disputed], bins=(np.arange(SEARCHES + 2) - 0.5) / SEARCHES, color=BLUE, rwidth=0.85)
axes[0].set_xlabel("share of single searches that call the clip masked")
axes[0].set_ylabel("test clips")
axes[0].set_title(f"The {disputed.sum()} clips on which single searches disagree")
differences = [np.sum(a != submission32) for a in alone]
axes[1].bar(np.arange(1, SEARCHES + 1), differences, color=GRAY, label="one search alone")
axes[1].axhline(np.sum((round_one >= 0.5) != submission32), color=BLUE, linewidth=2, label="submission 33")
axes[1].axhline(np.sum((round_two >= 0.5) != submission32), color=ORANGE, linewidth=2, linestyle="--",
                label="submission 34")
axes[1].set_xlabel("search")
axes[1].set_ylabel("labels that differ from submission 32")
axes[1].set_xticks(np.arange(1, SEARCHES + 1))
axes[1].set_ylim(0, 1.35 * max(differences + [np.sum((round_two >= 0.5) != submission32)]))
axes[1].set_title("Distance from submission 32")
axes[1].legend(frameon=False, loc="upper left", ncols=3)
for axis in axes:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
figure.savefig(FIGURE, dpi=150)
plt.close("all")


# ------------------------------------------------------------
# the two submissions
# ------------------------------------------------------------
def write_submission(path, probabilities):
    answer = (probabilities >= 0.5).astype(int)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("name", "label"))
        writer.writerows(zip(test_names, answer))
    different = answer != submission32
    print(f"saved {path.name}: {different.sum()} labels changed against submission 32 "
          f"({np.sum(different & (answer == 1))} to mask, {np.sum(different & (answer == 0))} to no mask); "
          f"predicted masked {answer.mean():.3f}")


write_submission(SUBMISSION_FILE, round_one)
write_submission(TWO_ROUNDS_SUBMISSION_FILE, round_two)
