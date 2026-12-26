# Scripts

One plain Python script per try; the table below says what each one writes and which tries it needs first. The code is explained by comments next to the lines they describe, and the audio functions start with a short "vars:" list of what their variables mean.

The notebooks the tries were run in are in [`notebooks/`](../notebooks/), with their outputs. Every submission file is in [`submissions/`](../submissions/), and that is where the scripts and notebooks write them. Below the list of scripts, this file explains [what each submission tried to solve](#what-each-submission-tried-to-solve) and [how the tricks work](#the-tricks-and-how-they-work). The formulas and all the numbers, including the private leaderboard scores, are in [`docs/submissions.md`](../docs/submissions.md).

**Final result: 2nd place**, private score 0.898 (submission 33; public 0.910). Scores below are public ones, because those were the only ones visible when each decision was taken.

Run a script from the repository root (or any folder inside it), with the CUDA build of PyTorch from `requirements.txt`:

```
python scripts/try11_mask_detection_sincnet_attention.py
```

Figures go to `mask_model_output/`, submissions to `submissions/`, and nothing opens a window.

**Seeds.** Only the split into folds is seeded (`SEED = 42` in `make_folds`). Every script uses the same folds, and later scripts check this against the saved checkpoints. Everything else is not seeded, so a rerun gives slightly different models. Two other fixed seeds stay:
- try 13's `SEARCH_SEED`, so that a resumed search draws the same configurations;
- try 31's `HELD_OUT_SEED`, because the saved matcher is reused.

**Reused code.** Tries 16 and 22–30 run the definitions of the script that trained a member, everything above its line `# ===== end of definitions: everything below loads the data and trains =====`. That gives them the exact model, features, TTA and AdaBN of that member. Keep that marker line in tries 7b, 8, 9, 11 and 17.

| script | writes | needs first |
|---|---|---|
| `try01_mask_detection_training.py` | `submission.csv` (→ submission 1) | – |
| `try02_mask_detection_training.py` | `submission.csv` (→ submission 2) | – |
| `try03_mask_detection_training.py` | `submission.csv` (→ submission 3) | – |
| `try04_mask_detection_training.py` | `submission4.csv` | – |
| `try05_mask_detection_transformer.py` | `submission5.csv` | try 4 |
| `try06_mask_detection_sincnet_single.py` | `submission6.csv` | try 5 |
| `try06b_sincnet_only_submission.py` | `submission7.csv` | try 6 |
| `try07b_mask_detection_sincnet_cv_long.py` | `submission8.csv`, `submission9.csv` (member C) | try 5 |
| `try08_mask_detection_cnn_swa.py` | `submission10.csv` (member A) | tries 4, 5, 7b |
| `try09_mask_detection_transformer_swa.py` | `submission11.csv` (member B) | tries 4, 5, 7b, 8 |
| `try10_mask_detection_sincnet_single_swa.py` | `submission12.csv` | try 7b |
| `try11_mask_detection_sincnet_attention.py` | `submission13.csv`, `submission14.csv` (member D) | tries 5, 7b, 8, 9 |
| `try12_adabn_ensemble_submission.py` | `submission16.csv` | tries 7b, 8, 9, 11 |
| `subset_submission.py` | `submission_<members>_newest.csv`: a subset of the members, as a diagnostic | tries 7b, 8, 9, 11 (and 17-20) |
| `try13_mask_detection_random_sincnets.py` | `submission17.csv`, `submission18.csv` ¹ | tries 5, 7b, 8, 9, 11 |
| `try14_mask_detection_sincnet_linear.py` | `submission17.csv` ¹ | tries 5, 7b, 8, 9, 11, 12 |
| `try15_mask_detection_speaker_clusters.py` | `submission17.csv` (only if `WRITE_SUBMISSION`) ¹ | tries 7b, 8, 9, 11, 12 |
| `try16_mask_detection_tent.py` | `submission18.csv` ¹ | tries 7b, 8, 9, 11, 12 |
| `try17_mask_detection_pseudo_labels_d.py` | `submission17.csv` | tries 7b, 8, 9, 11, 12 |
| `try18_mask_detection_pseudo_labels_c.py` | `submission18.csv` | try 17 |
| `try19_mask_detection_pseudo_labels_b.py` | `submission19.csv` ¹ | tries 12, 17 |
| `try20_mask_detection_pseudo_labels_a.py` | `submission20.csv` ¹ | tries 12, 17 |
| `try21_threshold_submission.py` | `submission19.csv` | try 17 |
| `try22_mask_detection_dann_d.py` | `submission20.csv` (final D) | try 17 |
| `try23_mask_detection_dann_c.py` | `submission21.csv` (final C) | tries 7b, 22 |
| `try24_mask_detection_dann_ab.py` | `submission22.csv`, `submission23.csv` | try 23 |
| `try25_mask_detection_pseudo_dann_b.py` | `submission24.csv` (final B) | tries 9, 23, 24 |
| `try26_mask_detection_pseudo_dann_a.py` | `submission25.csv` | tries 24, 25 |
| `try27_mask_detection_pseudo_dann_c.py` | `submission26.csv` | tries 18, 25, 26 |
| `try28_mask_detection_linear_cnn.py` | `submission27.csv` ¹ | tries 8, 25 |
| `try29_mask_detection_fisher_vectors.py` | `submission28.csv` | try 25 |
| `try30_mask_detection_fisher_network.py` | `submission29.csv`; with `F_WEIGHT = 1.0` saved as `submission30.csv` (member F) | try 25 |
| `try31_mask_detection_clip_links.py` | `submission31.csv`, `submission32.csv` | tries 8, 22, 23, 25, 30 |
| `try32_mask_detection_speaker_searches.py` | `submission33.csv`, `submission34.csv` | try 31 |

¹ Never submitted. They write a file name that a submitted try uses too (try 13's `submission17.csv`
is not the submitted submission 17), so running one of them replaces that submission file.

Tries 1–3 write `submission.csv`; those files were renamed by hand.

**Running a script overwrites its earlier outputs**: its submission files, fold models (`.pt`), probability files (`.npz`) and plots. Later scripts then use the new models. Move the old files away first to keep them.

Three scripts skip work whose output already exists:
- try 13 skips finished trials;
- try 28 skips finished folds;
- try 31 skips training when `clip_link_matcher.pt` exists.

To retrain any of them from the start, move those files away first.

To reproduce the final submission (`submission32.csv`) from scratch, start with an empty `mask_model_output/`. Then run tries 4, 5, 7b, 8, 9, 11, 12, 17, 22, 23, 24, 25, 30 (with `F_WEIGHT = 1.0`, saved as `submission30.csv`) and 31, in this order. That takes about 64 hours on a GTX 1650. Try 32 then makes submissions 33 and 34 in a few minutes, on the CPU.

Try 32 does not copy try 31's code: it reads try 31's settings and functions from its file (`load_try31`), so both use the same speaker search, tilt, votes and links. It is also the notebook `notebooks/mask_detection_speaker_searches.ipynb`, which made submissions 33 and 34.

---

## What each submission tried to solve

The task: from one second of speech (16 kHz), decide whether the speaker wears a surgical mask. There are 9000 labelled clips (`train.txt` + `validation.txt`) and 3000 unlabelled test clips. No extra data and no pretrained models are allowed.

The problem behind almost every step: **the test clips come from other speakers and other recordings than the labelled clips.** A model that is right 94% of the time on labelled speakers it knows was right about 75% of the time on speakers it had never heard. Every step below is an attempt to close that gap.

![The distribution shift between the labelled and the test clips](../docs/figures/ood_shift.png)

*a:* the clips drawn by their average spectrum; train and validation clips mix, while many test clips form regions of their own. *b:* a classifier tells train from validation no better than chance (AUC 0.54), but labelled from test clips almost perfectly (AUC 0.96). *c:* the same question asked on each network's internal features (the domain-gap probe): pseudo-labels and DANN made the test clips look more like the labelled ones to the networks, most for B, C and D. Made by `python docs/make_problem_figures.py`, which also draws the other graphs of the report's Section 2. The tricks named in **bold** are explained in the next section.

Public scores are measured on about 900 test clips, so differences under 1–2 points are mostly luck.

### Getting a first working model (submissions 1–4)

**Submission 1** (try 1, 0.757)
- *Problem:* get a baseline.
- *Used:* a **residual CNN** on a 64-band **log-mel spectrogram**, small time stretches and shifts as augmentation, **5-fold cross-validation** to choose the training length, then five models trained on all labelled clips and averaged.
- *Why:* spectrograms + CNNs are the standard starting point for audio classification; averaging several models is more stable than one.

**Submission 2** (try 2, 0.730)
- *Problem:* would one model trained much longer do better?
- *Used:* a single CNN, 300 + 100 epochs.
- *Result:* worse. One model overfits and generalizes worse than an average of five.

**Submission 3** (try 3, 0.744)
- *Problem:* overfitting (the training accuracy ran far ahead of the validation accuracy).
- *Used:* **SpecAugment**, stronger weight decay, early stopping.
- *Result:* the validation accuracy went up (0.882) but the test score did not. First sign that `validation.txt` does not predict the test score.

**Submission 4** (try 4, 0.759)
- *Problem:* why don't validation gains reach the test set? **Adversarial validation** showed that train and validation are indistinguishable, but train and test are easy to tell apart: the test set has other speakers and microphones.
- *Used:* augmentation that imitates other microphones (**tilt and EQ**) and other voices (**frequency warp**), loudness normalization per clip, 128 mel bands, the 5 fold models kept as the ensemble, **test-time augmentation**.
- *Why:* if the model has seen many "fake" microphones and voices in training, a new real one surprises it less.

### Models that make different mistakes (submissions 5–15)

**Submission 5** (try 5, 0.770)
- *Problem:* one architecture's mistakes are consistent; a second one would make different mistakes.
- *Used:* a **CNN + transformer** with attention pooling, averaged 50/50 with the CNN (an **ensemble**).
- *Result:* +1.1 points.

**Submission 6** (try 6, 0.800)
- *Problem:* both models read the same spectrogram, which throws away detail (phase, fine frequency resolution).
- *Used:* **SincNet**, which reads the raw waveform with learned band-pass filters, averaged 1/3 each with the two spectrogram models.
- *Result:* +3.0 points, the largest gain before the speaker step.

**Submission 7** (try 6b, 0.782) — that SincNet alone, as a check: the strongest single model, but weaker than the ensemble.

**Submission 8** (try 7b, 0.803)
- *Problem:* the SincNet overfitted and depended on one lucky epoch.
- *Used:* SincNet with **5-fold cross-validation**, **mixup** and **SWA** (member C).
- *Result:* much better alone (OOF 0.901), but averaged with the two old, weaker spectrogram models it barely helped.

**Submission 9** (try 7b, 0.814) — member C alone: better than submission 8's ensemble, so the old spectrogram models needed the same recipe.

**Submissions 10 and 11** (tries 8 and 9, 0.813 and 0.820)
- *Problem:* bring the spectrogram models up to C's level.
- *Used:* the same recipe (5 folds, mixup, SWA) for the CNN (member A) and the CNN + transformer (member B). Mixup is done on the power spectrum, so a mixed clip sounds like two clips played together.
- *Result:* A + B + C reached 0.820.

**Submission 12** (try 10, 0.768)
- *Problem:* is one model on more data better than five fold models?
- *Used:* one SincNet trained on `train.txt` only.
- *Result:* as good on validation (0.898), 4.6 points worse on the test. Five fold models generalize much better to new speakers.

**Submissions 13, 14, 15** (try 11, 0.813 / 0.830 / 0.813)
- *Problem:* SincNet averages over the whole clip, silences included, and treats all frequency bands alike.
- *Used:* SincNet with **squeeze-and-excitation** (it reweights frequency channels per clip) and **attentive statistics pooling** (it weights the useful frames) — member D. 13 = D alone, 14 = A + B + C + D, 15 = C + D.
- *Result:* the four-member ensemble reached 0.830; dropping the spectrogram members (15) cost 1.7 points.

### Learning from the unlabelled test audio (submissions 16–30)

**Submission 16** (try 12, 0.836)
- *Problem:* the test audio has different levels in every feature channel (other microphones, other voices).
- *Used:* **AdaBN**: the BatchNorm statistics are recomputed on the test clips. No retraining, no labels.
- *Result:* +0.6 points.

**Submission 17** (try 17, 0.843)
- *Problem:* the models have never heard the test speakers.
- *Used:* **pseudo-labels**: the 828 test clips the ensemble is very sure about get its answers, and D is retrained with them added.
- *Result:* +0.7 points.

**Submission 18** (try 18, 0.834) — pseudo-labels for C as well. Worse: C and D learned from the same answers, so their mistakes became more alike. Not kept.

**Submission 19** (try 21, 0.840)
- *Problem:* the ensemble calls 59% of the test clips masked, against 51% in the labelled data.
- *Used:* a decision threshold of 0.53 instead of 0.5.
- *Result:* worse. The extra "mask" answers were not one global bias (submission 32 later showed they came from particular speakers).

**Submission 20** (try 22, 0.844)
- *Problem:* the network's internal features still separate training clips from test clips.
- *Used:* **DANN** (domain-adversarial training) on D: the network is fine-tuned so that a second head can no longer tell training clips from test clips. The **domain gap probe** measures the effect (0.838 → 0.716).

**Submission 21** (try 23, 0.852) — DANN for C as well: +0.8 points.

**Submissions 22 and 23** (try 24, 0.850 / 0.850) — DANN for B, then A. No gain; not kept.

**Submission 24** (try 25, 0.853) — B fine-tuned with pseudo-labels and DANN together (938 new pseudo-labels): kept.

**Submissions 25 and 26** (tries 26 and 27, 0.850 / 0.847) — the same for A and for C. Both lower; not kept. A stays original, C keeps DANN alone.

**Submission 28** (try 29, 0.850)
- *Problem:* the four neural networks learn similar things and partly share their mistakes.
- *Used:* a completely different kind of model, member F: **Fisher vectors** (how a clip's sounds differ from a dictionary of 64 typical sounds) classified by an **SVM**, at half weight.
- *Result:* its mistakes are barely correlated with the others' (0.16–0.18), but the public score did not move.

**Submissions 29 and 30** (try 30, 0.853 / 0.856)
- *Problem:* the SVM can't be adapted to the test audio.
- *Used:* a small neural network on the Fisher vectors (**Fisher network**), trained with mixup, pseudo-labels and DANN. 29 = F at half weight, 30 = all five members with equal weight.
- *Result:* 0.856, the best score of the detector itself (OOF 0.943).

### Judging clips together (submissions 31–34)

**Submission 31** (try 31, 0.859)
- *Problem:* every clip is judged alone, but the clips were cut from longer recordings, and nobody puts a mask on between two consecutive seconds.
- *Used:* a **clip matcher**, trained without labels, finds which clip continues which (**link probabilities**, helped by a **voice comparison**); the predictions of linked clips are then **combined**.
- *Result:* +0.3 points. Only about 18% of the test clips have a neighbour, and on new speakers the surer of two linked clips is often wrong.

**Submission 32** (try 31, 0.902)
- *Problem:* the models are biased by voices they have never heard: one test speaker was called 91% masked. Every labelled speaker was recorded about half of the time with a mask, so that is the voice, not the mask.
- *Used:* the test clips are sorted by **speaker** from their voices; each speaker's **tilt** is removed (their border between mask and no mask is moved to the middle of their own clips); the 15 most similar clips of the same speaker give **votes**; the links are applied; a **safety check** skips speakers whose correction would split linked clips.
- *Result:* +4.6 points. It relies on how the test set was collected (many clips per speaker and recording), not on a better detector: for one clip of an unknown person, 0.856 is the accuracy to expect.

**Submissions 33 and 34** (try 32, 0.910 / 0.911)
- *Problem:* the speaker search is random; two runs disagree on 30–40 test clips, so submission 32's score was partly the luck of one search.
- *Used:* 33 = the search repeated 10 times and the corrected predictions **averaged** before the links; 34 = the same plus a **second round** of tilt and votes before the links.
- *Why:* both were tested first on labelled speakers the models had never heard (**unseen-speaker test**): +0.1 and +0.4 points.
- *Result:* public 0.910 and 0.911, private 0.898 and 0.896: the averaging held up, the second round did not (3 of 2100 clips).

---

## The tricks, and how they work

Formulas for all of these are in [`docs/submissions.md`](../docs/submissions.md), Part 2.

### Turning sound into model input

- **Log-mel spectrogram.** The clip is cut into short overlapping frames, one every 10 ms; for each frame, the energy in 64 or 128 frequency bands is measured and its logarithm taken. The bands are narrow at low frequencies and wide at high ones, like human hearing (the mel scale). The result is an image: time on one axis, frequency on the other. A mask mostly removes energy at the high frequencies, which shows up in this image.
- **Loudness normalization.** Each clip's average log energy is subtracted, so a loud and a quiet speaker look alike; each band is then standardized with the training statistics.
- **Raw waveform (SincNet).** Instead of a fixed spectrogram, the model reads the 16000 samples directly and learns its own filters (see SincNet below).
- **Fisher vectors.** See member F below.

### Models

- **Residual CNN (member A).** A stack of convolution blocks that look for local patterns in the spectrogram image. Each block adds its input back to its output (a "shortcut"), which makes deep networks easier to train.
- **CNN + transformer (member B).** A CNN first turns the spectrogram into 25 steps of 40 ms; a transformer then lets every step look at every other step (self-attention), so the model can relate sounds far apart in the clip. **Attention pooling** then weights the steps by how useful they are, instead of averaging them.
- **SincNet (members C and D).** The first layer is 80 band-pass filters, each described by only two learned numbers: its lower and upper cutoff frequency. They start spread like the mel scale and move during training to where the mask cue is. The rest is a 1-D CNN over time.
- **Squeeze-and-excitation (in D).** Each block summarizes every channel over the whole clip and computes one weight per channel between 0 and 1. Early channels roughly correspond to frequency bands, so the model can turn up the bands where a mask removes energy, separately for each clip.
- **Attentive statistics pooling (in D).** Instead of the plain mean and spread of each channel over time, a small network weights the time steps, so voiced frames count more than silence.
- **Fisher vectors (member F).** Each 10 ms frame is described by 48 numbers (the shape of its spectrum and how it changes). A Gaussian mixture, fitted without labels, learns a dictionary of 64 "typical sounds". A clip's Fisher vector says, for each typical sound, how this clip's version of it is shifted and spread compared with the average. It is a classical speaker-recognition description that works very differently from the neural networks, so its mistakes are different.
- **SVM.** A classifier that finds the boundary between masked and unmasked Fisher vectors with the widest margin, using a similarity (kernel) between clips.
- **Fisher network.** A small neural network (two hidden layers of 1024, strong dropout) on the Fisher vectors; unlike the SVM it can be trained with mixup, pseudo-labels and DANN.

### Training

- **5-fold cross-validation and fold ensembles.** The labelled clips are split into 5 parts; each model trains on 4 and is checked on the 5th, which gives an honest out-of-fold (OOF) prediction for every labelled clip. The 5 models are then all used on the test set and averaged. The folds are the same in every script (the only seed kept).
- **Class-weighted loss, AdamW, cosine learning rate.** Standard binary cross-entropy (both classes count equally); the AdamW optimizer with weight decay; a learning rate that starts high and decreases smoothly along a cosine curve.
- **SpecAugment.** Random frequency bands and time spans of the spectrogram are blanked out, so the model can't rely on one narrow detail.
- **Tilt and EQ augmentation.** A random smooth gain curve is added across the frequencies (a slope plus a few gentle waves). It imitates another microphone or room, and teaches the model not to rely on the absolute high-frequency level, which differs between train and test.
- **Frequency warp.** The frequency axis is stretched or squeezed by up to 10%, like a speaker with a longer or shorter vocal tract.
- **Waveform augmentation with band-limited upsampling (SincNet).** Speed changes and shifts of the waveform are done at 4× the sample rate, so the high frequencies, where the mask cue is, are not blurred.
- **Mixup.** Two training clips are blended with a random weight, and so are their labels (e.g. 70% masked). The model learns smoother, less overconfident decisions. For spectrograms the blend is done on the power, so it is roughly the two clips played together.
- **SWA (stochastic weight averaging).** After a long schedule, the learning rate is held at a small constant for the last 40 epochs and the weights of those epochs are averaged. The average sits in the middle of a good region and generalizes better than any single epoch. With mixup it removed the overfitting of every architecture, and no epoch has to be picked on validation data.

### Predicting

- **Test-time augmentation (TTA).** Each test clip is predicted in 7 versions (as is, shifted, a little faster or slower, warped up or down) and the answers are averaged.
- **Ensembles.** The members' probabilities are averaged (equal weights). This helps exactly when they make different mistakes: the error correlation is 0.45 between A and B and 0.56 between C and D, but only 0.16–0.25 across those pairs and with F.

### Using the unlabelled test audio

- **Adversarial validation.** Train a classifier to tell two sets of clips apart. If it can't (AUC ≈ 0.5), the sets are alike; train vs test gave 0.96, so they differ a lot.
- **AdaBN.** BatchNorm layers normalize every feature channel with a mean and variance measured on the training audio. AdaBN measures them again on the test audio and uses those, which corrects every channel's level for the new speakers and microphones. It needs no labels and no training.
- **Pseudo-labels.** The test clips the current ensemble is very sure about (P ≥ 0.85 or ≤ 0.15, balanced between the classes; the ensemble is right on about 99.5% of such labelled clips) are added to the training data with the ensemble's answers. The model then hears the test speakers and microphones in both classes.
- **DANN (domain-adversarial training).** A second head is attached to the network's internal features and trained to tell training clips from test clips. A gradient-reversal layer flips its learning signal before it reaches the rest of the network, so the network learns features in which training and test clips look the same, while still detecting masks. The strength is ramped up from 0 during fine-tuning.
- **Domain gap probe.** A fresh logistic regression tries to tell held-out labelled clips from test clips using the network's frozen features; its AUC (1 = perfectly separable, 0.5 = indistinguishable) measures how different the two sets still look to the network.

### Judging clips together

- **Clip matcher (self-supervised).** Training pairs come for free: cut any clip at a random point, and the sound after the cut truly continues the sound before it. Two networks turn the 128 ms before and after a cut into vectors, and each "before" must find its own "after" among many (a contrastive loss called InfoNCE). A second network then checks each candidate join with a linear-prediction test: it predicts the next samples across the join from the samples before it; at a true join the prediction error stays small, at a wrong one it jumps. No labels are used.
- **Link probabilities.** A clip can have at most one successor and one predecessor, so candidate links compete. Belief propagation turns the matcher's scores into a probability for every link that respects this.
- **Voice comparison.** Two consecutive clips also share a voice. A projection of the clips' voice descriptions is learned (LDA) in which clips of the same recording are close; the similarity adds evidence to each link.
- **Combining linked clips.** If two clips are surely linked, they share a label, so their evidence is added: the surer clip wins. Belief propagation does this along chains of linked clips, weighted by how sure each link is.
- **Finding the speakers.** First, small groups of about 60 similar-sounding clips are formed (usually part of one recording). Then groups are joined into one person when they differ no more than two recordings of the same labelled speaker do (this difference is measured on the labelled speakers and includes the mask's effect). No labels of the test clips are used.
- **Removing a speaker's tilt.** For one speaker, the ensemble's log-odds (how sure it is of "mask") should form two humps: masked and unmasked clips. Two bell curves are fitted to them, and the border between mask and no mask is moved to the middle of the two humps instead of staying at 0. A speaker whose clips were called 91% masked thus gets about half of them back.
- **Votes.** After the tilt is removed, the 15 clips of the same speaker that sound most like a clip (usually from the same recording, so with the same label) each give a small vote towards their own answer.
- **Safety check.** If a found "speaker" is really only the masked half of a person, moving the border to the middle would split him at random. Linked clips reveal this, because two consecutive seconds belong on the same side; a speaker's border is only moved if at least 62% of his linked pairs stay together.
- **Averaging speaker searches (submission 33).** The speaker search is random, so it is run 10 times; for every clip the 10 corrected predictions are averaged before the links are applied. A clip changes only if most searches agree.
- **Second round (submission 34).** The averaged result goes through tilt removal and votes once more, with the same 10 sets of speakers, now with better predictions as voters; the links are applied only once at the end, so no link is counted twice.
- **Unseen-speaker test.** Normal out-of-fold scores come from speakers the models know, so they never show the voice bias. For this test, models were trained without nine of the labelled speakers and the whole speaker procedure was run on those nine, thinned out to the test set's density of links. Everything in submissions 32–34 was chosen on this test, not on the public score.
