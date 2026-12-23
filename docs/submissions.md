# Submissions: what was new, the maths, and the results

This file lists every submission to the leaderboard, in order. Each entry gives:
- the script that made it;
- what was new compared with the submission before;
- the formulas behind the new part;
- its results.

The new techniques are explained once, in Part 2. The entries in Part 1 point to them.

**How the results are measured.**
- **Public:** the accuracy on the public part of the test set, about 900 clips. With 900 clips, one standard error is about 1.25 points, so differences under 1–2 points are mostly luck.
- **Private:** the accuracy on the other ~2100 test clips, which decided the final ranking. It was only revealed after the deadline, so every decision below was taken on the public score. The project finished **2nd**, with a best private score of 0.898 (submission 33).
- **OOF (out of fold):** each labelled clip is predicted by the fold model that never trained on it. From try 4 on, this covers all 9000 labelled clips (train + validation). For tries 1–3, the local number is either OOF on train.txt only or accuracy on validation.txt, as noted.
- **Val:** accuracy on the 1000 validation.txt clips, each predicted by a model that did not train on it.

The OOF and validation clips come from the same speakers as the training clips. The test clips do not. So the local numbers rank models only roughly: they are always 5–10 points above the public score.

**Members of the final ensembles.**

| member | model | input | first trained in |
|---|---|---|---|
| A | residual CNN | 128-band log-mel spectrogram | try 8 |
| B | CNN + transformer | 128-band log-mel spectrogram | try 9 |
| C | SincNet | raw waveform | try 7b |
| D | SincNet + squeeze-excitation + attentive pooling | raw waveform | try 11 |
| F | neural network on Fisher vectors | frame features → Fisher vector | try 30 (an SVM in try 29) |

---

## Part 1: the submissions

### Overview

| sub. | try (script) | what changed | OOF | val | public | private |
|---:|---|---|---:|---:|---:|---:|
| 1 | 1 | residual CNN, 64-band log-mel, 5 refit models | 0.869¹ | — | 0.757 | 0.750 |
| 2 | 2 | one CNN, 300 + 100 epochs | — | 0.863 | 0.730 | 0.736 |
| 3 | 3 | try 1 + SpecAugment, weight decay 1e-3, early stopping | — | 0.882 | 0.744 | 0.780 |
| 4 | 4 | 128 mels, loudness norm., tilt/EQ + warp augmentation, fold models = ensemble, TTA | 0.846 | 0.840 | 0.759 | 0.781 |
| 5 | 5 | + CNN-transformer with attention pooling, 50/50 | — | 0.854 | 0.770 | 0.780 |
| 6 | 6 | + SincNet on the raw waveform, 1/3 each | — | 0.892 | 0.800 | 0.802 |
| 7 | 6b | that SincNet alone | — | 0.865² | 0.782 | 0.786 |
| 8 | 7b | 5-fold SincNet with mixup + SWA (C) in place of try 6's | 0.901 | 0.891 | 0.803 | 0.807 |
| 9 | 7b | C alone | 0.900 | 0.899 | 0.814 | 0.815 |
| 10 | 8 | CNN retrained with mixup + SWA (A) | 0.916 | 0.901 | 0.813 | 0.817 |
| 11 | 9 | transformer retrained with mixup + SWA (B): A + B + C | 0.920 | 0.910 | 0.820 | 0.812 |
| 12 | 10 | one SincNet, train.txt only, SWA | — | 0.898 | 0.768 | 0.735 |
| 13 | 11 | SincNet + SE + attentive pooling (D) alone | 0.907 | 0.895 | 0.813 | 0.812 |
| 14 | 11 | A + B + C + D, 1/4 each | 0.931 | 0.920 | 0.830 | 0.828 |
| 15 | 11 | C + D only | 0.911 | 0.900 | 0.813 | 0.822 |
| 16 | 12 | 14 with AdaBN on the test audio | 0.931 | 0.920 | 0.836 | 0.831 |
| 17 | 17 | D retrained with 828 pseudo-labelled test clips | — | 0.924 | 0.843 | 0.836 |
| — | 17 | that D alone (diagnostic) | 0.910 | 0.912 | 0.818 | 0.826 |
| 18 | 18 | C also retrained with pseudo-labels | — | — | 0.834 | 0.830 |
| 19 | 21 | 17 with threshold 0.53 | — | — | 0.840 | 0.836 |
| 20 | 22 | D fine-tuned with DANN | — | — | 0.844 | 0.835 |
| 21 | 23 | C fine-tuned with DANN | — | 0.926 | 0.852 | 0.840 |
| 22 | 24 | B fine-tuned with DANN | — | — | 0.850 | 0.839 |
| 23 | 24 | A fine-tuned with DANN as well | — | — | 0.850 | 0.837 |
| 24 | 25 | 21 + B fine-tuned with 938 pseudo-labels + DANN | 0.934 | 0.922 | 0.853 | 0.840 |
| 25 | 26 | 24 + A fine-tuned with 1088 pseudo-labels + DANN | — | — | 0.850 | 0.844 |
| 26 | 27 | 25 + C fine-tuned with pseudo-labels + DANN | — | — | 0.847 | 0.838 |
| 28 | 29 | 24 + Fisher vectors + SVM (F) at half weight | 0.940 | 0.930 | 0.850 | 0.840 |
| 29 | 30 | 24 + Fisher vectors + network (F) at half weight | 0.940 | — | 0.853 | 0.840 |
| 30 | 30 | the same, F at full weight (five members, 1/5 each) | 0.943 | 0.932 | 0.856 | 0.841 |
| 31 | 31 | 30 + links between consecutive clips | 0.970³ | — | 0.859 | 0.850 |
| 32 | 31 | 30 + speaker tilt removed, votes, links | — | — | 0.902 | 0.886 |
| 33 | 32 | 32 averaged over 10 speaker searches | 0.970⁴ | — | 0.910 | **0.898** |
| 34 | 32 | 33 + a second round of tilt and votes before the links | 0.964⁴ | — | **0.911** | 0.896 |

¹ OOF on train.txt only. ² Chosen on validation.txt, so optimistic. ³ On the labelled clips, which contain more of each recording than the test set; thinned out to the test set's link density, 0.944 → 0.951. ⁴ Speakers + links on the labelled clips, whose speakers the models know. The numbering skips 27.

---

### Submission 1 (try 1): residual CNN on log-mel spectrograms, 0.757

**New:** everything; this is the baseline.
- Every clip is cut or padded to 1 s at 16 kHz and turned into a 64-band log-mel spectrogram ([mel spectrogram](#mel-spectrogram)).
- A residual CNN ([residual block](#residual-cnn)) is trained with class-weighted binary cross-entropy ([loss](#loss)) and the AdamW optimizer with a cosine learning rate ([optimizer](#optimizer-and-learning-rate)).
- The augmentation is a random time stretch (speed 0.85–1.15) and a shift of up to 80 ms.
- 5-fold cross-validation on train.txt picks the training length (the median best epoch, 17). Then 5 new models are trained on all 9000 labelled clips, and their probabilities are averaged:
$$\hat p(x) = \frac15 \sum_{k=1}^{5} \sigma\big(f_k(x)\big), \qquad \text{label} = \mathbb 1[\hat p(x) \ge 0.5].$$

**Results:** OOF 0.869 on train.txt, public **0.757**.

### Submission 2 (try 2): one long-trained CNN, 0.730

**New:** a single CNN instead of 5. It trains for 300 epochs on train.txt (watching validation.txt), then 100 more epochs on train + validation.

**Results:** val 0.863, public **0.730**. One model is clearly worse than an average of five.

### Submission 3 (try 3): SpecAugment and stronger regularization, 0.744

**New:** try 1 plus three changes:
- [SpecAugment](#specaugment): 2 frequency masks and 2 time masks;
- weight decay $10^{-3}$;
- early stopping with patience 15.

**Results:** val 0.882, public **0.744**. Validation went up, but the test score did not. That was the first sign that validation.txt does not predict the test score.

### Submission 4 (try 4): robustness to new speakers, 0.759

**New:** an [adversarial-validation check](#adversarial-validation) showed that train and validation are indistinguishable (AUC 0.54), but train and test are not (AUC 0.96): the test set has different speakers and microphones. Try 4 aims at that gap:
- 128 mel bands, FFT size 1024;
- [per-clip loudness normalization](#mel-spectrogram);
- augmentation aimed at speakers and channels: random [spectral tilt + EQ](#tilt-and-eq) (another microphone), [frequency warp](#frequency-warp) (another vocal tract), and a milder SpecAugment;
- 5-fold CV on all 9000 clips; the 5 early-stopped fold models are the ensemble, with no refit;
- [test-time augmentation](#test-time-augmentation-tta) (TTA) over 7 views.

**Results:** OOF 0.846, val 0.840, public **0.759**.

### Submission 5 (try 5): a second architecture, 0.770

**New:** a [CNN + transformer with attention pooling](#cnn--transformer-member-b), trained on the same folds and features, averaged 50/50 with try 4's CNN. The weight search uses the [log loss](#ensembles-and-log-loss).

**Results:** val 0.854, public **0.770** (+1.1). Two models that make different mistakes beat either one.

### Submission 6 (try 6): SincNet on the raw waveform, 0.800

**New:** [SincNet](#sincnet-members-c-and-d): a 1-D CNN on the raw waveform whose first layer is 80 learned band-pass filters. Its augmentation is done on the waveform, with band-limited resampling. The model is trained once on train.txt, with its best epoch chosen on validation.txt. The submission averages the try 4 CNN, the try 5 transformer and SincNet, 1/3 each.

**Results:** val 0.892, public **0.800** (+3.0): the largest single gain until submission 32.

### Submission 7 (try 6b): that SincNet alone, 0.782

**New:** no model change; it is a diagnostic. It thresholds try 6's saved SincNet probabilities at 0.5.

**Results:** public **0.782**. The strongest single model so far, but weaker than the ensemble.

### Submission 8 (try 7b): 5-fold SincNet with mixup and SWA (member C), 0.803

**New:**
- SincNet is trained with 5-fold CV on all 9000 clips instead of once.
- [Mixup](#mixup) on the waveforms.
- [SWA](#swa-stochastic-weight-averaging): 200 epochs, with the cosine learning rate ending at $2\cdot10^{-4}$ at epoch 160, then the weights of epochs 161–200 averaged.
- No early stopping.

The ensemble is still the try 4 CNN + try 5 transformer + the new SincNet, 1/3 each.

**Results:** OOF 0.901, val 0.891, public **0.803**. The two old spectrogram models held the stronger SincNet back.

### Submission 9 (try 7b): member C alone, 0.814

**New:** the 5-fold SWA SincNet alone (with TTA).

**Results:** OOF 0.900, val 0.899, public **0.814**: better than submission 8's ensemble.

### Submission 10 (try 8): the CNN with mixup + SWA (member A), 0.813

**New:** the try 4 CNN retrained with the try 7b recipe. Mixup is done in the power domain ([mixup on spectrograms](#mixup)). Ensemble: A + try 5 transformer + C, 1/3 each.

**Results:** A alone: OOF 0.863, val 0.852. Ensemble: OOF 0.916, val 0.901, public **0.813**.

### Submission 11 (try 9): the transformer with mixup + SWA (member B), 0.820

**New:** the try 5 CNN + transformer retrained with the same recipe. Ensemble: A + B + C, 1/3 each.

**Results:** B alone: OOF 0.887, val 0.869. Ensemble: OOF 0.920, val 0.910, public **0.820**.

### Submission 12 (try 10): one SincNet, no folds, 0.768

**New:** the try 7b recipe in a single run on train.txt (300 epochs, averaging 251–300). It is a diagnostic: does one model on 8000 clips match five on 7200?

**Results:** val 0.898 (as good as C), but public **0.768** (4.6 below C). The 5-fold average generalizes much better to new speakers.

### Submissions 13, 14, 15 (try 11): attention SincNet (member D), 0.813 / 0.830 / 0.813

**New:** SincNet with [squeeze-and-excitation](#squeeze-and-excitation-se) in every block and [attentive statistics pooling](#attentive-statistics-pooling), trained as C.
- 13: D alone.
- 14: A + B + C + D, 1/4 each.
- 15: C + D only.

**Results:**
- D alone: OOF 0.907, val 0.895, public **0.813**.
- A + B + C + D: OOF 0.931, val 0.920, public **0.830**.
- C + D: OOF 0.911, val 0.900, public **0.813**.

Dropping the spectrogram members cost 1.7 points.

### Submission 16 (try 12): AdaBN on the test audio, 0.836

**New:** [AdaBN](#adabn): every BatchNorm layer's mean and variance are recomputed on the 3000 unlabelled test clips before predicting them. There is no retraining; all members had saved both versions.

**Results:** the same OOF and val as 14 (AdaBN only changes test predictions), public **0.836** (+0.6).

### Submission 17 (try 17): pseudo-labels for D, 0.843

**New:** [pseudo-labelling](#pseudo-labels). The 828 test clips that submission 16's ensemble is very sure about ($\hat p \ge 0.85$ or $\le 0.15$, balanced between the classes) get its labels. D is retrained from scratch with them added to every fold.

**Results:** D's OOF 0.907 → 0.910. Ensemble val 0.924, public **0.843** (+0.7). The diagnostic submission of the new D alone, with AdaBN, scored 0.818 (D before: 0.813).

### Submission 18 (try 18): pseudo-labels for C as well, 0.834

**New:** C retrained from scratch with the same 828 clips.

**Results:** C's OOF 0.900 → 0.910, but public **0.834** (−0.9). C and D learned from the same 828 answers, so their mistakes became more alike. This C was not kept.

### Submission 19 (try 21): a higher threshold, 0.840

**New:** submission 17's ensemble with the decision threshold raised from 0.5 to 0.53, chosen on the OOF predictions. On the test set the ensemble predicts about 59% masks, against 51% in the labelled data.

**Results:** public **0.840** (−0.3). The extra masks are not one global bias; the threshold stayed at 0.5 after this.

### Submission 20 (try 22): DANN for D, 0.844

**New:** [domain-adversarial training](#dann-domain-adversarial-training). Each of try 17's D fold models is fine-tuned for 30 epochs. A domain head learns to tell training clips from test clips through a gradient reversal, which pushes the network to make the two indistinguishable. The [domain gap](#domain-gap-probe) is measured before and after.

**Results:** D's OOF 0.910 → 0.911, domain gap 0.838 → 0.716, public **0.844**.

### Submission 21 (try 23): DANN for C, 0.852

**New:** the same fine-tuning for the original C (no pseudo-labels). Ensemble: A + B + DANN-C + DANN-D.

**Results:** C's OOF 0.900 → 0.901, domain gap 0.852 → 0.720. Ensemble val 0.926, public **0.852** (+0.8).

### Submissions 22 and 23 (try 24): DANN for B, then A, 0.850 / 0.850

**New:** DANN for the two spectrogram members. The domain head reads B's attention-pooled vector, or A's hidden layer.

**Results:**
- B: OOF 0.887 → 0.882, domain gap 0.778 → 0.682, public **0.850**.
- A: OOF 0.863 → 0.859, domain gap 0.714 → 0.695, public **0.850**.

Neither was kept.

### Submission 24 (try 25): pseudo-labels + DANN for B, 0.853

**New:** B fine-tuned with pseudo-labels and DANN together, the combination D already had. The 938 pseudo-labels are recomputed from submission 21's ensemble.

**Results:** B's OOF 0.887 → 0.882, domain gap 0.782 → 0.662. Ensemble OOF 0.934, val 0.922, public **0.853**.

### Submission 25 (try 26): pseudo-labels + DANN for A, 0.850

**New:** the same for A, with 1088 pseudo-labels from submission 24's ensemble.

**Results:** A's OOF 0.863 → 0.857, public **0.850**. Not kept.

### Submission 26 (try 27): pseudo-labels + DANN for C, 0.847

**New:** the same for C.

**Results:** C's OOF 0.900 → 0.898, public **0.847**. Not kept: C works best with DANN alone. Submission 24 stayed the base.

### Submission 28 (try 29): a fifth kind of model, Fisher vectors + SVM (member F), 0.850

**New:** [Fisher vectors](#fisher-vectors-member-f): each clip is described by how its frames differ from a dictionary of 64 typical sounds, learned by a Gaussian mixture. An [SVM with an RBF kernel](#svm) classifies them, with pseudo-labels. F joins submission 24's four members at half weight.

**Results:** F alone: OOF 0.849. Its mistakes correlate only 0.16–0.18 with the other members'. Ensemble OOF 0.940, val 0.930, public **0.850**.

### Submissions 29 and 30 (try 30): Fisher vectors + neural network, 0.853 / 0.856

**New:** F's SVM is replaced by a small [neural network](#fisher-network), trained with mixup, pseudo-labels and DANN.
- 29: F at half weight.
- 30: F at full weight, so all five members get 1/5.

**Results:**
- F alone: OOF 0.870. Its agreement on confident test clips rose from 0.885 (SVM) to 0.910.
- Submission 29: OOF 0.940, public **0.853**.
- Submission 30: OOF 0.943, val 0.932, public **0.856**.

### Submission 31 (try 31): links between consecutive clips, 0.859

**New:** the clips were cut from longer recordings, and two consecutive seconds must share their label. A [matcher](#the-matcher-self-supervised-continuation), trained without any labels, finds which clip continues which. [Link probabilities](#link-probabilities) come from belief propagation, and a [voice comparison](#voice-comparison-lda) gives a second opinion. Then the ensemble's predictions of linked clips are [combined](#combining-linked-clips).

**Results:**
- On the labelled clips, 97% of the links with $p > 0.5$ join clips with the same label (unrelated pairs: 50%).
- OOF 0.943 → 0.970, or 0.944 → 0.951 when thinned out to the test set's link density.
- On the test set there are 494 links; submission 30 contradicted itself on 97 of them.
- 100 labels changed, public **0.859**.

### Submission 32 (try 31): one speaker at a time, 0.902

**New:**
- The test clips are sorted by [speaker](#finding-the-speakers), without labels.
- Each speaker's [tilt](#removing-a-speakers-tilt) towards "mask" is removed. Every labelled speaker was recorded about half with a mask, so a test speaker called 90% "mask" means the model is hearing his voice, not a mask.
- The 15 most similar clips of the same speaker give [votes](#votes).
- The links are applied again.
- A [safety check](#the-safety-check) skips speakers whose correction would split linked clips.

**Results:**
- 339 labels changed, about a third of them for one speaker.
- In a fair test on 9 labelled speakers held out from training, the same steps raised the accuracy from 0.746 to 0.781.
- Public **0.902** (+4.6 over submission 30).

This step relies on how the data set was built: many clips of the same recordings and speakers. It would not help with a single clip of an unknown person (see the report's section "What this step exploits").

### Submissions 33 and 34 (try 32): many speaker searches, 0.910 / 0.911 (best)

**New:**
- Submission 32's [speaker search](#finding-the-speakers) is random (k-means starts, and which labelled clips teach how much two recordings of one person differ). Two runs disagree on 30–40 test clips. Try 32 runs it 10 times.
- Submission 33: every search removes each speaker's [tilt](#removing-a-speakers-tilt) and adds the [votes](#votes); the 10 results are [averaged](#averaging-speaker-searches), and then the [links](#combining-linked-clips) are applied once.
- Submission 34: the averaged log-odds go through tilt and votes [a second time](#a-second-round), with the same 10 sets of speakers, are averaged again, and only then are the links applied (once).
- Nothing is trained; try 32 reuses try 31's links and code, on the CPU.

**Results:**
- On labelled speakers the models never heard (12 samples, as for submission 32): averaging +0.1 point over one search (−0.2 to +0.6), the second round +0.4 (−0.4 to +3.1).
- On the labelled clips (speakers known to the models): 0.970 with one round, 0.964 with two.
- Submission 33: 71 labels changed against 32, public **0.910**. Submission 34: 127 changed, public **0.911**.
- Tested on the unseen speakers and not used: a classifier per speaker on its own clips (−2 to −4 points), a classifier on speaker-centred features (0.58 alone), removing each member's tilt separately (−0.6), retraining F with submission 32's labels as pseudo-labels (no gain after the speaker step).

---

## Part 2: the new things, explained

### Mel spectrogram
A short-time Fourier transform with a Hann window $w$ (FFT size $N$, hop 160 samples = 10 ms) gives $X_{t,k}$ for frame $t$ and frequency bin $k$. Triangular filters $M_{f,k}$, equally spaced on the mel scale $m = 2595 \log_{10}(1 + f_{\text{Hz}}/700)$, sum the power into bands:
$$S_{f,t} = \log \max\Big(\sum_k M_{f,k}\,|X_{t,k}|^2,\ 10^{-10}\Big).$$
From try 4 on, each clip's mean log power is subtracted (loudness), and each band is standardized with the training folds' mean and spread:
$$S'_{f,t} = S_{f,t} - \frac{1}{FT}\sum_{f',t'} S_{f',t'}, \qquad Z_{f,t} = \frac{S'_{f,t} - \mu_f}{\sigma_f}.$$

### Residual CNN
Each block applies two 3×3 convolutions with BatchNorm, adds a shortcut, and pools 2×2:
$$\mathrm{block}(X) = \mathrm{maxpool}\Big(\phi\big(\mathrm{BN}(W_2 * \phi(\mathrm{BN}(W_1 * X))) + s(X)\big)\Big).$$
Here $s$ is the identity, or a 1×1 convolution when the channel count changes, and $\phi$ is ReLU or leaky ReLU. Three blocks (32, 64, 128 channels), average pooling to 4×6, and two linear layers give one logit $z$.

### Loss
Binary cross-entropy on the logit, with the masked class weighted so that both classes count equally:
$$\mathcal L = -\frac1B\sum_i \big[w_+\, y_i \log\sigma(z_i) + (1-y_i)\log(1-\sigma(z_i))\big], \qquad w_+ = \frac{n_{\text{no mask}}}{n_{\text{mask}}} \approx 1.$$

### Optimizer and learning rate
AdamW: Adam with weight decay $\omega$ applied directly to the weights,
$$\theta_t = \theta_{t-1} - \eta_t\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \omega\,\theta_{t-1}\Big).$$
The learning rate follows a cosine from $\eta_{\max}$ down to a floor. From try 5 on there is a short linear warmup first.

### SpecAugment
One or two random frequency bands and time spans of the normalized spectrogram are set to 0 (the mean):
$$\hat Z_{f,t} = 0 \text{ if } f_0 \le f < f_0+w_f \text{ or } t_0 \le t < t_0+w_t, \qquad \hat Z_{f,t} = Z_{f,t} \text{ otherwise.}$$

### Adversarial validation
A classifier is trained to tell clips of two sets apart. AUC 0.5 means the sets are indistinguishable. Train vs validation gave 0.54; train vs test gave 0.96, and still 0.89 after per-clip normalization. So the test set has other speakers and recording conditions.

### Tilt and EQ
A random gain is added to the log power of every band. At mel position $p \in [-\tfrac12, \tfrac12]$:
$$g(p) = \tau p + \sum_{k=1}^{3}\frac{a_k}{k}\cos\big(\pi k(p+\tfrac12) + \varphi_k\big), \quad \tau\sim U(-1,1),\ a_k\sim U(-0.3,0.3),\ \varphi_k\sim U(0,2\pi).$$
It imitates a different microphone or channel. It also teaches the model not to rely on the absolute high-frequency level, which differs between train and test.

### Frequency warp
The spectrogram is resampled with time stretch $v$, shift $\delta$ and frequency scale $\kappa \in [0.9, 1.1]$:
$$\tilde Z_{f,t} = Z\big(f/\kappa,\ (t-\delta)\,v\big).$$
Scaling the frequency axis moves formants and harmonics, like a longer or shorter vocal tract (VTLP).

### Test-time augmentation (TTA)
Each test clip is predicted in 7 versions $\tau_v$: as it is, shifted, a little faster or slower, and warped up or down. The probabilities are averaged over views and over the 5 fold models:
$$\bar p(x) = \frac15\sum_{k=1}^{5}\frac17\sum_{v=1}^{7}\sigma\big(f_k(\tau_v(x))\big).$$

### Ensembles and log loss
Members are combined by averaging probabilities, $\hat p = \sum_m w_m \hat p_m$, usually with equal weights. Weights were compared by the OOF log loss
$$-\frac1n\sum_i\big[y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i)\big],$$
which rewards confident correct answers more smoothly than accuracy does. An ensemble helps when its members make different mistakes. The error correlation between two members is 0.45 for A–B and 0.56 for C–D, but only 0.16–0.25 across the pairs.

### CNN + transformer (member B)
- Three residual blocks; the last pools only the frequency axis, leaving 25 time steps of 40 ms.
- Each step becomes a 128-number token, plus a learned position embedding.
- Two transformer encoder layers with 4 heads let every step attend to every other step:
$$\mathrm{head}_j(Z) = \mathrm{softmax}\Big(\frac{(ZW^Q_j)(ZW^K_j)^\top}{\sqrt{32}}\Big)ZW^V_j, \qquad Z' = Z + [\mathrm{head}_1;\dots;\mathrm{head}_4](\mathrm{LN}(Z))\,W^O.$$
- Attention pooling replaces the flatten layer:
$$\alpha_t = \mathrm{softmax}_t\big(w_2^\top\tanh(W_1 z_t + b_1) + b_2\big), \qquad h = \sum_t \alpha_t z_t.$$

### SincNet (members C and D)
The first layer is 80 band-pass filters. Each filter has only two learned numbers, its cutoffs $f_1 < f_2$. Its kernel is the difference of two sinc low-pass filters, times a Hamming window $w$:
$$h[n] = \frac{\sin(2\pi f_2 t_n) - \sin(2\pi f_1 t_n)}{\pi t_n}\, w[n] \Big/ 2(f_2-f_1), \qquad f_1 = 30 + 1000|\ell|,\quad f_2 = \min(f_1 + 50 + 1000|b|,\ 8000).$$
The filters start on a mel spacing, and training moves them. Next come max pooling, four residual 1-D blocks, and statistics pooling (the mean and standard deviation of every channel over time). Each waveform is normalized to zero mean and unit RMS:
$$x'[n] = (x[n]-\bar x)/\mathrm{RMS}(x - \bar x).$$
The waveform augmentation (speed, shift, tilt/EQ, masks) is done in the frequency domain with 4× band-limited upsampling, so the high frequencies, where the mask cue is, are not blurred.

### Mixup
Each training clip is blended with a random partner from the batch, and so is its label:
$$\lambda\sim\mathrm{Beta}(0.4,0.4), \qquad \tilde x = \lambda x_a + (1-\lambda)x_b, \qquad \tilde y = \lambda y_a + (1-\lambda)y_b.$$
For spectrograms the blend is done in the power domain, which is roughly the spectrogram of the two clips played together:
$$\tilde S = \log\big(\lambda e^{S_a} + (1-\lambda)e^{S_b}\big).$$
Blended targets discourage overconfident predictions.

### SWA (stochastic weight averaging)
The learning rate decays by a cosine to a constant $\eta_{\text{swa}}$ at epoch 160, and the weights after every later epoch are averaged:
$$\theta_{\text{SWA}} = \frac1{40}\sum_{e=161}^{200}\theta_e.$$
Then the BatchNorm statistics are recomputed on the clean training clips. At a constant learning rate the weights move around a good region, and their average lands near its middle. That point generalizes better and is less overconfident than any single epoch. Together with mixup, it removed the overfitting of every architecture.

### Squeeze-and-excitation (SE)
Each block computes one weight per channel from the whole clip and rescales the channels:
$$s = \sigma\Big(W_2\,\mathrm{ReLU}\big(W_1\,\tfrac1T\textstyle\sum_t U_{:,t}\big)\Big)\in(0,1)^C, \qquad \text{out} = \mathrm{pool}\big(\mathrm{LeakyReLU}(s\odot U + \mathrm{skip}(x))\big).$$
Early channels are roughly frequency bands, so the block can turn up the bands where a mask removes energy, for each clip.

### Attentive statistics pooling
A small network weights every time step, separately per channel, and the pooled output is the weighted mean and standard deviation:
$$e_t = W_2\tanh(W_1[h_t;\mu;\sigma]+b_1)+b_2, \quad \alpha_{c,t} = \frac{e^{e_{c,t}}}{\sum_\tau e^{e_{c,\tau}}}, \quad \tilde\mu_c = \sum_t\alpha_{c,t}h_{c,t}, \quad \tilde\sigma_c = \sqrt{\textstyle\sum_t\alpha_{c,t}h_{c,t}^2 - \tilde\mu_c^2}.$$
The model can listen to voiced frames instead of averaging in the silence.

### AdaBN
BatchNorm normalizes channel $c$ with stored statistics:
$$y_c = \gamma_c\frac{x_c-\mu_c}{\sqrt{\sigma_c^2+\epsilon}} + \beta_c.$$
AdaBN replaces $\mu_c$ and $\sigma_c^2$ (measured on the training audio) by their values on the test audio $\mathcal T$, using no labels:
$$\mu_c \leftarrow \mathbb E_{x\in\mathcal T}[x_c], \qquad \sigma_c^2 \leftarrow \mathrm{Var}_{x\in\mathcal T}[x_c].$$
This corrects the level of every feature channel for the new speakers and microphones.

### Pseudo-labels
The test clips the current ensemble is sure about get its labels, and the two classes are balanced to the size of the smaller one:
$$\mathcal P_1 = \{x\in\mathcal T: \hat p(x)\ge 0.85\}, \qquad \mathcal P_0 = \{x\in\mathcal T: \hat p(x)\le 0.15\}.$$
The model is then trained on the labelled clips plus these:
$$\min_\theta \sum_{(x,y)\in\mathcal S}\ell(f_\theta(x), y) + \sum_{x\in\mathcal P}\ell\big(f_\theta(x), \mathbb 1[\hat p(x)\ge0.5]\big).$$
The ensemble is right on about 99.5% of the labelled clips it is this sure about. The pseudo-labels teach the model what the test speakers and microphones sound like, in both classes.

### DANN (domain-adversarial training)
A domain head $d$ reads the network's embedding and learns to tell training clips from test clips. The feature layers $\theta_f$ and the mask head $\theta_y$ are trained to keep the mask loss low while making the domain head fail:
$$(\hat\theta_f,\hat\theta_y) = \arg\min_{\theta_f,\theta_y}\ \mathcal L_y(\theta_f,\theta_y) - \lambda\,\mathcal L_d(\theta_f,\hat\theta_d), \qquad \hat\theta_d = \arg\min_{\theta_d}\mathcal L_d(\hat\theta_f,\theta_d).$$
This is done in one backward pass with a gradient reversal layer, the identity going forward and $-\lambda$ going back:
$$R_\lambda(h) = h, \qquad \frac{\partial R_\lambda}{\partial h} = -\lambda I.$$
The strength $\lambda$ rises from 0, so the domain head first learns to separate the sets ($p$ is training progress from 0 to 1):
$$\lambda(p) = 0.5\Big(\frac{2}{1+e^{-10p}}-1\Big).$$
The motivation (Ben-David et al.): test error ≤ training error + the distance between the two sets in feature space + a constant. DANN shrinks the middle term.

### Domain gap probe
A fresh logistic regression on the frozen embeddings is fitted on half of the held-out labelled clips and half of the test clips. It is scored on the other halves:
$$\mathrm{AUC} = P\big(s(x_{\text{test}}) > s(x_{\text{labelled}})\big).$$
1.0 means the sets are perfectly separable, 0.5 that they are indistinguishable.

### Fisher vectors (member F)
- Each 10 ms frame gets 48 numbers: 24 cepstral coefficients of 40 linear-frequency bands, plus their time derivatives:
$$c_{t,q} = a_q\sum_{f}b_{t,f}\cos\Big(\frac{\pi q(f+\frac12)}{40}\Big), \qquad \Delta c_{t,q} = \frac{2(c_{t+2,q}-c_{t-2,q}) + (c_{t+1,q}-c_{t-1,q})}{10}.$$
- A Gaussian mixture with $K = 64$ components (the dictionary) is fitted to frames of the labelled clips, without labels. It gives memberships $\gamma_t(k)$:
$$p(x) = \sum_k w_k\,\mathcal N\big(x;\mu_k,\mathrm{diag}(\sigma_k^2)\big), \qquad \gamma_t(k) = \frac{w_k\mathcal N(x_t;\mu_k,\sigma_k^2)}{\sum_j w_j\mathcal N(x_t;\mu_j,\sigma_j^2)}.$$
- The Fisher vector of a clip with $T$ frames describes, per component, how far its frames are shifted ($u_k$) and how much more or less spread they are ($v_k$):
$$u_k = \frac{1}{T\sqrt{w_k}}\sum_t\gamma_t(k)\frac{x_t-\mu_k}{\sigma_k}, \qquad v_k = \frac{1}{T\sqrt{2w_k}}\sum_t\gamma_t(k)\Big[\frac{(x_t-\mu_k)^2}{\sigma_k^2}-1\Big].$$
- That gives 64 × 48 × 2 = 6144 numbers. Each number then goes through a signed square root, and the vector is normalized to length 1. Labelled and test vectors are centred separately.

### SVM
A kernel SVM with an RBF kernel on the Fisher vectors $a$:
$$g(a) = \sum_i\beta_i(2y_i-1)\,\kappa(a_i,a) + b, \qquad \kappa(a,a') = e^{-\gamma\lVert a-a'\rVert^2}, \qquad 0 \le \beta_i \le C.$$
Its score $g$ is turned into a probability by a logistic curve fitted on the OOF scores (Platt scaling).

### Fisher network
$$h_1 = \mathrm{ReLU}(\mathrm{BN}(W_1a+b_1)), \quad h_2 = \mathrm{ReLU}(\mathrm{BN}(W_2h_1+b_2)), \quad \hat p = \sigma(w^\top h_2+b_3),$$
It has 1024 hidden units and strong dropout. It is trained with mixup and pseudo-labels, and with DANN on $h_2$.

### The matcher (self-supervised continuation)
- Any clip is cut at a random sample; the sound after the cut truly continues the sound before it. That gives unlimited training pairs with no labels.
- Two networks turn the 128 ms before and after a cut into unit vectors $a_i$ and $b_i$. In a batch, each must find its partner (InfoNCE, with a learned sharpness $\tau$):
$$\mathcal L = -\frac1{2B}\sum_i\Big[\log\frac{e^{\tau a_i\cdot b_i}}{\sum_j e^{\tau a_i\cdot b_j}} + \log\frac{e^{\tau a_i\cdot b_i}}{\sum_j e^{\tau a_j\cdot b_i}}\Big].$$
- A second, pair network checks each candidate join. It uses a linear-prediction test: predict 24 samples across the join from the 24 before them, and look at the errors:
$$e_n = x_n - \sum_{k=1}^{24}c_k\tilde x_{n-k}.$$
  At a true join the errors stay small; at a wrong one they jump. The pair network may also answer "no continuation".

### Link probabilities
The pair network gives log-odds $s_{ij}$ that clip $j$ continues clip $i$. A clip has at most one successor and one predecessor. With $\pi$ the share of clips that have a successor, the probabilities are
$$p_{ij} \propto \frac{\pi}{1-\pi}e^{s_{ij}}\cdot P(i\text{ has no other successor})\cdot P(j\text{ has no other predecessor}),$$
solved by belief propagation. $\pi$ is re-estimated from the $p_{ij}$ until it settles.

### Voice comparison (LDA)
Two consecutive clips also share a voice. Clip descriptions $x$ (3076 numbers, reduced to 200 by PCA) are projected onto the 30 directions $w$ that maximize $w^\top S_t w / w^\top S_w w$:
$$S_w = \frac1{2|\mathcal E|}\sum_{(i,j)\in\mathcal E}(x_i-x_j)(x_i-x_j)^\top, \qquad S_t = \mathrm{Cov}(x),$$
where $\mathcal E$ is the set of links. These directions vary a lot between clips but little within a recording. Their cosine similarity adds evidence to $s_{ij}$.

### Combining linked clips
With $u_i = \log\frac{\hat p_i}{1-\hat p_i}$, two clips linked with probability $p_{ij}$ share their label with probability $q_{ij} = \tfrac12 + \tfrac12 p_{ij}$. Belief propagation, exact on chains, passes the messages
$$m_{j\to i} = 2\,\mathrm{artanh}\Big((2q_{ij}-1)\tanh\frac{u_j+\sum_{k\ne i}m_{k\to j}}{2}\Big), \qquad u_i' = u_i + \sum_j m_{j\to i}.$$
For a certain link this adds the two log-odds, so the surer clip wins.

### Finding the speakers
1. Small groups of about 60 similar-sounding clips are made by k-means in the voice space; each is usually part of one recording.
2. Groups are joined if their averages $c_1, c_2$ (over $n$ clips) differ no more than two recordings of one labelled speaker do. The distance is
$$d^2(c_1,c_2) = (c_1-c_2)^\top\Big(2S_r + \frac2n S_c + \epsilon I\Big)^{-1}(c_1-c_2).$$
   Here $S_r$ is the covariance of the differences between recordings of the same labelled speaker (the mask's effect included), and $S_c$ the within-group covariance. The joining is done by Ward clustering with a cut at distance 12.

### Removing a speaker's tilt
A speaker's log-odds $u_i$ mix his masked and unmasked clips. Two Gaussians with means $a < b$ and a shared width are fitted by EM, with the share $w$ pulled gently towards one half:
$$\gamma_i = \frac{w\,\mathcal N(u_i;b,\sigma^2)}{w\,\mathcal N(u_i;b,\sigma^2) + (1-w)\,\mathcal N(u_i;a,\sigma^2)}, \quad w = \frac{\sum_i\gamma_i + n/4}{3n/2}, \quad b = \frac{\sum_i\gamma_iu_i}{\sum_i\gamma_i}, \quad a = \frac{\sum_i(1-\gamma_i)u_i}{\sum_i(1-\gamma_i)}.$$
The border is moved to the middle: $u_i \leftarrow u_i - \frac{a+b}{2}$.

### Votes
The 15 clips $N(i)$ of the same speaker that sound most like clip $i$ (usually the same recording) each give a vote between −1 and 1:
$$u_i \leftarrow u_i + \frac1{15}\sum_{j\in N(i)}\tanh\frac{u_j}{2}.$$

### The safety check
If a found speaker is really only one half of a person (say, all masked), a border through the middle would cut at random. The links reveal this, because two consecutive seconds belong on the same side. A speaker's border is only moved if at least 62% of its linked pairs stay together.

### Averaging speaker searches
With $w_i^{(s)}$ the log-odds of clip $i$ after search $s$ (tilt removed, votes added),
$$u_i = \frac{1}{10}\sum_{s=1}^{10} w_i^{(s)},$$
and the links are applied to $u_i$. A clip only changes if most searches agree.

### A second round
The average $u_i$ is passed through every search's tilt and votes once more, $u_i' = \frac{1}{10}\sum_s \mathrm{votes}_s(\mathrm{untilt}_s(u))_i$, and the links are applied to $u_i'$, once. The borders are already near 0 after the first round, so this mostly adds votes from similar clips of the same speaker, now with better predictions as voters. Applying the links in both rounds would count every link twice; on the labelled clips that cost 1.5 points instead of 0.7.
