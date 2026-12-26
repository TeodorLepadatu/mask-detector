# Surgical Mask Detection from Speech

*A five-model ensemble trained from scratch, adapted to the test audio, and judged one recording at a time (0.898 private, 0.911 public test accuracy; 2nd place)*

Lepadatu Teodor. The full report, with the same content, is [`docs/report.pdf`](docs/report.pdf); this file is generated from its LaTeX sources by `docs/make_readme.py`.

## Abstract

The task: decide from one second of speech whether the speaker wears a surgical mask, with no pretrained models and no extra data. What made it hard was not the mask but the test set. Its clips come from other speakers and other recordings than the 9000 labelled ones; a simple classifier tells the two apart with an AUC of 0.96. The new recordings also happen to lack high frequencies the way a masked voice does, so every model over-calls masks. And models that are right on 93% of the clips of speakers they know drop to 75% on speakers they have never heard.

This report follows my 34 submissions problem by problem. A residual CNN on log-mel spectrograms overfitted (0.757), and augmentation imitating other voices and microphones helped only slightly (0.759). Models that read the clip differently, a CNN + transformer and two SincNets on the raw waveform, made different mistakes; with mixup and stochastic weight averaging the overfitting disappeared (0.830). Next came learning from the unlabelled test audio: AdaBN, pseudo-labels, domain-adversarial training, plus a fifth member built on Fisher vectors. That brought the five-model ensemble to 0.856 public (0.841 private), 0.943 out of fold and an F1 of 0.937 on the validation set. The last step changed no model at all. A self-supervised network finds consecutive clips, the speakers are recovered from their voices, and each speaker's bias towards one class is removed. Averaged over ten speaker searches, this reached **0.911** public and **0.898** private, good for 2nd place on the private leaderboard and 1st place on the public leaderboard. That final gain depends on how the test set was collected (Section 8.1); the detector on its own is at 0.856. Along the way I explain what every technique does and why I used it, and give the hyperparameter studies, the validation metrics and every submitted attempt, failures included.

## Contents

1. [Task, data, rules and evaluation](#1-task-data-rules-and-evaluation)
2. [Background: how sound is turned into numbers](#2-background-how-sound-is-turned-into-numbers)
3. [The problems this project had to solve](#3-the-problems-this-project-had-to-solve)
4. [A first model, and overfitting (submissions 1–3)](#4-a-first-model-and-overfitting-submissions-13)
5. [New speakers and recordings (submission 4)](#5-new-speakers-and-recordings-submission-4)
6. [Models that make different mistakes (submissions 5–15)](#6-models-that-make-different-mistakes-submissions-515)
7. [Learning from the unlabelled test audio (submissions 16–30)](#7-learning-from-the-unlabelled-test-audio-submissions-1630)
8. [Judging clips together: links and speakers (submissions 31–34)](#8-judging-clips-together-links-and-speakers-submissions-3134)
9. [Hyperparameters and how they were chosen](#9-hyperparameters-and-how-they-were-chosen)
10. [Results on the validation set](#10-results-on-the-validation-set)
11. [The ensemble](#11-the-ensemble)
12. [What worked and what did not](#12-what-worked-and-what-did-not)
13. [Conclusion](#13-conclusion)

## 1. Task, data, rules and evaluation

**Task and data.** Given one second of speech (16 kHz, mono), decide whether the speaker is wearing a surgical mask. There are 8000 labelled clips in `train.txt`, 1000 in `validation.txt`, and 3000 unlabelled test clips. Just over half of the labelled clips (51%) are masked. Submissions are ranked by accuracy.

**Rules.** No pretrained networks and no outside data. Every model here starts from random weights and learns only from the 9000 labelled clips; I even wrote the mel filterbank and the SincNet filters myself. The unlabelled test audio *is* used, to adapt the models (Section 7), but its labels were never available to me.

**How this report is organised.** Section 2 is background: how audio becomes numbers (waveform, FFT, spectrogram, mel scale). Readers who know signal processing can skip it. Section 3 then lays out the problems I ran into, each backed by a graph or a measurement. After that, Sections 4–8 go through the submissions in order. For each group I say what problem it targeted, what I submitted and how every trick works. Failed attempts are included; untried ideas are not. The hyperparameter studies, the validation metrics and the ensemble analysis come last (Sections 9–11). Table 1 shows where each documentation requirement is covered.

| requirement | where |
|---|---|
| feature set and feature representation | Sections 2, 4.2, 5, 6.2, 7.3 |
| tested models (at least two) | CNN, CNN + transformer, two SincNets, SVM, MLP: Table 3 |
| data preprocessing and augmentation | Sections 4.2, 4.2, 5, 6.2 |
| hyperparameter tuning, with tables and figures | Section 9, Tables 10–16 |
| accuracy, precision, recall, F1 on the validation set | Section 10, Table 17 |
| all tried approaches, also unsuccessful ones | Sections 4–8, Figure 27 |

*Table 1: The documentation guidelines of the competition and where this report covers them.*

**Metrics.** Besides accuracy I report precision, recall and F1, always for the *mask* class. To compare models I also use *log loss* (binary cross-entropy). It punishes a confident mistake far more than a hesitant one, so a model with honest probabilities scores well, and honest probabilities matter once several models are averaged.

**Cross-validation.** From try 4 onwards every script uses the same 5 stratified folds of the 9000 labelled clips. A fold model trains on 7200 clips and predicts the other 1800. Put together, the five folds give an *out-of-fold* (OOF) prediction for every labelled clip, so any two models can be compared, or combined, on exactly the same clips. The validation scores in Section 10 are simply the OOF predictions for the 1000 `validation.txt` clips. On the test set, the 5 fold models are averaged.

## 2. Background: how sound is turned into numbers

A good part of this project is signal processing rather than machine learning. This section covers the notions the rest of the report leans on, roughly in the order the audio meets them.

**The waveform and the sampling rate.** A microphone measures air pressure over time. Our recordings store that measurement 16 000 times per second, as 16-bit integers, which I rescale to numbers between -1 and 1. That list of numbers is the *waveform*, and one clip is 16 000 of them. At 16 kHz nothing above 8 kHz can be represented (half the sampling rate, the *Nyquist* frequency). So every clip covers 0–8 kHz.

**Pitch, harmonics and formants.** Any sound can be written as a sum of pure tones. Vowels and other voiced sounds have a *fundamental frequency*, the rate at which the vocal folds vibrate. We hear it as *pitch*: roughly 85–180 Hz for men and 165–255 Hz for women. On top of it sit *harmonics* at whole multiples. The mouth and throat amplify some regions of frequency, the *formants*, and that is what makes an “a” sound different from an “i”. Consonants like “s” and “f” are different again: noise-like, with most of their energy above 4 kHz.

**Why a mask is audible at all.** A surgical mask is a thin layer of fabric. Low frequencies pass through it almost untouched; part of the energy above 3–4 kHz is absorbed (Figure 2a). In other words it behaves like a gentle *low-pass filter*, and the voice comes out a bit muffled. That is a small effect. Voice, words and microphone all change the sound far more from one clip to the next, and the detector has to look past all of them.

**Frames and windows.** Speech changes every few tens of milliseconds, so it is analysed in short overlapping pieces, *frames*. Mine are 64 ms long (1024 samples), one every 10 ms. Before analysis each frame is multiplied by a *window*, a bell-shaped curve that fades it in and out; cutting it abruptly would add frequencies that were never in the sound.

**The Fourier transform (FFT) and the spectrum.** The Fourier transform takes a frame and tells you which pure tones it contains: for every frequency, how strong it is (*magnitude*) and where its wave starts (*phase*). The FFT is just the fast algorithm for it. A 1024-sample frame gives 513 frequency *bins*, 15.6 Hz apart. Squaring the magnitudes gives the *power spectrum*, the energy at each frequency. I throw the phase away; it barely affects how speech sounds.

**The spectrogram.** Lay the spectra of all frames side by side and you get a *spectrogram*: time runs left to right, frequency bottom to top, and brightness is energy (Figure 6). Harmonics show up as horizontal stripes and formants as bright bands, while consonants appear as bursts near the top. Members A and B take this image as input.

**The mel scale and the log-mel spectrogram.** Our ears are picky about low frequencies and sloppy about high ones. 100 Hz and 150 Hz sound clearly different; 6000 Hz and 6050 Hz do not. The *mel scale* spaces frequencies the way hearing does, nearly evenly up to about 1 kHz and then more and more widely. A *mel filterbank* is a row of overlapping triangular bands placed on this scale. Summing the spectrum inside each band turns 513 bins into 128 mel bands, and then I take the logarithm. The logarithm is there for two reasons. Loudness is perceived roughly logarithmically (that is what decibels are). More usefully, a filter such as a mask *multiplies* the energy at each frequency by some factor, and after the logarithm that becomes a plain subtraction: a muffled clip is the same image with its top rows a little darker.

**Decibels and RMS loudness.** The decibel is a logarithmic unit: +10 dB is ten times the power, and changes of 1–3 dB are barely audible. A clip's overall loudness is measured by its *RMS* (root mean square, roughly the typical size of its samples). Loudness depends on how far the speaker sat from the microphone and on its gain, not on the mask. So I remove it: spectrograms have their average log energy subtracted, waveforms are divided by their RMS.

**Equalisation (EQ), and why microphones matter.** An *equaliser* is a tone control. It raises or lowers chosen frequency ranges (more bass, less treble), and its effect is a *gain curve*: how many decibels are added at each frequency. Microphones, sound cards and rooms all act as fixed, unintended equalisers, some brighter, some duller, some with bumps. On a log spectrogram such a curve is simply added to every frame of the recording. This turned out to matter a lot: a duller microphone looks a bit like a mask, which is one of the main problems of this project (Section 3). It is also why the curve is easy to fake during training (the tilt/EQ augmentation).

**DC offset.** Some recordings sit slightly above or below zero instead of oscillating around it. This constant part (“DC”, 0 Hz) carries no speech, so the clip's mean is subtracted first.

**Band-pass filters and the sinc function.** A *band-pass filter* keeps the frequencies between a lower and an upper cutoff and removes everything else. On a waveform it is a *convolution*: each output sample is a weighted sum of nearby input samples, and the weights (the filter's *taps*) decide what passes. For an ideal band-pass filter the taps follow the *sinc* function, a wave that dies out on both sides. SincNet's first layer is 80 of these, and each one is fully described by its two cutoffs.

**Resampling and speed changes.** Playing a clip 5% faster shortens it and raises its pitch, much like a different speaker with a higher voice. Technically, the waveform is read at new positions between the existing samples (*resampling*). The naive way to guess those in-between values blurs the top frequencies, which is exactly where the mask shows. My workaround is to *upsample* with the FFT to four times the sampling rate first, which adds in-between samples without blurring, and only then read the new positions.

**Cepstra and MFCCs.** A spectrum's overall shape, dull or bright, flat or bumpy, can be summarised in a few numbers. Take the log band energies of a frame and express them as a sum of cosine waves along the frequency axis (a *cosine transform*). The first few coefficients describe the slope and the broad bumps; later ones add detail. Done on mel bands, these are the familiar *MFCCs*. Member F does it on equal-width bands instead, so the high frequencies keep their resolution. Frame-to-frame differences (*deltas*) add how the sound is moving.

**Linear prediction.** The vocal tract moves slowly compared to the sampling rate, so each speech sample can be predicted quite well from the few dozen before it. Linear prediction fits those weights on a short stretch of audio. Try 31 uses this to test whether two clips belong together: at a real join the end of one clip still predicts the start of the next, and at a fake join the prediction breaks down.

**The full preprocessing, step by step.** For the spectrogram members (A, B):

1. read the WAV file, scale it to [-1, 1), and cut or pad it to exactly 16 000 samples;
2. split it into 101 frames of 1024 samples (64 ms), one every 160 samples (10 ms), each with a Hann window;
3. FFT every frame and square the magnitudes (513 bins per frame);
4. sum into 128 mel bands between 0 and 8 kHz and take the log, giving a 128 × 101 image;
5. subtract the clip's average log energy, which removes its loudness;
6. standardise every band with its mean and spread over the fold's training clips.

Augmentation (tilt/EQ, time stretch, frequency warp, SpecAugment) is then applied to this image on the GPU, during training only. Tries 1–3 used 512-sample frames and 64 bands. The waveform members (C, D) need much less: remove the DC offset, divide by the RMS, done. Their first layer does the frequency analysis itself.

## 3. The problems this project had to solve

Looking back, nearly everything I tried was an answer to one of six problems. Below is the evidence for each; the later sections describe what I did about them, and Table 2 connects the two.

**Problem 1: from scratch, on 9000 short clips, a network overfits.** My first long training run reached 100% training accuracy. Meanwhile its validation loss climbed from 0.39 to 1.81 (Figure 5). It had memorised the training clips and become badly overconfident.

**Problem 2: the test clips come from other speakers and other recordings.** This is the big one. I trained a classifier to tell two sets of clips apart from their average spectrum (this is called *adversarial validation*). On `train.txt` versus `validation.txt` it is basically guessing, with an AUC of 0.54. Labelled versus test clips, though, it separates almost perfectly: AUC 0.96 (Figure 1b). The map in Figure 1a shows the same thing, with train and validation clips mixed together and whole regions holding nothing but test clips. And the networks themselves see the difference in their own features (Figure 1c).

![](docs/figures/ood_shift.png)

*Figure 1: The distribution shift between the labelled and the test clips. **a.** Every clip is described by the mean and spread of its 64 mel-band log energies, with its loudness removed; t-SNE places similar clips close together. **b.** Adversarial validation: a gradient-boosting classifier learns to tell two sets apart from the same description; histograms of its out-of-fold probability that a clip is a test clip. **c.** The same question asked on each network's features (the domain-gap probe of Section 7.2), before and after the networks were adapted to the test audio.*

**Worse, the test recordings look slightly “masked”.** Figure 2a puts two spectrum differences on top of each other. One is masked minus unmasked clips, i.e. what a mask does. The other is test minus labelled clips, i.e. what the new recordings do. Both remove energy above roughly 3.5 kHz, and the curves correlate at 0.72. A model that learned “less treble means mask” will therefore over-call masks on the test set, and every member did: 57–62% of test clips called masked, against 51% in the labelled data (Figure 2b).

![](docs/figures/mask_vs_shift.png)

*Figure 2: **a.** Difference of the average log energy per mel band (loudness removed), in dB: masked minus unmasked labelled clips (blue), and test minus labelled clips (orange). **b.** Share of the 3000 test clips that members A–D (trained on the labelled clips, before any adaptation) call masked.*

**Problem 3: local scores don't predict the test score.** The labelled clips share their speakers, so every local score is measured on voices the model already knows. Validation and out-of-fold accuracies sit 5–10 points above the public score of the same submission (Figure 3). They also rank submissions badly. Submission 12 tied the best SincNet on validation, then lost 4.6 points on the public test set and 8.0 on the private one. I had to find other evidence: first the shift itself (Figure 1), later a test on speakers the models had never heard.

![](docs/figures/local_vs_public.png)

*Figure 3: Local accuracy (on `validation.txt`, and out of fold on the 9000 labelled clips) against the public test accuracy of the same submission. Every point lies far below the dotted line where both would be equal.*

**Problem 4: one model's mistakes are systematic.** However well a single network is trained, it gets the new recordings wrong in a consistent way. Models that look at a clip differently, as a spectrogram, as a raw waveform or through a classical description, are wrong on different clips, so their average cancels part of the error (Section 6, Figure 26a).

**Problem 5: a new voice pushes all of its clips one way.** Proving this needed the speakers, which are not given. Once I had sorted the labelled clips into speakers (Section 8), I trained the same kinds of model without nine of them and tested on those nine (Section 8.5). The result is striking. On speakers they know, the models are right 87–93% of the time; on speakers they have never heard, 68–75% (Figure 4a). Most of that drop is a *tilt*. One new speaker had 57% of their clips masked and the models called only 22% masked; another, 52% against 30% (Figure 4b). For known speakers the predicted share is close to the truth.

![](docs/figures/unseen_speakers.png)

*Figure 4: **a.** The same three kinds of model on the same 6785 labelled clips: out of fold, where the model has heard other clips of the speaker (blue), and trained without the speaker (orange). **b.** For each of the nine speakers: the share of their clips that is truly masked (black), and the share the average of the three models calls masked when it knows the speaker (circles) and when it does not (squares); the numbers at the bottom are the accuracy on that speaker when the speaker is new.*

**Problem 6: every clip is judged on its own.** The clips were cut from longer recordings of a handful of people. Yet up to submission 30, each second was classified in isolation. That wastes information: two consecutive seconds can't differ in mask, and all clips of one speaker share the same voice, and therefore the same tilt (Section 8).

| problem | what was done | submissions | section |
|---|---|---|---|
| 1. overfitting | cross-validation, SpecAugment, weight decay; finally mixup and SWA | 1–3, 8–11 | 4, 6.3 |
| 2. new speakers and recordings | per-clip loudness, voice and microphone augmentation, TTA | 4 | 5 |
|  | learning from the unlabelled test audio: AdaBN, pseudo-labels, DANN | 16–30 | 7 |
| 3. local scores mislead | adversarial validation, domain-gap probe, unseen-speaker test | 4, 20–27, 32–34 | 5, 7.2, 8.5 |
| 4. one model's mistakes | different architectures and inputs, averaged | 5–15, 28–30 | 6, 7.3 |
| 5. a voice tilts its clips | find the speakers, remove each speaker's tilt, votes | 32–34 | 8 |
| 6. clips judged alone | links between consecutive clips | 31–34 | 8 |

*Table 2: The six problems, what was done about each, and where.*

## 4. A first model, and overfitting (submissions 1–3)

**The problem.** First I needed a detector that worked at all, trained from scratch on 9000 clips, and that did not simply memorise them (Problem 1).

### 4.1 The submissions

- **Submission 1** (try 1, **0.757**). A residual CNN on a 64-band log-mel spectrogram, augmented with small time stretches and shifts. I used 5-fold cross-validation on `train.txt` only to pick the number of epochs (17), then trained five fresh models on all 9000 clips and averaged them. OOF accuracy: 0.869.
- **Submission 2** (try 2, **0.730**). Would one model, trained much longer, do better? No. 300 epochs on `train.txt` plus 100 on everything gave the worst score of the whole project. In Figure 5 the training loss drops to nearly zero, while the validation loss bottoms out at epoch 21 and then climbs from 0.39 to 1.81. Textbook overfitting, and the first evidence that local scores do not predict the test score (Problem 3).
- **Submission 3** (try 3, **0.744**). Try 1 plus SpecAugment, ten times more weight decay and early stopping. It had the best validation accuracy of the three (0.882) and a lower public score. Funnily enough, the private leaderboard ranks it *first* of the three (0.780 against 0.750). The public part was simply too small to judge a step like this.

![](docs/figures/try2_train_validation.png)

*Figure 5: Try 2, one CNN trained for 300 epochs on `train.txt`: loss (left) and accuracy (right) on the training clips and on `validation.txt`. Strong overfitting after about 20 epochs.*

### 4.2 The tricks

**The log-mel spectrogram (feature set).**

Section 2 explains the audio side in detail. In short, the clip becomes an image: 101 frames (one every 10 ms) by a set of mel bands, each pixel the log energy of that band in that frame. I chose it because a mask is an acoustic filter. It changes how much energy each frequency gets, not what is being said, and that is exactly what this image shows; thanks to the logarithm, the filtering is a simple shift the network can pick up. Tries 1–3 use 64 bands, later tries 128. Every band is then standardised with its mean and spread over the training clips.

**The residual CNN (member A from try 8 on).**

A convolution slides a small 3×3 filter across the spectrogram, looking for the same local pattern everywhere. My CNN stacks three residual blocks (two convolutions with BatchNorm, then 2×2 max pooling; 32, 64 and 128 channels) so that later blocks build larger patterns out of smaller ones. Each block also adds its input back to its output. That shortcut makes deeper networks much easier to train, which I was planning to do anyway. An average pool, a 128-unit layer with dropout 0.35 and a single output finish the network. CNNs on spectrograms are a very good starting point for audio classification, so this was the obvious first model.

**Loss function.** The network outputs one number, and its sigmoid is the probability of *mask*; 0.5 or more counts as masked. I train with binary cross-entropy and a class weight, so both classes count equally. Cross-entropy is lowest when the probabilities are honest, and that property is what makes averaging several models sensible later on.

**AdamW and weight decay.** Adam scales each weight's step by the recent size of its gradient. That matters once SincNet arrives, since a filter cutoff and a convolution weight have wildly different gradients. Weight decay pulls every weight slightly towards zero at each step, favouring simpler functions that overfit less. Batch size is 64 everywhere, with a peak learning rate of $10^{-3}$.

**Cross-validation, then refit (tries 1, 3).** Train 5 times, holding out a different fifth each time, and note the epoch where the held-out loss was lowest. The median of those epochs is a training length that was never chosen on the clips it is judged on. Then train 5 new models on everything for that long and average them.

**SpecAugment (try 3).**

An augmentation made for spectrograms. In every training image, a random band of neighbouring frequency rows and a random stretch of time are blanked out (set to the average value). Try 3 blanks two bands of up to 8 of the 64 rows and two stretches of up to 100 ms. From try 4 on it is milder: one band of up to 12 of 128 rows, one stretch. Positions and widths are redrawn every time a clip is used, so the network never sees the same image twice. Without this, a network can latch onto one narrow detail that happens to separate the training clips, say the energy in a single band. With bits of the image randomly missing it has to gather evidence from the whole clip, and that holds up better on new voices. Tries 1–3 also stretch the image in time by up to 15% and shift it by up to 80 ms; how fast someone talks, or when a word starts, has nothing to do with the mask.

**What these submissions taught.** A single long-trained model overfits badly. Stronger regularisation helped the local scores but, judging by the public score, not the test score. That mismatch is what try 4 set out to explain. (The private score later showed the regularisation had helped after all.)

## 5. New speakers and recordings (submission 4)

**The problem.** Submission 3 had improved on validation but not on the test set, and I wanted to know why. The answer was Problem 2: the test clips come from other speakers and other recordings (Figure 1). So try 4 tried to make the model robust to exactly those differences.

### 5.1 The submission

- **Submission 4** (try 4, **0.759**). Several changes at once: 128 mel bands, each clip's loudness removed, augmentation that fakes other microphones and other voices, a milder SpecAugment, 5-fold cross-validation on all 9000 clips with the fold models kept as the ensemble, and test-time augmentation. The reasoning was that a model which has met many fake microphones and voices in training should be less surprised by a real new one. Local scores went *down* (OOF 0.846, validation 0.840), since training had become harder. The test score went up a little.

### 5.2 The tricks

**Adversarial validation (the diagnosis).** Want to know whether two sets of clips come from the same distribution? Train a classifier to tell them apart. At chance level (AUC 0.5) they look alike. If it does better, they differ, and whatever it picks up on is a property of the recordings, since mask labels play no part in it. Train versus validation gave 0.54. Labelled versus test gave 0.96 (Figure 1b), which settled the question.

**Removing each clip's loudness.** Loudness depends on the microphone and how far away the speaker was, so I subtract each clip's average log energy before the per-band standardisation. One number per clip is lost; the shape of the spectrum, which is where the mask shows, stays intact. I also moved to 128 bands (FFT of 1024 samples) to see the damped high frequencies in more detail.

**Tilt and EQ augmentation (other microphones).** Every microphone and room behaves like a fixed equaliser (Section 2). So during training each clip gets its own random gain curve across the mel bands, added to the log-mel image before standardisation. The curve has two parts: a straight *tilt*, where the low and high ends of the spectrum differ by up to about 4 dB in either direction, and three gentle waves of up to about 1 dB at random positions. The tilt imitates brighter or duller microphones; the waves imitate bumps in their response. Every time a clip comes round again, it gets a new curve.

The idea is this. With only a few recordings in the training data, a network can learn that “this much energy above 4 kHz” means *no mask*. Once it has heard the same clips through hundreds of fake microphones, that shortcut stops working, and it has to look at what a mask does *relative* to the rest of the spectrum. That survives a change of microphone, and a change of microphone is precisely what separates the labelled and test recordings (Figure 2a).

**Frequency warp (other voices).** A longer or shorter vocal tract shifts the resonances of the voice up or down. Stretching the frequency axis by up to ±10% imitates a different speaker, which was the best I could do without knowing who the test speakers were. The same resampling step also stretches and shifts the clip in time. Figure 6 shows every transform. All of this runs on the GPU, is redrawn for every clip in every batch, and is switched off at prediction time.

![](docs/figures/augmentation_examples.png)

*Figure 6: Spectrogram augmentation from try 4 on, used by members A and B, on two unmasked (top) and two masked clips (bottom). Each column is one transform; the last combines all of them, as in training.*

**The fold models are the ensemble.** I stopped refitting and simply kept the 5 cross-validation models, averaging them on the test set. It halves the training time. It also means every model in the ensemble has been scored on clips it never saw, so the OOF predictions describe exactly the models I submit.

**Test-time augmentation (TTA).**

Augmentation is usually a training-only thing. With TTA, each test clip is also predicted in 7 slightly altered versions and the 7 probabilities are averaged. For the spectrogram models those versions are: the clip itself, shifted 40 ms either way, played 5% slower or faster, and with the frequency axis stretched by ±4%. The waveform models use the clip, two shifts and four mild speed changes. None of this goes beyond what the models saw in training. Across 5 fold models, a member's prediction ends up averaging 35 forward passes. If a prediction flips when the clip moves by 40 ms, part of it was noise; averaging over views keeps the stable part. The cost is prediction time only.

**What this submission taught.** From 0.744 to 0.759, a modest gain. Augmentation can fake some of the new recordings but not the new speakers. The next step was to bring in models that make *different* mistakes (Problem 4), something the competition's requirement of at least two models had been hinting at, and which I had ignored until then.

## 6. Models that make different mistakes (submissions 5–15)

**The problem.** By try 4, tuning the CNN had stopped paying off on the test set. Its mistakes on the new recordings were systematic, so a better-tuned copy would repeat them. Averaging only helps when the members get *different* clips wrong (Problem 4). So I went looking for models that see a clip in other ways, and along the way found a training recipe that finally fixed the overfitting from Problem 1.

### 6.1 The submissions

- **Submission 5** (try 5, **0.770**). A CNN + transformer, averaged 50/50 with try 4's CNN. +1.1 points.
- **Submission 6** (try 6, **0.800**). A SincNet reading the raw waveform, averaged in thirds with the two spectrogram models. +3.0 points, the biggest jump until the speaker step of submission 32.
- **Submission 7** (try 6, **0.782**). The same SincNet alone. It was the best single model so far, yet weaker than the ensemble, and its curves still showed overfitting (Figure 7). At this point I accepted that no single model would be enough here; it had to be an ensemble.
- **Submissions 8 and 9** (try 7b, **0.803 / 0.814**). The SincNet again, now as 5 fold models trained for 200 epochs with mixup and weight averaging (member C). Interestingly, C alone (9) beat C averaged with the two old spectrogram models (8). Those clearly needed the same recipe.
- **Submissions 10 and 11** (tries 8, 9, **0.813 / 0.820**). So I retrained the CNN (member A) and the CNN + transformer (member B) that way. A + B + C: 0.820.
- **Submission 12** (try 10, **0.768**). A sanity check. Is one SincNet on 8000 clips better than five on 7200 each? On validation they tie (0.898). On the test set the single model loses 4.6 points (public) and 8.0 (private). Five fold models generalise far better to new speakers.
- **Submissions 13–15** (try 11, **0.813 / 0.830 / 0.813**). A SincNet with attention (member D), submitted alone, as A + B + C + D, and as C + D. Dropping the spectrogram members cost 1.7 points, so they stayed.

![](docs/figures/try6_train_validation.png)

*Figure 7: Try 6, one SincNet trained on `train.txt`, validated on `validation.txt`. After the best validation loss (epoch 45, dotted line) the validation loss creeps up.*

|  |  |  | OOF, 9000 clips |  | test |  |
|---|---|---|---|---|---|---|
| member | input | params | accuracy | log loss | mask % | time |
| A. residual CNN (try 8) | 128-band log-mel spectrogram | 691 073 | 0.8630 | 0.3209 | 59.9 | 8.7 h |
| B. CNN + transformer (try 9) | 128-band log-mel spectrogram | 640 130 | 0.8870 | 0.2820 | 61.8 | 6.6 h |
| C. SincNet (try 7b) | raw waveform | 677 569 | 0.9000 | 0.2681 | 58.0 | 9.2 h |
| D. SincNet + attention (try 11) | raw waveform | 835 273 | 0.9069 | 0.2573 | 57.0 | 10.1 h |
| ensemble, ¼ each |  | 2 844 045 | **0.9314** | **0.2431** | 60.6 |  |

*Table 3: Members A–D as trained on the labelled clips (submission 14). Accuracy and log loss are out-of-fold, with TTA. “test mask %” is the share of test clips called masked, before any adaptation (labelled data: 51.2%). “time” is the 5-fold training time on a GTX 1650 laptop GPU.*

### 6.2 The tricks: new models

**Averaging different models (the ensemble).** Suppose two models make independent mistakes. Their average only gets a clip wrong when *both* lean the wrong way, which is rarer than either one failing. Models that read the clip differently (spectrogram versus waveform) are much closer to independent than two versions of the same model (Section 11). Every member gets the same weight.

**CNN + transformer with attention pooling (member B).**

Three residual blocks first compress the spectrogram into 25 steps of 40 ms. Two transformer layers then let every step look at every other step. Why would that help? All sounds in a clip come from the same voice, so comparing, for instance, a fricative with a vowel tells the model something about the mask that neither sound shows alone. At the end, attention pooling gives each step its own learned weight, letting voiced steps (where the muffling is audible) count for more than silence (Figure 8). Transformers trained from scratch overfit quickly. This one got a learning-rate warmup, stronger weight decay and gradient clipping.

![](docs/figures/transformer_swa_attention.png)

*Figure 8: Member B on four held-out clips: spectrogram (top) and the attention-pooling weight of each of the 25 time steps (bottom; dotted line: equal weights). Unlike the CNN, the model does not average the clip evenly.*

**SincNet, a learned filterbank on the raw waveform (member C).**

A spectrogram is a hand-designed analysis. The mel bands, the frame length, throwing away the phase: all of that is decided before the network sees anything. SincNet skips it. It reads the 16 000 samples directly and learns its own frequency analysis.

The first layer is 80 band-pass filters (Section 2), each 251 samples (16 ms) long, slid along the waveform. A normal convolution would have to learn all 251 weights of every filter from just 9000 clips, and the filters usually come out noisy. In SincNet each filter is forced into an ideal band-pass shape (a windowed sinc), and only its lower and upper cutoff are learned, so the whole layer has just 160 parameters. The filters start out spaced like the mel scale and then drift towards where the useful information is (Figure 9). After them comes a 1-D CNN over time: residual blocks with 64 to 256 channels shrink the 16 000 steps to 62, the mean and spread of each channel give 512 numbers, and a small classifier decides. Clips are scaled to unit RMS loudness first.

What I hoped for, and got, was a model free to use a finer frequency resolution exactly where the mask acts. It also keeps information the spectrogram discards, and since it sees the clip so differently, its mistakes differ from those of the spectrogram models.

![](docs/figures/sincnet_long_learned_filters.png)

*Figure 9: Member C, the sinc filterbank. Left: pass band of every filter before (grey, mel spacing) and after training (blue). Right: number of filter centres per 500 Hz band.*

**Waveform augmentation.** The SincNets get the same kinds of augmentation as the spectrogram models, only applied to the audio: a random microphone colouring, a silenced frequency band, a speed change (tempo and pitch together, like another speaker), a time shift, and a short silenced moment (Figure 10). Speed changes run at 4 times the sample rate so the high frequencies, where the mask cue lives, are not blurred.

![](docs/figures/sincnet_long_augmentation_examples.png)

*Figure 10: Waveform augmentation used by the SincNets (C, D), shown as spectrograms of the augmented audio.*

**Squeeze-and-excitation and attentive statistics pooling (member D).**

Member D is the same SincNet with two attention mechanisms borrowed from speaker recognition. I reimplemented both from scratch.

*Squeeze-and-excitation (SE)* lives inside every residual block. In the “squeeze” step each channel is averaged over the whole clip, leaving one summary number per channel. Then comes the “excitation”: a tiny two-layer network reads all those numbers together and produces a weight between 0 and 1 for each channel, and each channel is multiplied by its weight. Early on, channels act roughly like frequency bands. So, clip by clip, the network can boost the bands where a mask removes energy and quieten the ones that mostly describe the voice. Think of it as attention over channels, decided once per clip.

*Attentive statistics pooling (ASP)* changes the very last step, where 62 time steps are squashed into one vector. Plain pooling takes each channel's mean and spread over time; a silent stretch then counts as much as a vowel, which is a waste. ASP lets a small network score every time step, per channel, looking at that step's features together with the clip's overall mean and spread. The scores become weights summing to 1 over time, and the mean and spread are computed with them. Voiced frames, where the muffling can actually be heard, end up counting more than pauses and noise (Figure 11). This one is attention over time.

![](docs/figures/sincnet_attention_pooling.png)

*Figure 11: Member D, attentive statistics pooling on four held-out clips: waveform (top) and pooling weight of each time step (bottom; dotted line: equal weights).*

### 6.3 The tricks: a training recipe that ends the overfitting

I worked this recipe out on the SincNet (try 7b) and then reused it unchanged for members A, B and D. Figures 12 and 13 show what it did: over 200 epochs the validation loss no longer goes up.

**Mixup.** Each training clip is blended with a random partner from the same batch, and the labels are blended the same way. Mix 70% of a masked clip with 30% of an unmasked one and the target becomes 0.7. The network never sees the same example twice. More importantly, it learns to give moderate answers in between examples instead of being sure of everything, and that certainty was exactly the overconfidence in Figure 5. Spectrograms are mixed as if the two sounds were played together (in power, not in log units). Mixup was the only thing that stopped the transformer (member B) from overfitting within a few epochs; the model is powerful, and without it, it simply memorised.

**A long learning-rate schedule.** It starts with a short warmup, so the random initial weights are not thrown around by large, unreliable steps. A cosine decay over 160 epochs follows, first exploring and then settling down. In the final 40 epochs the rate stays small and constant, which is what the weight averaging needs. Weight decay skips biases, normalisation parameters and the sinc cutoffs; on the cutoffs it would drag every filter towards 0 Hz.

**Stochastic weight averaging (SWA).** Usually you keep the weights of one epoch, typically the one with the lowest validation loss (early stopping). SWA keeps an *average* of several. For the last 40 of the 200 epochs the learning rate stays small and constant, so the weights wander around a good region of the loss surface instead of settling at one point. After each of those epochs the current weights go into a running average, and the final model uses that average.

Why should averaging weights work? Because the epochs are close to each other, the average lands near the middle of the good region. There, small changes in the data barely change the loss, and such “flat” solutions tend to generalise better. One detail: the averaged weights match no single epoch, so the BatchNorm statistics (see AdaBN) are recomputed with a pass over the training clips. In practice SWA gave better and less overconfident predictions than any single epoch. It also got rid of early stopping, so no epoch had to be chosen on held-out clips, and it costs essentially nothing.

![](docs/figures/cv_train_validation.png)
![](docs/figures/cnn_swa_cv_train_validation.png)

*Figure 12: The same residual CNN, 5 folds. **Top:** try 4, without mixup and SWA: the validation loss stops improving after about 30 epochs while training accuracy pulls away (overfitting). **Bottom:** try 8, with mixup and SWA (member A): no overfitting over 200 epochs.*

![](docs/figures/sincnet_long_cv_train_validation.png)

*Figure 13: Member C (try 7b), training curves of the 5 folds. Training accuracy (augmented, mixed clips) stays below validation accuracy; validation loss is still slowly falling when averaging starts.*

**What these submissions taught.** Different architectures took the test score from 0.759 to 0.830, and mixup + SWA ended the overfitting. One problem remained untouched. Every member still called about 60% of the test clips masked (Table 3), against 51% in the labelled data: the shift of Figure 2. Class weights did not change that in any meaningful way. The models would have to learn from the test audio itself.

## 7. Learning from the unlabelled test audio (submissions 16–30)

**The problem.** Augmentation can only imitate other recordings. But the 3000 test clips *are* those other recordings, and nothing forbids using their audio; only their labels are unknown. So from submission 16 on, I tried to learn the test distribution from the test clips themselves (Problem 2). I used three tools, roughly from the gentlest to the most invasive: AdaBN, pseudo-labels and DANN. Towards the end a fifth member of a completely different kind joined.

### 7.1 The submissions

- **Submission 16** (try 12, **0.836**). Submission 14 plus AdaBN. Nothing retrained, +0.6 points.
- **Submission 17** (try 17, **0.843**). Member D retrained from scratch with the 828 test clips the ensemble was surest about, using the ensemble's answers as labels. +0.7.
- **Submission 18** (try 18, **0.834**). The same trick for C. Out of fold C got better, yet the score dropped. My explanation: C and D had now learned the same answers, so their mistakes became more alike. Reverted.
- **Submission 19** (try 21, **0.840**). Since the ensemble called 59% of the test clips masked, I raised the threshold from 0.5 to 0.53. It got worse. The excess was not a global bias; it came from particular speakers (Problem 5), which I only understood later. The threshold went back to 0.5.
- **Submissions 20 and 21** (tries 22, 23, **0.844 / 0.852**). DANN fine-tuning, first for D and then for C. C gained 0.8 points, the largest step in this phase.
- **Submissions 22 and 23** (try 24, **0.850 / 0.850**). DANN for B, then for A. No gain, not kept.
- **Submission 24** (try 25, **0.853**). B fine-tuned with pseudo-labels and DANN at the same time. This one stayed.
- **Submissions 25 and 26** (tries 26, 27, **0.850 / 0.847**). The same combination for A and for C. Both went down, so A stayed original and C kept DANN alone.
- **Submission 28** (try 29, **0.850**). A fifth member, F: Fisher vectors with an SVM, at half weight. Its mistakes correlate only 0.16–0.18 with the other members', which looked promising, but the score did not move.
- **Submissions 29 and 30** (try 30, **0.853 / 0.856**). F again, now with a small neural network instead of the SVM, trained with pseudo-labels and DANN; half weight, then full weight. Submission 30 (five members, equal weights) is the best public score the detector reached on its own (0.841 private).

### 7.2 The tricks

**AdaBN.**

Most layers in these networks are followed by *BatchNorm*. While training, a BatchNorm layer tracks the average and spread of each internal feature over the training clips, and rescales the feature to average 0 and spread 1; the next layer learns to expect features at exactly that scale. Test recordings, with their other microphones and voices, produce features at somewhat different levels. Normalised with the stored training statistics, they come out wrong, and every layer after that sees inputs it was never trained on.

AdaBN (adaptive batch normalisation) has a very simple fix: measure those averages and spreads again, this time on the 3000 test clips, and use them instead. In practice a copy of the model is run once over the test clips without augmentation, and each BatchNorm layer swaps in the new statistics. No weights change, no labels are needed, and it takes seconds. On the models trained with mixup and SWA, AdaBN *lowers* the share of test clips called masked by 1.5–3 points, towards the 51% of the labelled data (Figure 14, Table 4). That fits the story of Figure 2: part of the extra “masks” were just the test recordings' weaker treble. The early-stopped CNN of try 4, on the other hand, moved the wrong way, and that is why I didn't trust AdaBN earlier.

![](docs/figures/adabn_mask_fraction.png)

*Figure 14: Share of the 3000 test clips predicted as masked, with TTA (circles) and with TTA after AdaBN (squares). Dashed line: share of masked clips in the labelled data.*

| model | masked, TTA | masked, TTA + AdaBN | test labels changed |
|---|---|---|---|
| CNN, early stopping (try 4) | 60.1% | 65.4% | 218 |
| CNN + transformer, early stop. (try 5) | 63.8% | 62.1% | 141 |
| SincNet, early stopping (try 6) | 60.6% | 57.4% | 173 |
| SincNet, single model, SWA (try 10) | 60.9% | 57.6% | 138 |
| A. CNN, SWA (try 8) | 59.9% | 58.4% | 61 |
| B. CNN + transformer, SWA (try 9) | 61.8% | 60.1% | 71 |
| C. SincNet, SWA (try 7b) | 58.0% | 54.9% | 115 |
| D. SincNet + attention, SWA (try 11) | 57.0% | 54.8% | 135 |
| ensemble A + B + C + D (sub. 14 → 16) | 60.6% | 58.5% | 79 |

*Table 4: AdaBN on the test set. “Test labels changed” counts the test clips whose predicted label differs with and without AdaBN.*

**Pseudo-labels.**

None of the labelled clips shows what the *test* speakers sound like with and without a mask. The ensemble, however, is very sure about some test clips (probability above 0.85 or below 0.15). I checked how often it is right when it is that sure on labelled clips: 99.4–99.6% of the time. Only after seeing that did I decide the risk was worth taking. Those confident test clips go into the training data with the ensemble's answer as their label, and the model now hears the test voices and microphones in both classes. In a way this teaches it what the test distribution looks like without ever seeing a true test label. One catch: confident *mask* clips always outnumber confident *no mask* clips, and training on that imbalance would reinforce the bias. So I keep the same number from each class (Table 5), and recompute the labels whenever the ensemble improves.

| labels from | mask / no mask | kept | OOF accuracy | used for |
|---|---|---|---|---|
| submission 16 | 642 / 414 | 828 | 99.6% | D (try 17), C (try 18) |
| submission 21 | 738 / 469 | 938 | 99.5% | B (try 25) |
| submission 24 | 752 / 544 | 1088 | 99.4% | A, C, F (tries 26, 27, 29, 30) |

*Table 5: Pseudo-labelled test clips: confident clips per class, and clips kept after balancing. “OOF accuracy”: how often the same ensemble is right on labelled clips it is equally sure about.*

**A different decision threshold (submission 19).** Too many clips called masked? Move the border. On the OOF predictions the best threshold was 0.53 (Figure 23). On the test set it lowered the public score, I believe because the extra “masks” are concentrated in a few speakers. Section 8 moves the border per speaker instead, which worked far better.

**Domain-adversarial training (DANN).**

Think of a network as two parts: a feature extractor, which produces the last pooled vector (the *embedding*), and the classifier on top that says mask or no mask. DANN attaches a second small classifier to the same embedding, a *domain classifier*. Its only job is to guess whether a clip came from the labelled set or from the test set, and it is trained normally, so it keeps getting better at that.

The trick is a *gradient reversal layer* placed between the domain classifier and the feature extractor. On the way forward it does nothing at all. On the way back, it flips the sign of the training signal. The result is a tug of war: the feature extractor is pushed to make the domain classifier *fail*, while the mask classifier keeps pulling it towards features that detect masks. Where it settles is a set of features that are useful for masks and look the same for labelled and test clips.

Why bother? Anything that tells the two sets apart is a property of the recordings (microphones, rooms, voices), not of masks, so removing it should let the mask decision carry over to the test set. I also liked that, unlike pseudo-labels, DANN uses all 3000 test clips and never relies on a guessed label, so it cannot learn wrong answers. Each training step uses 64 labelled clips for the mask loss, plus 16 labelled and 16 test clips for the domain loss. The reversal starts at zero and ramps up slowly; at the beginning the domain classifier is random and its signal is pure noise. Members A–D were fine-tuned this way for 30 epochs from their trained weights, basically to make them forget the differences between the two distributions. Member F was trained with DANN from scratch (Figure 16).

**The domain-gap probe.** How do you check that DANN did anything? After training, I fit a fresh, simple classifier (logistic regression) on the network's features to tell held-out labelled clips from test clips. Its AUC measures how different the two sets still look to that network. DANN lowered it for every member, and most for the SincNets, from 0.85 to 0.72 (Figures 15 and 1c).

![](docs/figures/domain_gap.png)

*Figure 15: Domain gap of members A–D before and after fine-tuning (probe AUC, mean of 5 folds).*

![](docs/figures/sincnet_long_dann_training.png)

*Figure 16: DANN fine-tuning of member C. Left: the share of clips the domain classifier assigns to the right set falls towards 50%. Middle: held-out accuracy per epoch. Right: domain gap per fold before and after.*

**Results of the adaptation.** Table 6 lists every adaptation in the order I tried them. DANN narrowed the gap for every member without hurting it on labelled clips, and it helped most where the gap was widest, on the SincNets. Pseudo-labels were more mixed: good for D and B, bad for C and A. I think the reason is that they hand each model the ensemble's own opinion, and the more members learn it, the more alike they become. Individually these steps are small (1–7 of the 900 public clips). The trend across all the kept steps, 0.836 to 0.853, is what convinces me. The private scores back the trend (0.831 to 0.840) but not every single call; adapting A (submission 25), which I dropped because of its public score, turned out to be the best of these steps on the private part (0.844).

| try | member | method | OOF before | OOF after | domain gap | sub. | public | private |
|---|---|---|---|---|---|---|---|---|
| 17 | D | pseudo-labels, from scratch | 0.9069 | 0.9096 | — | 16 → 17 | 0.836 → **0.843** | 0.831 → 0.836 |
| 18 | C | pseudo-labels, from scratch | 0.9000 | 0.9101 | — | 17 → 18 | 0.843 → 0.834 | 0.836 → 0.830 |
| 22 | D | DANN (and pseudo-labels) | 0.9096 | 0.9110 | 0.838 → 0.716 | 17 → 20 | 0.843 → **0.844** | 0.836 → 0.835 |
| 23 | C | DANN | 0.9000 | 0.9010 | 0.852 → 0.720 | 20 → 21 | 0.844 → **0.852** | 0.835 → 0.840 |
| 24 | B | DANN | 0.8870 | 0.8823 | 0.778 → 0.682 | 21 → 22 | 0.852 → 0.850 | 0.840 → 0.839 |
| 24 | A | DANN | 0.8630 | 0.8586 | 0.714 → 0.695 | 22 → 23 | 0.850 → 0.850 | 0.839 → 0.837 |
| 25 | B | pseudo-labels + DANN | 0.8870 | 0.8820 | 0.782 → 0.662 | 21 → 24 | 0.852 → **0.853** | 0.840 → 0.840 |
| 26 | A | pseudo-labels + DANN | 0.8630 | 0.8573 | 0.713 → 0.696 | 24 → 25 | 0.853 → 0.850 | 0.840 → 0.844 |
| 27 | C | pseudo-labels + DANN | 0.9000 | 0.8983 | 0.854 → 0.720 | 25 → 26 | 0.850 → 0.847 | 0.844 → 0.838 |

*Table 6: Adapting members A–D to the test audio. Each row replaces one member of the ensemble; bold public scores are the steps that were kept (chosen on the public score; the private score was not visible).*

### 7.3 The tricks: member F, Fisher vectors

**Why a fifth, different member.** Members A–D come in two pairs that predict almost the same thing. On the test set, A and B correlate at 0.90, C and D at 0.95. Improving those four further cannot fix a clip that both pairs get wrong. Fisher vectors are a classical method that works nothing like a neural network, which is exactly what I was after.

**Frame features.** Every 10 ms, the spectrum of a short frame is summed into 40 bands of *equal* width. Unlike the mel scale, this keeps detail at 3–8 kHz, where the mask acts. After removing the clip's average level, I summarise the shape of each frame's spectrum in 24 cepstral numbers and add 24 more for how they change over time (Section 2). Frames more than 30 dB below the clip's loudest one are dropped, since they describe the room more than the voice. Each clip becomes a cloud of about 100 points, 48 numbers each.

**The dictionary of typical sounds and the Fisher vector.** A classifier wants one fixed-size vector per clip. A clip, though, is a sequence of different sounds, and just averaging its frames would smear an “s” and an “a” together. Fisher vectors get around this in two steps.

1. **A dictionary of typical sounds.** A Gaussian mixture model is fitted to 150 000 frames from the labelled clips (labels unused). It finds 64 clouds of points, each with a centre, the typical frame, and a spread per feature. Roughly, each cloud is one kind of speech sound: part of a vowel, a fricative, a pause.
2. **How this clip differs from the dictionary.** Each frame of a clip is softly assigned to the clouds it resembles. Then, cloud by cloud, the clip's frames are compared with the cloud: how far their average sits from its centre, and whether they are more or less spread out, for each of the 48 features. Stack these differences for all 64 clouds and you have the Fisher vector, 2 × 64 × 48 = 6144 numbers.

Before classification the vector is normalised (a signed square root of every number, then scaling to unit length). I also centre the labelled and test vectors separately, which is the AdaBN idea applied to this input. Three dictionaries with different random starts are trained, and their classifiers averaged.

The appeal is that a mask nudges every speech sound a little in the same direction, and a Fisher vector compares like with like: this clip's “a” against the typical “a”, its “s” against the typical “s”. Being non-neural, it also makes different mistakes from the networks. Figure 17 shows what the dictionary learned about masks: for most sounds, masked clips carry relatively more energy below about 3.5 kHz and less above it.

![](docs/figures/fisher_vector_dictionary.png)

*Figure 17: The dictionary of member F. Left: average spectrum of each of the 64 sound groups, from dull (bottom) to bright (top). Right: difference between masked and unmasked clips within each group (blue: quieter with a mask, orange: louder).*

**The SVM (try 29) and the Fisher network (try 30).** I started with an SVM, which places the border between the classes with the widest possible margin and copes well with many features and few examples; an RBF kernel lets that border bend. In try 30 a small neural network replaced it (two hidden layers of 1024 units, heavy dropout). It is simply the better classifier here, 0.874 against 0.850 out of fold, both without test audio. And unlike an SVM, it can be trained with mixup, pseudo-labels and DANN.

**What these submissions taught.** Learning from the test audio took the score from 0.830 to 0.856, and every network's features moved closer to the test distribution (Figure 1c). Yet when I tested the same kinds of model on labelled speakers they had never heard, they still only reached about 75% (Figure 4). What was left of the error sat in particular voices. That is where the next section picks up.

## 8. Judging clips together: links and speakers (submissions 31–34)

**The problem.** Up to submission 30, every clip was judged alone (Problem 6), and a new voice could tilt all of its clips the same way (Problem 5, Figure 4). The clips are not independent, though. They were cut out of longer recordings, and the test set holds only about 10 speakers with a few hundred clips each. Tries 31 and 32 exploit that structure. They don't change any model and don't use a single test label; what changes is how the ensemble's answers for different clips are combined.

- **Submission 31** (try 31, **0.859**). *Links.* Some clips directly continue others, and nobody puts a mask on between two consecutive seconds, so linked clips must share a label. A matcher trained without labels finds the links, and the predictions of linked clips are combined. Only +0.3 points, because just 18% of the test clips have a neighbour.
- **Submission 32** (try 31, **0.902**). *Speakers.* I sorted the test clips by speaker using their voices, removed each speaker's tilt, let similar clips of the same speaker vote, and then applied the links. +4.3 points, by far the largest single jump.
- **Submissions 33 and 34** (try 32, **0.910 / 0.911**). The speaker search is random, so I repeated it 10 times and averaged (33), then added a second round of tilt removal and votes (34).

### 8.1 What this step exploits

To be clear, none of this makes the mask detector better. It relies on two properties of how I believe the test set was collected. Neither involves test labels, outside data or pretrained models, so the rules hold. But if either property were false, the method would gain nothing, which made this a fairly big gamble. It paid off.

- **The test clips are consecutive pieces of the same recordings.** Where a recording was cut, the wave runs on from one clip into the next, so a clip's neighbour is a second opinion on its label.
- **Each speaker was recorded about half the time with a mask.** All twelve labelled speakers have between 41% and 67% masked clips. I assume the same holds for every test speaker. A speaker whose clips are 91% “mask” is therefore being judged wrongly. That assumption held here, but there is no way to check it without test labels.

Almost all of the gain from 0.856 to 0.911 (0.841 to 0.898 on the private part) comes from the second property. So there are really two numbers to keep in mind. For a single clip of a new person, the detector is right 84–86% of the time. The 90–91% is what it achieves on *this* test set, using its structure.

### 8.2 Finding consecutive clips

Where a recording was cut, the end of one clip continues straight into the start of the next: same height, same slope, same vowel (Figure 18). Training data for this comes for free. Cut any clip at a random point, and the sound after the cut truly continues the sound before it. From millions of such cuts, a network learns what a real continuation looks like, with no labels at all.

- **Stage 1** reads 128 ms on either side of a cut and turns each side into a vector. It is trained so that each side picks out its own partner from everything else in the batch. On held-out cuts it ranks the true continuation first among 9000 candidates 91% of the time.
- **Stage 2** takes a close look at the 20 most likely partners of each clip, and is allowed to answer “none”; most test clips have no continuation in the test set at all. Its most useful input turned out to be linear prediction (Section 2): the samples just before the join should predict the ones just after it, and at a wrong join they don't.
- **Matching.** A clip can have at most one successor and one predecessor, so the raw scores are turned into consistent link probabilities. When a cut falls in a pause and the wave says little, a comparison of the two voices acts as a second opinion.

Because the matcher never sees a mask label, the labels can be used to check it. For links with p > 0.9, the two labelled clips have the same label 99.4% of the time, and the share of real links the matcher predicts matches the measured one (Table 7, Figure 19).

|  | labelled clips |  |  | test clips |  |
|---|---|---|---|---|---|
| link probability | links | same label | real (matcher's estimate) | links | impossible ones |
| p > 0.5 | 5025 | 97.7% | 95.3% (96.2%) | 494 | 27 |
| p > 0.9 | 4447 | 99.4% | 98.9% (99.4%) | 379 | 10 |
| p > 0.99 | 3826 | 99.9% | 99.8% (99.9%) | 307 | 5 |

*Table 7: Links found by the matcher. “Impossible ones”: links found between test clips and labelled clips, which cannot be real (other speakers); they estimate the false links among the test links.*

![](docs/figures/clip_links_joins.png)

*Figure 18: Top: three pairs of test clips linked with p > 0.99, around the join (blue: end of one clip, orange: start of the other). The wave continues across the join. Bottom: the same clips followed by a random clip.*

![](docs/figures/clip_links_check.png)

*Figure 19: Left: link probability against the share of real links measured with the labels. Right: test clips whose label changes when the links are used.*

**Combining linked clips.** When two clips are surely linked, their evidence is added up and the more confident one wins. An uncertain link counts for less. Along a chain of linked clips every clip ends up hearing from all the others (belief propagation). On labelled clips, thinned to the link density of the test set, this removed 13% of the errors. On the test set it changed 100 labels, which became submission 31.

### 8.3 Finding the speakers

One test speaker had 91% of their clips called *mask* by submission 30, even though every labelled speaker was recorded both ways. For that speaker the models are hearing the voice, not the mask. Links can't fix that either, since the neighbours share the same bias. Speakers are not given, so I had to find them from the sound, in two steps:

1. **Small groups** of about 60 clips that sound alike (k-means on voice descriptions, with linked clips pulled together). One such group is usually a piece of one recording.
2. **Joining the groups of one person.** Two groups are merged when they differ no more than two recordings of the same labelled speaker do.

Why not cluster in one go? Because a person's masked and unmasked recordings sound different, and plain clustering happily splits them. In one case it turned a single man into two “speakers”, one called 18% masked and the other 95%. Balancing each half would have broken hundreds of correct answers. I tuned the settings on left-out labelled speakers; about 9 clips in 10 ended up with the right person. In the test set the search found seven speakers (Figure 20, Table 8).

### 8.4 Removing each speaker's tilt

For a single speaker, the ensemble's answers should form two humps, one for the masked clips and one for the unmasked. I fit two bell curves to them and move that speaker's border between mask and no mask from the middle of the scale to the middle between the humps. Next, the 15 most similar clips of the same speaker (usually from the same recording) vote, and only then are the links applied. Order matters here. With the tilt still in place the votes just repeated it; once it is gone, they help.

There is a safety check as well. Suppose a “speaker” found by the search were really just the masked half of a person. Putting a border through its middle would then split clips at random, and the links would show it, because consecutive clips would keep landing on opposite sides. So a speaker's tilt is only removed if at least 62% of their linked pairs stay together. All seven passed.

![](docs/figures/clip_links_speakers.png)

*Figure 20: The seven test speakers found. Left: share of clips called masked by submission 30 (circles) and after removing the tilt with votes and links (squares); shaded: range of the twelve labelled speakers. Right: each speaker's predictions and their own border (orange).*

| clips | pitch | called masked: before → after | linked pairs together | labels changed |
|---|---|---|---|---|
| 600 | 94 Hz | 58% → 55% | 93% of 105 | 27 |
| 280 | 111 Hz | 91% → 49% | 75% of 53 | 118 |
| 547 | 115 Hz | 56% → 51% | 86% of 70 | 40 |
| 568 | 126 Hz | 58% → 54% | 75% of 79 | 46 |
| 289 | 213 Hz | 44% → 49% | 76% of 34 | 28 |
| 389 | 213 Hz | 36% → 50% | 87% of 45 | 60 |
| 311 | 230 Hz | 47% → 50% | 74% of 43 | 19 |

*Table 8: The test speakers found, and what removing the tilt changes. “Linked pairs together”: the safety check. With the links, 339 labels change against submission 30.*

### 8.5 Testing on speakers the models have never heard

None of this can be tested with the usual folds, since every speaker in them is known to the models. Once the twelve labelled speakers had been found, though, a fair test was possible. I trained three kinds of model (a SincNet, a mel CNN and the Fisher-vector SVM) without three of the speakers and tested them on those three, for three groups of three. Then I ran the whole procedure on the unseen speakers, thinned to the test set's link density (Table 9). This test also explained why links on their own had helped so little. On new speakers, the more confident of two linked clips is often the wrong one, because a tilted speaker's clips are wrong *and* confident. Removing the tilt first is what makes the links and votes work.

| nine unseen speakers, average of 24 samples | accuracy | gain (worst to best sample) |
|---|---|---|
| ensemble of the three models | 0.746 |  |
| + links (as submission 31) | 0.756 | +1.0 (-0.5 to +2.1) |
| + tilt removed | 0.761 | +1.5 (-1.9 to +4.1) |
| + tilt removed and votes | 0.771 | +2.5 (-0.6 to +5.9) |
| + tilt removed, votes and links (as submission 32) | **0.781** | **+3.4** (+0.3 to +8.2) |
| the same, if the true speakers were known | 0.799 | +5.2 |

*Table 9: The procedure on labelled speakers that the models never heard.*

### 8.6 Repeating the speaker search

The speaker search involves randomness, and two runs disagree on 30–40 test clips. On the unseen labelled speakers, one search could score up to 2 points better or worse than another. Try 32 trains nothing new. It repeats the search 10 times and averages what each run concludes about every clip, so a clip only changes if most runs agree (submission 33). Submission 34 adds a second round of tilt removal and votes before the links; mostly that means extra votes, now from better predictions. The links are still applied only once, because counting them twice hurt the labelled clips. On unseen speakers, averaging gained a modest +0.1 point but made the results less spread out, and the second round added +0.4. I tried four other ideas the same way and dropped them. The most instructive failure was a classifier per speaker, which lost 2–4 points: it learned the differences between recordings rather than the mask.

![](docs/figures/speaker_searches.png)

*Figure 21: Ten speaker searches on the test clips. Left: for the 102 clips on which single searches disagree, the share of searches that call the clip masked. Right: how many labels of each search, and of submissions 33 and 34, differ from submission 32.*

**Result.** Submission 32 scored **0.902**, 42 public clips more than submission 30, and a third of its 339 changed labels belong to the speaker who had been called 91% masked. Submission 33 changed 71 labels relative to 32 and scored 0.910. Submission 34 changed 127 and scored **0.911**, the best public score. The private part confirms the whole step: links +0.9, speakers +3.6, averaged searches +1.1 (0.841 → 0.850 → 0.886 → **0.898**). The one thing that didn't hold up was the second round. Submission 34 is 0.1 points below 33 on the private part (3 of 2100 clips), which fits its small and uncertain gain on unseen speakers.

## 9. Hyperparameters and how they were chosen

All hyperparameters are listed in Tables 10 and 11. Some of them I set once and never touched: the learning rate, batch size, optimiser, loss and mixup strength. The rest I did vary, and this section shows the evidence behind each choice.

|  | A. CNN | B. CNN + transformer | C. SincNet | D. SincNet + att. |
|---|---|---|---|---|
| input | log-mel 128×101 |  | waveform, 16 000 samples |  |
| loss | BCE with logits, positive class weight $n_0/n_1$ |  |  |  |
| optimiser | AdamW, batch size 64 |  |  |  |
| epochs / SWA epochs | 200 / 161–200 |  |  |  |
| learning rate | $10^{-3}$ peak, cosine to $2\cdot10^{-4}$ at epoch 160, then constant |  |  |  |
| warmup epochs | 3 | 5 | 3 | 3 |
| weight decay (AdamW) | $5\cdot10^{-4}$ | $10^{-2}$ | $5\cdot10^{-4}$ | $5\cdot10^{-4}$ |
| gradient clipping | none | 1.0 | 5.0 | 5.0 |
| dropout | 0.35 | 0.1 (encoder), 0.3 (head) | 0.35 | 0.35 |
| mixup | Beta(0.4, 0.4); power domain for A and B |  |  |  |
| training augmentation | tilt/EQ, speed 0.85–1.15, shift ±8 frames, warp 0.9–1.1, 1 freq. mask ≤12 bins, 1 time mask ≤10 frames |  | tilt/EQ, speed 0.88–1.12, shift ±80 ms, 1 freq. mask ≤9%, 1 time mask ≤100 ms |  |
| TTA views | original, shift ±4 frames, speed 0.95/1.05, warp 0.96/1.04 |  | original, shift ±40 ms, speed 0.95/1.05/0.97/1.03 |  |
| test-time BatchNorm | AdaBN: statistics re-estimated on the 3000 test clips |  |  |  |

*Table 10: Hyperparameters of members A–D, trained from scratch.*

|  | fine-tuning of A–D | member F |
|---|---|---|
| start | SWA weights of each fold | random |
| epochs / averaged epochs | 30 / 16–30 | 40 / none |
| optimiser | AdamW, decay as in Table 10 | AdamW, weight decay 0.1 |
| learning rate | $2\cdot10^{-4}$, constant | one cycle, peak $10^{-3}$ |
| domain classifier | 256 units, Adam, $10^{-3}$ | 256 units, AdamW, one cycle |
| mask batch / domain batch | 64 / 16 labelled + 16 test | 64 / 32 labelled + 32 test |
| $\lambda_{\max}$ | 0.5 | 0.5 |
| dropout | as in Table 10 | 0.35 (input), 0.7 (hidden) |
| mixup | Beta(0.4, 0.4) | Beta(0.4, 0.4), on Fisher vectors |
| pseudo-label threshold $\tau$ | 0.85, balanced | 0.85, balanced |
| sound dictionary | — | 64 Gaussians, 3 random starts |
| models averaged | 5 folds | 5 folds × 3 dictionaries |

*Table 11: Hyperparameters of the domain-adversarial fine-tuning and of member F. $\lambda_{\max} = 0.5$ and $\tau = 0.85$ were set once and not searched, because labelled clips cannot show their effect on new speakers. The domain batch of the SincNets is limited by the 4 GB of GPU memory.*

### 9.1 Features, regularisation and training length of the CNN (tries 1–4)

Table 12 compares the four CNN set-ups I tried before mixup and SWA. Stronger regularisation (try 3) raised the local score, not the public one, though it did raise the private one. The best test score on both parts came from try 4, redesigned for new speakers and microphones, and it had the *lowest* local accuracy of the four. Note also how the best epoch moved later as regularisation grew. In hindsight that was a hint that the models wanted longer training.

| try | features | weight decay | SpecAug | patience | best epoch per fold | local acc. | public | private |
|---|---|---|---|---|---|---|---|---|
| 1 | 64 mel, FFT 512 | $10^{-4}$ | — | 10 | median 17 | 0.869$^a$ | **0.757** | 0.750 |
| 2 | 64 mel, FFT 512 | $10^{-4}$ | — | none (300 ep.) | 21 (min. val. loss) | 0.863$^b$ | 0.730 | 0.736 |
| 3 | 64 mel, FFT 512 | $10^{-3}$ | 2+2 masks | 15 | 36, 38, 49, 42, 59 | 0.882$^b$ | 0.744 | 0.780 |
| 4 | 128 mel, FFT 1024 | $5\cdot10^{-4}$ | 1+1 masks | 15 | 64, 57, 52, 46, 50 | 0.846$^c$ | **0.759** | **0.781** |

*Table 12: Spectrogram CNN configurations before mixup and SWA. $^a$OOF on `train.txt`. $^b$`validation.txt` (try 2: last epoch; its best epoch reached 0.880, chosen on `validation.txt` itself). $^c$OOF on all 9000 clips. Local accuracies are not directly comparable across rows, because they are measured on different clips.*

### 9.2 Early stopping vs. best epoch vs. SWA

There are three ways to pick the final weights: early stopping, the single best epoch out of 200, or the SWA average (Table 13). The best-epoch numbers are a little optimistic, since that epoch is chosen on the very clips it is scored on. SWA matches it without choosing anything on held-out clips, which is why I went with SWA.

|  | earlier try, early stopping |  | best single epoch$^*$ |  | SWA (used) |  |
|---|---|---|---|---|---|---|
| member | acc. | log loss | acc. | log loss | acc. | log loss |
| A. CNN | 0.8462 | 0.3522 | 0.8723 | 0.3071 | 0.8630 | 0.3209 |
| B. CNN + transformer | 0.8480 | 0.3467 | 0.8793 | 0.2894 | 0.8870 | 0.2820 |
| C. SincNet | — | — | 0.8991 | 0.2518 | 0.9000 | 0.2681 |
| D. SincNet + attention | — | — | 0.9066 | 0.2408 | 0.9069 | 0.2573 |

*Table 13: Out-of-fold accuracy and log loss on the 9000 labelled clips, with TTA. “Earlier try” is the same architecture trained without mixup and SWA, with early stopping (try 4 CNN, try 5 transformer). $^*$Chosen on the held-out clips themselves, so optimistic.*

### 9.3 Training length and the start of averaging (tries 7b, 10)

Were 200 epochs really needed? Table 14 says yes. In almost every fold the epoch with the lowest validation loss comes late, after epoch 150 for both SincNets. The CNN is the one member where the best epoch clearly beats SWA; for the transformer, SWA wins on every fold.

| member |  | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|---|
| A. CNN (try 8) | best epoch | 133 | 162 | 98 | 130 | 142 |
|  | acc. best epoch | 0.872 | 0.872 | 0.873 | 0.873 | 0.872 |
|  | acc. SWA | 0.872 | 0.862 | 0.861 | 0.858 | 0.863 |
| B. CNN + transformer (try 9) | best epoch | 107 | 81 | 88 | 101 | 112 |
|  | acc. best epoch | 0.876 | 0.877 | 0.867 | 0.886 | 0.890 |
|  | acc. SWA | 0.894 | 0.882 | 0.868 | 0.896 | 0.896 |
| C. SincNet (try 7b) | best epoch | 199 | 194 | 182 | 199 | 182 |
|  | acc. best epoch | 0.913 | 0.896 | 0.893 | 0.903 | 0.892 |
|  | acc. SWA | 0.912 | 0.897 | 0.891 | 0.907 | 0.894 |
| D. SincNet + attention (try 11) | best epoch | 193 | 163 | 188 | 194 | 159 |
|  | acc. best epoch | 0.911 | 0.906 | 0.907 | 0.907 | 0.903 |
|  | acc. SWA | 0.914 | 0.902 | 0.901 | 0.912 | 0.907 |

*Table 14: Per fold: the epoch with the lowest validation-fold loss among the 200, and the held-out accuracy (1800 clips, TTA) of that epoch and of the SWA average.*

Try 10 went the other way: one SincNet, 300 epochs on `train.txt`, no folds. On `validation.txt` it was just as good (0.898). On the test set it got 0.768 against 0.814 public, and 0.735 against 0.815 private.

### 9.4 Weight decay, warmup and gradient clipping

For the CNN I tried three weight decays ($10^{-4}$, $10^{-3}$ and $5\cdot10^{-4}$; Table 12) and kept $5\cdot10^{-4}$ from then on. The transformer gets stronger decay, a warmup and gradient clipping. These are the standard stabilisers for a transformer trained from scratch, and I did not tune them further.

### 9.5 Ensemble weights

In try 5 I swept the transformer's weight in the two-model average from 0 to 1 (Figure 22). Anything between 0.4 and 0.6 was about equally good, so I took 0.5. Later tries searched all combinations on a 0.1 grid (Table 15). I still used equal weights, for two reasons. The grid optimum only lowers the OOF log loss slightly, and it often gives some member a weight of 0, while on the leaderboard every member added with an equal share had raised the score. More fundamentally, OOF clips come from known speakers, so weights fitted on them are tuned to the wrong distribution.

![](docs/figures/weight_sweep.png)

*Figure 22: Try 5: OOF accuracy (left) and log loss (right) of $(1-w)\cdot\text{CNN} + w\cdot\text{transformer}$ on the 9000 labelled clips. Dotted line: the weight used.*

| try | weights | OOF log loss | OOF accuracy | test masked |
|---|---|---|---|---|
| 7b: (try 4 CNN, try 5 transf., C) | equal thirds (used) | 0.2682 | 0.9010 | 63.1% |
|  | grid best (0.1, 0.2, 0.7) | 0.2561 | 0.9163 | 60.9% |
| 8: (A, try 5 transf., C) | equal thirds (used) | 0.2630 | 0.9162 | 62.3% |
|  | grid best (0.2, 0.2, 0.6) | 0.2553 | 0.9229 | 61.0% |
| 9: (A, B, C) | equal thirds (used) | 0.2517 | 0.9202 | 61.6% |
|  | grid best (0.0, 0.5, 0.5) | 0.2410 | 0.9243 | 61.1% |
| 11: (A, B, C, D) | equal quarters (used) | 0.2431 | 0.9314 | 60.6% |
|  | both SincNets only (0, 0, 0.5, 0.5) | 0.2536 | 0.9113 | 57.7% |
|  | D replaces C (1/3, 1/3, 0, 1/3) | 0.2469 | 0.9197 | 61.4% |
|  | grid best (0.0, 0.4, 0.1, 0.5) | 0.2341 | 0.9298 | 60.5% |

*Table 15: Ensemble weights searched on the OOF predictions (0.1 grid, lowest log loss). The “both SincNets only” row was submitted as submission 15 and scored 0.813 (private 0.822), against 0.830 (0.828) for equal quarters.*

### 9.6 Decision threshold

I kept the threshold at 0.5. Out of fold it is nearly optimal anyway: 0.9314, against 0.9333 for the best threshold of 0.53 (Figure 23). I did submit 0.53 once (submission 19). The public score fell from 0.843 to 0.840 and the private one stayed at 0.836. A threshold that would match the labelled class balance (about 0.6) I never submitted at all. AdaBN and DANN reduce the excess of masks without assuming anything about the class balance of the test set, which I found more defensible.

![](docs/figures/threshold_sweep.png)

*Figure 23: Decision threshold of the four-member ensemble (submissions 14 and 16). Left: OOF accuracy on the 9000 labelled clips. Right: share of test clips predicted as masked, without and with AdaBN.*

### 9.7 Member F: classifier, adaptation and weight

How do you judge member F on the test recordings without their labels? My workaround: split the pseudo-labelled clips into two halves and predict each half with a model trained on the labelled clips plus the *other* half. I call the result “test agreement”. (A model would trivially agree with clips it was trained on, hence the split.)

| version of member F | OOF acc. | ensemble OOF | test agreement |
|---|---|---|---|
| SVM, labelled clips only | 0.850 | 0.940 | 0.844 |
| SVM + pseudo-labels (sub. 28) | 0.849 | 0.940 | 0.885 |
| network, labelled clips only | **0.874** | **0.941** | 0.836 |
| network + DANN | 0.864 | 0.940 | 0.852 |
| network + pseudo-labels | 0.873 | **0.941** | 0.897 |
| network + pseudo-labels + DANN (sub. 29, 30) | 0.870 | 0.940 | **0.910** |

*Table 16: Member F: classifier and adaptation. “Ensemble OOF” is the OOF accuracy of A–D with F at half weight. Without F, the ensemble of A–D (submission 24) has an OOF accuracy of 0.934.*

On labelled clips, every version of F improves the ensemble by about the same amount (Table 16). The differences show up on the test recordings, where pseudo-labels and DANN both help, and their effects add up.

**Weight.** As a precaution I first gave F half weight. The OOF accuracy keeps rising up to a weight of about 1 and then flattens (Figure 24). Equal weights (submission 30) scored best: 0.856 against 0.853 (private 0.841 against 0.840).

![](docs/figures/fisher_weight.png)

*Figure 24: Weight of member F next to members A–D (weight 1 each): OOF accuracy and number of test labels that differ from submission 24. Dotted line: the weight used.*

## 10. Results on the validation set

Table 17 and Figure 25 give accuracy, precision, recall and F1 for the *mask* class on the 1000 `validation.txt` clips. Each clip is predicted by the fold model that did not train on it. Tries 1–3 did not save their predictions (their accuracies are in Table 12). AdaBN does not appear here because it only changes test predictions.

| model (validation.txt, 1000 clips) | accuracy | precision | recall | F1 | public | private |
|---|---|---|---|---|---|---|
| CNN, early stopping (try 4) | 0.840 | 0.840 | 0.862 | 0.851 | 0.759 | 0.781 |
| CNN + transformer, early stop. (try 5) | 0.830 | 0.815 | 0.877 | 0.845 | — | — |
| SincNet, single run (try 6)$^*$ | 0.865 | 0.863 | 0.885 | 0.874 | 0.782 | 0.786 |
| SincNet, single, SWA (try 10) | 0.898 | 0.879 | 0.936 | 0.906 | 0.768 | 0.735 |
| A. CNN, SWA (try 8) | 0.852 | 0.851 | 0.873 | 0.862 | — | — |
| B. CNN + transformer, SWA (try 9) | 0.869 | 0.858 | 0.902 | 0.879 | — | — |
| C. SincNet, SWA (try 7b) | 0.899 | 0.885 | 0.930 | 0.907 | 0.814 | 0.815 |
| D. SincNet + attention, SWA (try 11) | 0.895 | 0.894 | 0.909 | 0.901 | 0.813 | 0.812 |
| sub. 5: try 4 CNN + try 5 transformer | 0.854 | 0.841 | 0.892 | 0.866 | 0.770 | 0.780 |
| sub. 6: tries 4 + 5 + try 6 SincNet$^*$ | 0.892 | 0.871 | 0.934 | 0.901 | 0.800 | 0.802 |
| sub. 8: tries 4 + 5 + C | 0.891 | 0.875 | 0.926 | 0.900 | 0.803 | 0.807 |
| sub. 10: A + try 5 + C | 0.901 | 0.891 | 0.926 | 0.908 | 0.813 | 0.817 |
| sub. 11: A + B + C | 0.910 | 0.901 | 0.932 | 0.916 | 0.820 | 0.812 |
| sub. 15: C + D | 0.900 | 0.893 | 0.921 | 0.907 | 0.813 | 0.822 |
| sub. 14 / 16: A + B + C + D | 0.920 | 0.910 | 0.941 | 0.926 | 0.830 / 0.836 | 0.828 / 0.831 |
| D, pseudo-labels (try 17) | 0.912 | 0.894 | 0.945 | 0.919 | 0.818$^\dagger$ | 0.826$^\dagger$ |
| D, pseudo-labels + DANN (try 22) | 0.912 | 0.889 | 0.953 | 0.920 | — | — |
| C, DANN (try 23) | 0.897 | 0.882 | 0.930 | 0.905 | — | — |
| B, pseudo-labels + DANN (try 25) | 0.869 | 0.860 | 0.898 | 0.879 | — | — |
| F, Fisher vectors + SVM (try 29) | 0.831 | 0.839 | 0.841 | 0.840 | — | — |
| F, Fisher vectors + network (try 30) | 0.842 | 0.856 | 0.843 | 0.849 | — | — |
| sub. 17: D with pseudo-labels | 0.924 | 0.911 | 0.949 | 0.929 | 0.843 | 0.836 |
| sub. 21: + DANN for C and D | 0.926 | 0.911 | 0.953 | 0.931 | 0.852 | 0.840 |
| sub. 24: + B adapted | 0.922 | 0.905 | 0.953 | 0.928 | 0.853 | 0.840 |
| sub. 28: + F (SVM), weight ½ | 0.930 | 0.916 | 0.955 | 0.935 | 0.850 | 0.840 |
| sub. 30: + F (network), weight 1 (final) | **0.932** | **0.918** | **0.956** | **0.937** | **0.856** | **0.841** |

*Table 17: Validation-set results, threshold 0.5, with TTA. Precision, recall and F1 refer to the *mask* class. $^*$Try 6 kept the epoch with the lowest `validation.txt` loss, so its scores are optimistic. Try 10 trained on `train.txt` only; all other models are 5-fold, scored on the validation clips each fold held out. $^\dagger$With AdaBN.*

![](docs/figures/validation_metrics.png)

*Figure 25: The scores of Table 17. Single architectures (circles), and ensembles of architectures (diamonds).*

**Observations.** A few things stand out.

- Recall is higher than precision for members A–D and for every ensemble. They say “mask” more readily than “no mask”, and on the test set that bias is much stronger (Figure 2). Member F is the exception, which is part of why it helps.
- The waveform models are the best single models, with F1 of 0.90–0.92. The spectrogram models reach 0.85–0.88.
- Mixup and SWA improved every architecture: F1 went from 0.851 to 0.862 for the CNN, from 0.845 to 0.879 for the transformer and from 0.874 to 0.907 for the SincNet.
- Almost every ensemble beats its best member. The final five-model ensemble is best on all four metrics (F1 0.937), even though F on its own is one of the weakest models.
- The validation set is a poor guide to the test score (Problem 3). Try 10's single SincNet ties the 5-fold SincNet here, and is 4.6 points worse on the public test set and 8.0 on the private one.

## 11. The ensemble

The final detector (submission 30) averages the probabilities of its five members with equal weights and calls a clip masked at 0.5 or above. Each of A–D is itself an average, over 5 fold models (with AdaBN) and 7 TTA views. F averages 15 networks. Table 18 lists them.

| member | adaptation | OOF acc. | log loss | test masked |
|---|---|---|---|---|
| A. residual CNN (try 8) | AdaBN | 0.8630 | 0.3209 | 58.4% |
| B. CNN + transformer (try 25) | pseudo-l. + DANN + AdaBN | 0.8820 | 0.2880 | 55.6% |
| C. SincNet (try 23) | DANN + AdaBN | 0.9010 | 0.2596 | 54.5% |
| D. SincNet + attention (try 22) | pseudo-l. + DANN + AdaBN | 0.9110 | 0.2431 | 56.3% |
| F. Fisher vector network (try 30) | pseudo-l. + DANN | 0.8697 | 0.3249 | 48.5% |
| ensemble, 1/5 each (submission 30) |  | **0.9429** | **0.2384** | 55.2% |

*Table 18: The final ensemble.*

### 11.1 Why averaging helps here

Adding more copies of similar models only averages away the errors they don't share. The shared ones stay. You need members that are wrong on *different* clips, and that is why I combined such different models, and why a weaker but different member can be worth more than a better copy of an existing one. Figure 26a shows this in numbers. Within each family the out-of-fold errors correlate strongly (0.45 for A–B, 0.56 for C–D); across families only 0.19–0.25. F is the most independent of all, at 0.16–0.19 with every other member. One more number I find telling: all five members agree on 68% of the labelled clips but on only 60% of the test clips. On new speakers the ensemble has more to offer.

![](docs/figures/error_correlation.png)
![](docs/figures/member_folds.png)

*Figure 26: The five members of the final ensemble out of fold. (b) The equal-weight ensemble (diamonds) beats its best member on every fold, by 2.2–3.8 points.*

### 11.2 Is every member needed?

Table 19 removes one member at a time, and every four-model subset is worse out of fold. Dropping F hurts most, despite F being one of the weakest members alone. Dropping the CNN hurts least. I kept it anyway, because the last time I dropped the spectrogram models (submission 15, the two SincNets only) the test score fell by 1.7 points.

| ensemble (equal weights) | OOF accuracy | OOF log loss | test labels changed |
|---|---|---|---|
| all five (submission 30, 0.856 / 0.841) | **0.9429** | 0.2384 | — |
| without A. CNN | 0.9410 | **0.2326** | 101 |
| without B. CNN + transformer | 0.9396 | 0.2425 | 115 |
| without C. SincNet | 0.9371 | 0.2436 | 95 |
| without D. SincNet + attention | 0.9370 | 0.2481 | 123 |
| without F. Fisher network (submission 24, 0.853 / 0.840) | 0.9338 | 0.2359 | 161 |

*Table 19: Leave-one-member-out. “Test labels changed” counts the test clips whose label differs from submission 30.*

## 12. What worked and what did not

Figure 27 plots the public and private score of every submission;

![](docs/figures/leaderboard.png)

*Figure 27: Test accuracy of every submission on the public part (about 900 clips, visible during the competition) and on the private part (about 2100 clips, used for the final ranking).*

**What worked.**

- Combining architectures that read the clip differently. The transformer added 1.1 points, the SincNet 3.0 and the attention SincNet another 1.0.
- Mixup with SWA and a long schedule, which ended the overfitting for every architecture.
- Five fold models instead of one model on more data: 0.814 against 0.768 with the same recipe.
- Learning from the test audio. AdaBN, pseudo-labels for D and DANN for C and D took the same four architectures from 0.830 to 0.852.
- A member that works differently. The Fisher-vector network is weaker on its own, yet it lifted the ensemble to 0.856.
- Above all, judging one speaker at a time: 0.856 to 0.902 with tilt removal, votes and links, and 0.911 after averaging ten speaker searches.

**What did not.**

- Training a single model for longer (0.730 public, 0.736 private).
- Trusting the validation score. Try 10 matched the best SincNet there and was far worse on the test set.
- Attention inside the SincNet, as a model on its own (0.813 against 0.814). It only paid off as an extra ensemble member.
- Adapting every member. Pseudo-labels for C and DANN alone for the spectrogram models did not help. (Pseudo-labels for A were dropped because of the public score, but helped on the private part.)
- Moving the decision threshold (submission 19).
- The SVM on Fisher vectors (submission 28); the network that replaced it handled the test recordings better.

### 12.1 The private leaderboard

The project finished **2nd**. The private part of the test set is more than twice the size of the public part, so it is the better judge of each step, and it is reassuring that every large step holds up there. Different architectures: 0.750 to 0.828. Adapting to the test audio: 0.828 to 0.840. The speaker step: 0.841 to 0.898. It also confirms, quite brutally, that one model on more data generalises much worse than five fold models (submission 12 scored 0.735). From submission 16 on, private scores are 0.7–1.5 points below public ones, so the public part just happened to be a bit easier.

Some smaller decisions I took on the public score turn out wrong on the private part. All of them are within the public noise of about ±1.25 points:

- stronger regularisation (submission 3) did help after all, 0.780 against 0.750;
- pseudo-labels for A (submission 25) gave the best private score before the speaker step (0.844), and I had dropped them;
- member F barely moved the private score (0.840 to 0.841);
- the second round of tilt and votes (submission 34) cost 3 of 2100 clips, so my best private score is submission 33's 0.898.

## 13. Conclusion

Without pretrained models or extra data, this project turned into a series of answers to six problems (Table 2). Mixup, SWA and 5 fold models fixed the overfitting. The test recordings differ from the labelled ones in a way that happens to look like a mask; augmentation helped a little with that, and learning from the unlabelled test audio (AdaBN, pseudo-labels, DANN) helped more. Spectrograms, raw waveforms and Fisher vectors make different mistakes, and averaging them beats the best single model by 3.2 points out of fold.

The last step was the big one. Finding consecutive clips and the speakers behind them, and removing each speaker's bias, took the score from 0.856 to 0.911 public, and from 0.841 to 0.898 on the private part that decided the ranking (2nd place on the private leaderboard and 1st place on the public leaderboard). I want to be honest about what that number means, though. That step uses how this particular test set was collected; it does not make the detector itself any better. Given a single clip of an unknown speaker, expect the accuracy of the five-model ensemble, about 0.85-0.86.

If I had to keep one lesson, it would be about evaluation. Out-of-fold scores never revealed the main problem, the bias of new voices. A validation on speakers the models had never heard did, immediately, and any future model should be judged that way.

**Code.** Everything is in the repository <https://github.com/TeodorLepadatu/mask-detector>. Each try is one commented Python script in `scripts/` (`try01_...` to `try32_...`), written with PyTorch, NumPy and scikit-learn. The notebooks I actually ran are in `notebooks/`, the submission files in `submissions/`. To reproduce the final submission, `scripts/README.md` lists what each script needs and writes, and the order to run them in; it takes about 64 hours on a GTX 1650 laptop GPU.
