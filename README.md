# EEG Foundation Challenge 2025

<picture>
<source media="(max-width: 640px)" srcset="assets/challenge-hero-mobile.webp">
<img src="assets/challenge-hero.webp" width="1080" alt="NeurIPS 2025 Competition Track. KU_MAILAB placed 13th of 160 ranked teams (top 8.1% overall) and 9th in externalizing prediction. The event recorded 1,183 entrants and over 8,000 submissions. Healthy Brain Network EEG covers more than 3,000 participants.">
</picture>

The **NeurIPS 2025 Competition Track** event drew **1,183 team and individual entrants** and **more than 8,000 submissions**. KU_MAILAB competed in both Healthy Brain Network EEG tasks, predicting reaction time and externalizing scores. [Official challenge](https://eeg2025.github.io/) · [Organizer report](https://eeg2025.github.io/leaderboard/)

<picture>
<source media="(max-width: 640px)" srcset="assets/challenge-partners-mobile.webp">
<img src="assets/challenge-partners.webp" width="1080" alt="Award sponsor: Meta. Selected organizing institutions: Inria, UC San Diego, Radboud University and Child Mind Institute.">
</picture>

[Organizing institutions and sponsorship](https://eeg2025.github.io/#sponsors)

## Results

| Overall | Challenge 1 · Reaction time | Challenge 2 · Externalizing |
| :---: | :---: | :---: |
| **Top 8.1%** (13/160) | **Top 10.6%** (17/160) | **Top 5.6%** (9/160) |
| 0.98008 ↓ | 0.94021 ↓ | 0.99717 ↓ |

Scores are from KU_MAILAB’s best overall submission (**412733**). Overall score is 0.3 × C1 + 0.7 × C2. Team rankings use the 160 eligible teams through 9 November 2025 KST. The export selects one C1 entry per account for both task comparisons. [Team scores](results/scores.tsv) · [Ranking procedure](docs/reproduction.md#leaderboard-calculation) · [Official prize results](https://eeg2025.github.io/leaderboard/)

## Dataset and competition tasks

The **Healthy Brain Network EEG (HBN-EEG)** dataset covers more than 3,000 participants across six recording tasks. The active/passive distinction describes what participants did while EEG was recorded. [Dataset guide](https://neuromechanist.github.io/data/hbn/) · [Task demonstration](https://youtu.be/tOW2Vu2zHoU)

| HBN-EEG recordings | Participant activity | Tasks |
| --- | --- | --- |
| **Passive** | Watch or rest without a response | Resting State, Surround Suppression, Movie Watching |
| **Active** | Respond with a mouse click | Contrast Change Detection, Sequence Learning, Symbol Search |

<details>
<summary>Passive recording example · Resting State</summary>

<a href="https://eeg2025.github.io/data/#task-specific-procedures"><img src="https://eeg2025.github.io/assets/img/image.png" width="760" alt="HBN-EEG resting-state recording timeline with alternating eyes-open and eyes-closed periods."></a>

Eyes-open and eyes-closed periods are cued during EEG recording. [HBN-EEG paper, Figure 4](https://www.biorxiv.org/content/10.1101/2024.10.03.615261v2.full.pdf#page=5)

</details>

### C1 · Predict reaction time from a visual trial

In **Contrast Change Detection (CCD)**, the participant responds as soon as one of two overlapping patterns increases in contrast. The model predicts the time from that contrast change to the response, **one value per trial**, from the EEG. [Official C1 task](https://eeg2025.github.io/#challenge-1-cross-task-transfer-learning)

<a href="https://eeg2025.github.io/assets/img/image-2.jpg"><img src="https://eeg2025.github.io/assets/img/image-2.jpg" width="760" alt="Contrast Change Detection trial timeline showing the stimulus contrast increase, the participant's mouse response and the feedback."></a>

CCD trial timeline from [HBN-EEG, Figure 6](https://www.biorxiv.org/content/10.1101/2024.10.03.615261v2.full.pdf#page=7), as shown in the [competition data guide](https://eeg2025.github.io/data/#task-specific-procedures).

### C2 · Predict an externalizing score from EEG

The prediction target is **one continuous score per participant**. It summarizes outward-directed behaviors such as impulsivity and is derived from the parent-reported Child Behavior Checklist (CBCL). The model estimates this questionnaire-derived score using EEG. [Official C2 task](https://eeg2025.github.io/#challenge-2-externalizing-factor-prediction-subject-invariant-representation) · [CBCL target definition](https://eeg2025.github.io/data/#psychopathology-dimensions-and-demographics)

Both challenges were scored with [normalized RMSE](https://eeg2025.github.io/rules/#evaluation-criteria).

## Team methods and code

### C1 · Tri-EEGNeX

The candidate combines three normalized views of each EEG epoch with spectral features to predict reaction time. [Training code](src/c1_tri_spec/) · [Run guide](docs/reproduction.md#c1-training)

### C2 · Externalizing factor prediction

The submitted system combined two models. This repository provides one inference candidate with a NICE-style EEG encoder and gated residual fusion. [Candidate code](src/submission_candidate/submission.py) · [Run guide](docs/reproduction.md#c2-candidate-inference)

## Run the candidates

The run guide covers C1 training on prepared epochs, C2 inference with its matching checkpoint and local scoring. [Run guide](docs/reproduction.md) · [Official starter kit](https://github.com/eeg2025/startkit) · [Third-party sources](docs/third-party.md)

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Suyeon&nbsp;Kwak](https://www.linkedin.com/in/suyeon-kwak-79b321368/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)

## References

- **Challenge.** [Aristimunha et al., EEG Foundation Challenge proposal](https://arxiv.org/abs/2506.19141) · [Final competition tasks](https://eeg2025.github.io/#competition-tasks) · [Starter kit](https://github.com/eeg2025/startkit)
- **Dataset.** [Shirazi et al., HBN-EEG data paper](https://doi.org/10.1101/2024.10.03.615261) · [HBN-EEG dataset and experiments](https://neuromechanist.github.io/data/hbn/) · [Competition data guide](https://eeg2025.github.io/data/) · [Original Healthy Brain Network study](https://doi.org/10.1038/sdata.2017.181)
- **Implementation.** [EEGNeX](https://braindecode.org/2.0/generated/braindecode.models.EEGNeX.html) · [Code sources and C2 training reference](docs/third-party.md)

[2025 workshop program](https://brainbodyfm-workshop.github.io/2025/) · [2026 team repository](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026)
