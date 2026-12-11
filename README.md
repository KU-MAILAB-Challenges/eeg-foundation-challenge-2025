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

## Tasks and methods

### C1 · Reaction time

Predict how quickly a participant responds to a contrast change in a visual stimulus. The organizer’s example shows the stimulus changes, button presses and feedback in a Contrast Change Detection trial sequence.

<a href="https://eeg2025.github.io/assets/img/image-2.jpg"><img src="https://eeg2025.github.io/assets/img/image-2.jpg" width="760" alt="Official Contrast Change Detection trial timeline showing left and right contrast increases, participant button presses and feedback."></a>

The Tri-EEGNeX candidate fuses three differently normalized views of each two-second EEG epoch with spectral features for regression. [Official task and figure](https://eeg2025.github.io/data/#task-specific-procedures)

### C2 · Externalizing factor prediction

Use EEG recorded across HBN tasks to estimate one continuous externalizing score per participant. The target comes from the parent-reported Child Behavior Checklist and measures outward-directed behaviors such as impulsivity and rule-breaking. [Official task](https://eeg2025.github.io/#challenge-2-externalizing-factor-prediction-subject-invariant-representation) · [Target definition](https://eeg2025.github.io/data/#psychopathology-dimensions-and-demographics)

```mermaid
flowchart LR
    EEG["HBN-EEG across tasks"] --> Model["EEG regression"]
    Model --> Score["Predicted externalizing score"]
    CBCL["Parent-reported CBCL"] --> Target["Externalizing factor target"]
    Target -. Training label .-> Model
```

The final team submission ensembled two models. This repository provides a single-model candidate that uses a NICE-style EEG encoder and gated residual fusion. [Candidate inference](docs/reproduction.md#c2-candidate-inference)

### Source and entry points

| Task | Recovered implementation | Entry point |
| --- | --- | --- |
| **C1 · Reaction time** | Tri-EEGNeX candidate training workflow | [Training source](src/c1_tri_spec/)<br>[Configuration](configs/c1_tri_spec_config_snapshot.json)<br>[Run script](scripts/c1_run_all.sh) |
| **C2 · Externalizing** | Single-model inference candidate | [Candidate source](src/submission_candidate/)<br>[C2 notes and training reference](docs/reproduction.md#c2-candidate-inference) |

## Run the candidates

The run guide covers C1 training on prepared epochs, C2 inference with its matching checkpoint and local scoring. [Run guide](docs/reproduction.md) · [Official starter kit](https://github.com/eeg2025/startkit) · [Third-party sources](docs/third-party.md)

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Suyeon&nbsp;Kwak](https://www.linkedin.com/in/suyeon-kwak-79b321368/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)

Cite the [official challenge](https://eeg2025.github.io/) and the HBN EEG source in its [data documentation](https://eeg2025.github.io/data/) when using the benchmark.

[2025 workshop program](https://brainbodyfm-workshop.github.io/2025/) · [2026 team repository](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026)
