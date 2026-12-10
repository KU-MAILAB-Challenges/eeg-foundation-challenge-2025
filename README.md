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

Meta sponsored the awards. The competition’s organizers included Inria, UC San Diego, Radboud University and Child Mind Institute. [Organizing institutions and sponsorship](https://eeg2025.github.io/#sponsors)

## Results

| Overall | Challenge 1 · Reaction time | Challenge 2 · Externalizing |
| :---: | :---: | :---: |
| **Top 8.1%** (13/160) | **Top 10.6%** (17/160) | **Top 5.6%** (9/160) |
| 0.98008 ↓ | 0.94021 ↓ | 0.99717 ↓ |

The table shows KU_MAILAB’s best overall submission (**412733**). The overall score is 0.3 × C1 + 0.7 × C2. Lower scores rank higher. [Team submission scores](results/scores.tsv)

Team ranks and percentages are calculated from the published final-phase export. They count each of the 160 eligible teams once per metric through 9 November 2025 KST. The export reports one C1-selected submission per account, which also defines the C2 comparison. The organizers awarded C1 and C2 separately. [Final-phase leaderboard export](https://github.com/eeg2025/eeg2025.github.io/tree/b6e45f3b731e669dec49f30109b91144007b57a2/codabench_results) · [Official prize results](https://eeg2025.github.io/leaderboard/)

## Tasks and methods

### C1 · Reaction time

Predict how quickly a participant responds to a contrast change in a visual stimulus. The organizer’s example shows the stimulus changes, button presses and feedback in a Contrast Change Detection trial sequence.

<a href="https://eeg2025.github.io/assets/img/image-2.jpg"><img src="https://eeg2025.github.io/assets/img/image-2.jpg" width="760" alt="Official Contrast Change Detection trial timeline showing left and right contrast increases, participant button presses and feedback."></a>

The Tri-EEGNeX candidate fuses three differently normalized views of each two-second EEG epoch with spectral features for regression. [Official task and figure](https://eeg2025.github.io/data/#task-specific-procedures)

### C2 · Externalizing

Predict a participant-level externalizing score derived from the Child Behavior Checklist using EEG. The available inference candidate uses a NICE-style EEG encoder with gated residual fusion. The final team submission used a two-model ensemble. [Official target description](https://eeg2025.github.io/data/#psychopathology-dimensions-and-demographics)

### Source and entry points

| Task | Recovered implementation | Entry point |
| --- | --- | --- |
| **C1 · Reaction time** | Tri-EEGNeX candidate training workflow | [Training source](src/c1_tri_spec/)<br>[Configuration](configs/c1_tri_spec_config_snapshot.json)<br>[Run script](scripts/c1_run_all.sh) |
| **C2 · Externalizing** | Single-model inference candidate | [Candidate source](src/submission_candidate/)<br>[C2 notes and training reference](docs/reproduction.md#c2-candidate-inference) |

The original epoch-building scripts, exact final C1 model, and C2 ensemble procedure remain unavailable. The repo supports reproducing the recovered C1 workflow once matching input epochs are prepared. The C2 training reference uses EEGNeX, while the recovered inference candidate uses a NICE-style encoder. The C2 GAT batch handling has been corrected and checked on synthetic inputs. See the [C2 audit notes](docs/reproduction.md#c2-candidate-inference) for the historical and current behavior.

## Run the C1 candidate

1. Set up Python 3.11 and install [C1 training requirements](configs/requirements_c1_train.txt). The recovered submission inference also imports `einops` and `torch_geometric`.
2. Obtain the [HBN competition data](https://eeg2025.github.io/data/) and use the [official starter kit](https://github.com/eeg2025/startkit) to create two-second epochs at 100 Hz, starting 0.5 s after each stimulus. The C1 loader expects `data/data_2s_epoch/R{n}/contrastChangeDetection_ch1.pt` for R1–R11, with `X` of shape `(N, 129, 200)`, response time, and subject.
3. From the repository root, run `bash scripts/c1_run_all.sh c`. The recovered candidate used R5 for selection and local testing; the leaderboard used R12.

[Full&nbsp;reproduction&nbsp;notes](docs/reproduction.md)&emsp;[Third-party&nbsp;sources](docs/third-party.md)

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Suyeon&nbsp;Kwak](https://www.linkedin.com/in/suyeon-kwak-79b321368/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)

Cite the [official challenge](https://eeg2025.github.io/) and the HBN EEG source in its [data documentation](https://eeg2025.github.io/data/) when using the benchmark.

[2025 workshop program](https://brainbodyfm-workshop.github.io/2025/) · [2026 team repository](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026)
