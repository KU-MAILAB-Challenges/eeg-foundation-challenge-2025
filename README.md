# EEG Foundation Challenge 2025

<picture>
<source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-standings-2025-mobile.svg">
<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-standings-2025.svg" width="1080" alt="NeurIPS 2025 Competition Track. KU_MAILAB placed in the top 8.1% overall (13 of 160 teams), top 10.6% in reaction time (17 of 160), and top 5.6% in externalizing scores (9 of 160).">
</picture>

We tackled two prediction tasks on the Healthy Brain Network EEG benchmark: trial-level reaction time and participant-level externalizing behavior scores. The dataset contains recordings from over 3,000 participants across six cognitive tasks.

[Official&nbsp;challenge](https://eeg2025.github.io/)&emsp;[Dataset](https://eeg2025.github.io/data/)&emsp;[Codabench](https://www.codabench.org/competitions/9975/)&emsp;[Starter&nbsp;kit](https://github.com/eeg2025/startkit)&emsp;[2026&nbsp;team&nbsp;repository](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026)

## Results

| Overall | Challenge 1 · Reaction time | Challenge 2 · Externalizing |
| :---: | :---: | :---: |
| **Top 8.1%** (13/160) | **Top 10.6%** (17/160) | **Top 5.6%** (9/160) |
| 0.98008 ↓ | 0.94021 ↓ | 0.99717 ↓ |

The [organizers reported 1,183 team and individual entrants across the event](https://eeg2025.github.io/leaderboard/). The table uses the 160 teams with eligible final-phase results.

Top percentages are team rank divided by the number of ranked teams. Team ranks were calculated from the [organizers’ published final-phase leaderboard](https://github.com/eeg2025/eeg2025.github.io/tree/b6e45f3b731e669dec49f30109b91144007b57a2/codabench_results). The ranks count each team once per metric and include eligible entries through 9 November 2025 KST. The published leaderboard lists one C1-selected entry per account, which also defines the C2 comparison.

Scores above are from **EEG_IRJE** (submission **412733**, Suyeon Kwak), KU_MAILAB’s best overall entry. The overall score is 0.3 × C1 + 0.7 × C2, with lower scores ranked higher. [Official prize results](https://eeg2025.github.io/leaderboard/)&emsp;[Team scores](results/scores.tsv)

## Methods in this repository

<picture>
<source media="(max-width: 640px)" srcset="https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025/raw/main/docs/assets/method-overview-mobile.svg">
<img src="docs/assets/method-overview.svg" width="860" alt="2025 retained candidates. C1 combines Tri-EEGNeX and spectral features to predict trial reaction time. C2 uses an EEG encoder with gated residual fusion for participant-level externalizing prediction.">
</picture>

- **C1 · Reaction time.** The recovered Tri-EEGNeX model fuses three differently normalized views of each two-second EEG epoch with spectral features, then regresses reaction time.
- **C2 · Externalizing.** The recovered single-model loader predicts externalizing scores with a NICE-style EEG encoder, auxiliary predictions and gated residual fusion. The final team submission ensembled two separately trained models.

### Source and entry points

| Task | Recovered implementation | Entry point |
| --- | --- | --- |
| **C1 · Reaction time** | Local Tri-EEGNeX candidate. | [Training source](src/c1_tri_spec/)<br>[Configuration](configs/c1_tri_spec_config_snapshot.json)<br>[Run script](scripts/c1_run_all.sh) |
| **C2 · Externalizing** | Recovered single-model inference candidate. The final C2 submission combined models from Suyeon Kwak and Yebin Choi. | [Candidate source](src/submission_candidate/)<br>[CascadedEEG reference](https://github.com/ssurxiv/EEG_Challenge/tree/1444ae0302c3a6133649509c4cd8efe154ffceb8) |

The original epoch-building scripts, exact final C1 model, and C2 ensemble procedure remain unavailable. The repo supports reproducing the recovered C1 workflow once matching input epochs are prepared. The C2 training reference uses EEGNeX, while the recovered inference candidate uses a NICE-style encoder. The C2 GAT batch handling has been corrected and checked on synthetic inputs. See the [C2 audit notes](docs/reproduction.md#c2-candidate-inference) for the historical and current behavior.

## Run the C1 candidate

1. Set up Python 3.11 and install [C1 training requirements](configs/requirements_c1_train.txt). The recovered submission inference also imports `einops` and `torch_geometric`.
2. Obtain the HBN competition data and use the official starter kit to create two-second epochs at 100 Hz, starting 0.5 s after each stimulus. The C1 loader expects `data/data_2s_epoch/R{n}/contrastChangeDetection_ch1.pt` for R1–R11, with `X` of shape `(N, 129, 200)`, response time, and subject.
3. From the repository root, run `bash scripts/c1_run_all.sh c`. The recovered candidate used R5 for selection and local testing; the leaderboard used R12.

[Full&nbsp;reproduction&nbsp;notes](docs/reproduction.md)&emsp;[Third-party&nbsp;sources](docs/third-party.md)

## Organizers and award sponsor

<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/2025-organizers-sponsors.svg" width="1080" alt="Meta sponsored the awards. Selected organizing institutions: Inria, UC San Diego, Donders Institute and Child Mind Institute.">

[Organizing&nbsp;institutions](https://eeg2025.github.io/#organizing-institutions)&emsp;[Award&nbsp;sponsorship](https://eeg2025.github.io/leaderboard/)

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Suyeon&nbsp;Kwak](https://www.linkedin.com/in/suyeon-kwak-79b321368/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)

Cite the [official challenge](https://eeg2025.github.io/) and the HBN EEG source in its [data documentation](https://eeg2025.github.io/data/) when using the benchmark.
