# KU_MAILAB · NeurIPS 2025 EEG Foundation Challenge

Two EEG prediction tasks on the Healthy Brain Network (HBN) dataset. This repository documents KU_MAILAB’s competition results, the C1 candidate implementation and what can be recovered about the final submission.

[Challenge](https://eeg2025.github.io/) · [Data](https://eeg2025.github.io/data/) · [Codabench](https://www.codabench.org/competitions/9975/) · [Starter kit](https://github.com/eeg2025/startkit) · [2026 challenge](https://neural-interfaces26.github.io/) · [2026 private team entry](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026)

## Results

| Evaluation | Target | Score ↓ | Team rank |
| --- | --- | ---: | ---: |
| Overall | 0.3 × C1 + 0.7 × C2 | **0.98008** | **13 / 160** |
| Challenge 1 | Trial-level response time from EEG | 0.94021 | 17 / 160 |
| Challenge 2 | Participant-level externalizing score from EEG | 0.99717 | 9 / 160 |

The table uses KU_MAILAB’s best overall entry, **EEG_IRJE** (Codabench submission **412733**, submitted by Suyeon Kwak). The ranks are team calculations from the [organizers’ final data](https://github.com/eeg2025/eeg2025.github.io/tree/b6e45f3b731e669dec49f30109b91144007b57a2/codabench_results). We retain submissions through 9 November 2025 KST, including the team-confirmed extension window, deduplicate teams per metric, and count strictly better scores. The snapshot retains one C1-selected result per participant, which also bounds the C2 comparison. The [official awards](https://eeg2025.github.io/leaderboard/) covered the top 10 teams in C1, the top 3 in C2, and a separate diversity prize. KU_MAILAB received no prize.

## Methods and available code

| Component | What is available |
| --- | --- |
| C1 · response time | The local **Tri-EEGNeX + spectral features** candidate uses three normalization branches and a spectral encoder. Training code and settings are available. Which C1 model was in submission 412733 is unconfirmed. |
| C2 · externalizing score | The recovered candidate uses an EEG encoder, auxiliary predictions and gated residual fusion. Suyeon Kwak’s [CascadedEEG training reference at 1444ae0](https://github.com/ssurxiv/EEG_Challenge/tree/1444ae0302c3a6133649509c4cd8efe154ffceb8) defaults to EEGNeX. The candidate used a NICE-style encoder. The team reports combining Suyeon Kwak’s and Yebin Choi’s models for final C2. Yebin’s training code and the ensemble procedure are unavailable. |

## Reproduction and limitations

The candidate code and configurations are prepared for the private team import.

**Data and weights are excluded.** Obtain HBN EEG from the official source and retrain using the code and settings. The available material supports work on the local C1 candidate. The full final submission, the original epoch-building scripts and the exact C2 ensemble are unavailable.

1. Set up Python 3.11 and install `configs/requirements_c1_train.txt`. Candidate inference also imports `einops` and `torch_geometric`.
2. Follow the official starter kit to prepare two-second epochs at 100 Hz (0.5–2.5 s after the stimulus). The C1 loader expects `data/data_2s_epoch/R{n}/contrastChangeDetection_ch1.pt` for R1–R11 with `X` of shape `(N, 129, 200)`, response time and subject. The original preprocessing script is unavailable.
3. Run `bash scripts/c1_run_all.sh c` from the repository root, or follow the candidate and scoring notes. R5 was used in candidate selection and local testing. The leaderboard used R12.

## Team

Suyeon Kwak · Jun-Mo Kim · WooHyuk Choi · Yebin Choi · Chang-Min Lee

See the team score table for competition account names.

## Citation

For the event and dataset, cite the [official challenge](https://eeg2025.github.io/) and the HBN EEG source linked in its [data documentation](https://eeg2025.github.io/data/). Cite this repository for the candidate implementation once a release version is available. See third-party sources.

