# EEG Foundation Challenge 2025

<a href="https://eeg2025.github.io/"><img src="assets/neurips-2025.svg" width="1000" alt="KU_MAILAB in the NeurIPS 2025 EEG Foundation Challenge: 13th overall, 17th in Challenge 1, and 9th in Challenge 2 based on the organizer snapshot."></a>

Our team tackled two EEG prediction tasks on the Healthy Brain Network benchmark: reaction time per trial and externalizing scores per participant.

[Official challenge](https://eeg2025.github.io/) · [Dataset](https://eeg2025.github.io/data/) · [Codabench](https://www.codabench.org/competitions/9975/) · [Starter kit](https://github.com/eeg2025/startkit) · [2026 team repository](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026)

## Results

| Overall | Challenge 1 · Reaction time | Challenge 2 · Externalizing |
| :---: | :---: | :---: |
| **13 / 160 teams** | **17 / 160 teams** | **9 / 160 teams** |
| 0.98008 ↓ | 0.94021 ↓ | 0.99717 ↓ |

These are team ranks calculated from the [organizer’s final snapshot](https://github.com/eeg2025/eeg2025.github.io/tree/b6e45f3b731e669dec49f30109b91144007b57a2/codabench_results) for our best overall entry, **EEG_IRJE** (submission **412733**, Suyeon Kwak). Overall score = 0.3 × C1 + 0.7 × C2. The deduplicated ranking retains eligible results through 9 November 2025 KST, including the team-confirmed extension. The snapshot uses one C1-selected entry per participant, which also defines the C2 comparison. Official prize placements are listed separately. [Prize results](https://eeg2025.github.io/leaderboard/) · [Team score table](results/scores.tsv)

[Organizing institutions](https://eeg2025.github.io/organizers/) · [Meta, challenge sponsor](https://eeg2025.github.io/#sponsors)

## Repository contents

| Task | Recovered implementation | Entry point |
| --- | --- | --- |
| **C1 · Reaction time** | Local Tri-EEGNeX candidate. Three normalization branches and spectral features. | [Training source](src/c1_tri_spec/) · [Configuration](configs/c1_tri_spec_config_snapshot.json) · [Run script](scripts/c1_run_all.sh) |
| **C2 · Externalizing** | Recovered single-model candidate with an EEG encoder, auxiliary predictions and gated residual fusion. The final team C2 combined models from Suyeon Kwak and Yebin Choi. | [Candidate source](src/submission_candidate/) · [CascadedEEG reference](https://github.com/ssurxiv/EEG_Challenge/tree/1444ae0302c3a6133649509c4cd8efe154ffceb8) |

The original epoch-building scripts, exact final C1 model, and C2 ensemble procedure remain unavailable. The repo supports reproducing the recovered C1 workflow once matching input epochs are prepared. The C2 training reference uses EEGNeX, while the recovered inference candidate uses a NICE-style encoder. The C2 GAT batch handling has been corrected and checked on synthetic inputs. See the [C2 audit notes](docs/reproduction.md#c2-candidate-inference) for the historical and current behavior.

## Run the C1 candidate

1. Set up Python 3.11 and install [C1 training requirements](configs/requirements_c1_train.txt). The recovered submission inference also imports `einops` and `torch_geometric`.
2. Obtain the HBN competition data and use the official starter kit to create two-second epochs at 100 Hz, starting 0.5 s after each stimulus. The C1 loader expects `data/data_2s_epoch/R{n}/contrastChangeDetection_ch1.pt` for R1–R11, with `X` of shape `(N, 129, 200)`, response time, and subject.
3. From the repository root, run `bash scripts/c1_run_all.sh c`. The recovered candidate used R5 for selection and local testing; the leaderboard used R12.

[Full reproduction notes](docs/reproduction.md) · [Third-party sources](docs/third-party.md)

## Team

**Jun-Mo Kim · WooHyuk Choi · Suyeon Kwak · Yebin Choi · Chang-Min Lee**

Cite the [official challenge](https://eeg2025.github.io/) and the HBN EEG source in its [data documentation](https://eeg2025.github.io/data/) when using the benchmark.
