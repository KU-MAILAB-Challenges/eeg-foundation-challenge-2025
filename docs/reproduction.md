# Running the 2025 candidates

## C1 training

Install [C1 training dependencies](../configs/requirements_c1_train.txt) in Python 3.11. Use the [official starter kit](https://github.com/eeg2025/startkit) and [HBN data](https://eeg2025.github.io/data/) to prepare 100 Hz, two-second EEG windows starting 0.5 seconds after each stimulus. Provide `X` (shape `N × 129 × 200`), reaction times and subject IDs in `R{n}/contrastChangeDetection_ch1.pt` under the epoch directory. The candidate uses R1–R11, with R5 for local selection.

From the repository root, run the spectral-capacity sweep.

```bash
export PRECOMP_DIR=/absolute/path/to/precomputed-epochs
GPU=0 bash scripts/c1_run_all.sh c
```

## C2 candidate inference

The [candidate loader](../src/submission_candidate/submission.py) predicts the HBN externalizing factor. Install [scoring dependencies](../configs/requirements_local_scoring.txt) in a separate Python environment. Place the matching `CH2_251027201612.pt` checkpoint in the repository root or alongside the loader. Load `Submission(100, device).get_model_challenge_2()` with `device` set to the desired PyTorch device, and pass a batch of 129-channel, 200-sample windows.

The [training reference](https://github.com/ssurxiv/EEG_Challenge/tree/1444ae0302c3a6133649509c4cd8efe154ffceb8) documents CascadedEEG with an EEGNeX encoder. The available candidate uses a NICE-style encoder. The [historical notes](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025/blob/8d22441d13d008daa0b90fa092a104f23d53a2d3/docs/reproduction.md#c2-candidate-inference) record the batch handling check and the distinction from the submitted ensemble.

## Local scoring

For C2, the starter kit scores predictions on two-second CCD crops against the participant’s externalizing factor. [Starter-kit implementation](https://github.com/eeg2025/startkit/blob/f5c2f3fbccf5889bad904ecf145c12ca9c6c58c9/local_scoring.py#L229)

Use Python 3.11 or newer and a submission ZIP you trust. The scorer executes the ZIP’s Python code and loads its checkpoints.

```bash
python -m pip install -r configs/requirements_local_scoring.txt
python scripts/local_scoring.py --submission-zip /path/to/submission.zip \
  --data-dir /path/to/hbn_r5_bdf --output-dir ./local-scoring \
  --trust-submission-code --fast-dev-run
```

The fast run checks one participant and skips scoring. Omit `--fast-dev-run` to calculate local scores.

## Leaderboard calculation

Download `leaderboard_phase_16262.json` from the [organizer export](https://github.com/eeg2025/eeg2025.github.io/tree/b6e45f3b731e669dec49f30109b91144007b57a2/codabench_results) and run:

```bash
python results/compute_ranks.py /path/to/leaderboard_phase_16262.json
```

The team comparison uses eligible entries through 9 November 2025 KST, grouping by team and choosing the best score for each reported metric. The export retains one C1-selected row per account. The [official prize results](https://eeg2025.github.io/leaderboard/) list C1 and C2 separately.
