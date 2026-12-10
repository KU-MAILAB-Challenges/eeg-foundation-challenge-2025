# Candidate reproduction

The scripts are from the recovered local C1 candidate. Python and Bash syntax were checked in the review copy. No training or final Codabench replay was run during this cleanup.

From the repository root, run `GPU=0 bash scripts/c1_run_all.sh c` after creating the precomputed epochs described in the README. If the epochs live elsewhere, set `PRECOMP_DIR` to an absolute path. The Stage C configuration and candidate selection scores are in `configs/` and `results/`. The recovered Stage C script had two unclosed quotes and an unset Stage E log variable, corrected in this copy.

## C2 candidate inference

`src/submission_candidate/submission.py` contains a single-model C2 candidate alongside the C1 loader. The C2 loader expects the original candidate checkpoint `CH2_251027201612.pt` and EEG windows shaped `B × 129 × 200`. For candidate inference, install the dedicated scoring dependencies described below. An empty `python_packages/` directory was part of the local ZIP; it is optional in this checkout.

**Batch handling correction.** In the [archived loader](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025/blob/406dca962cde9f499c40a30e2c6fdae51ea1b991/src/submission_candidate/submission.py), the GAT flattened all windows together and supplied electrode edges only for the first window. The cleaned loader applies the electrode graph to each window independently. A CPU test with synthetic EEG and identical initialized weights matched the archived single-window output and matched the cleaned single-window output across batch positions. Parameter keys and shapes still load strictly. This check used synthetic weights; accuracy with the historical checkpoint has yet to be measured.

**Training and submitted system.** The candidate uses a NICE-style encoder with `d_eeg=64`, `h_factor=128` and `h_ext=128`. The [pinned training reference](https://github.com/ssurxiv/EEG_Challenge/tree/1444ae0302c3a6133649509c4cd8efe154ffceb8) uses EEGNeX with widths of 32 and applies robust z-scoring and latent layer normalization. The recovered inference candidate skips those normalization calls on its active path. The original NICE training settings remain unverified, so the patch preserves that behavior. The final Codabench 412733 submission combined two models; its exact ensemble and weights are separate from this candidate.

## Local scoring

Use Python 3.11 or newer in a separate environment. Install the compatible EEGDash and Braindecode versions from [`configs/requirements_local_scoring.txt`](../configs/requirements_local_scoring.txt).

```bash
python -m pip install -r configs/requirements_local_scoring.txt
python scripts/local_scoring.py --submission-zip /path/to/submission.zip \
  --data-dir /path/to/hbn_r5_bdf --output-dir ./local-scoring \
  --trust-submission-code --fast-dev-run
```

The scorer executes `submission.py` and loads its checkpoints. Use a ZIP you built or obtained from a trusted source. The smoke run uses one participant and skips score calculation. Remove `--fast-dev-run` to calculate local scores for the available data.

## Leaderboard calculation

For leaderboard ranking, the organizer JSON is the primary input. The raw snapshots are excluded. See the README for the cutoff and ranking rule.

Download the linked organizer JSON and run `python results/compute_ranks.py /path/to/leaderboard_phase_16262.json` to regenerate the rank output.
