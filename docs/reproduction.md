# Candidate reproduction

The scripts are from the recovered local C1 candidate. Python and Bash syntax were checked in the review copy. No training or final Codabench replay was run during this cleanup.

From the repository root, run `GPU=0 bash scripts/c1_run_all.sh c` after creating the precomputed epochs described in the README. If the epochs live elsewhere, set `PRECOMP_DIR` to an absolute path. The Stage C configuration and candidate selection scores are in `configs/` and `results/`. The recovered Stage C script had two unclosed quotes and an unset Stage E log variable, corrected in this copy.

The recovered submission entry point, `src/submission_candidate/submission.py`, expects `tri_spec_c1.pt` and one C2 checkpoint. Its C2 implementation uses a NICE-style encoder with `d_eeg=64`, `h_factor=128` and `h_ext=128`. Suyeon Kwak’s pinned reference uses EEGNeX and smaller widths by default. It supplies an example CascadedEEG training routine for R1–R3 (R4 validation, R5 local test). Exact training of the recovered C2 checkpoint, the second C2 model and their final combination remain unavailable. Candidate local scoring is documented by `python scripts/local_scoring.py --help`.

For leaderboard ranking, the organizer JSON is the primary input. The raw snapshots are excluded. See the README for the cutoff and ranking rule.

Download the linked organizer JSON and run `python results/compute_ranks.py /path/to/leaderboard_phase_16262.json` to regenerate the rank output.
