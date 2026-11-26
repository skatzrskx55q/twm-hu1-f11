# Reproduction guide

1. Follow installation in [README](../README.md). CPU only was tested in the release preparation environment.
2. `python verify_integrity.py` checks the byte-level hashes of distributed source artifacts without ML dependencies.
3. `python run.py check` invokes: `python test_hu1_f11.py` in `research/TWM_HU1_F11`. Exit code is propagated, including failures.
4. `python run.py --keep ../experiment demo` invokes: `python test_hu1_f11.py`. The copied data and output remain in `../experiment`. Consult original README before long runs.
5. Training / extended experiment: `python hu1_f11.py train --seed 821; see README_START_HERE_RU.md for EXAM unlock rules`. Execute in a separate copied tree, preserve originals, and read the historical protocol and unlock rules. Do not tune using the released EXAM labels. Bash commands may require Linux/WSL.

## Metric definitions
Known-mode EXAM F9 339/640, independent 354/640, cross-mask 337/640; all 0/32 H90. Interpret H90/H16 and exact final state versus full trajectory using the native protocol, not as a shared benchmark. NLL is lower-is-better. Read the original source reports for the denominators and negative controls.

## Fresh preparation check
`FAIL (original numerical tolerance; preserved, not waived)`. Raw log is in `../validation/current_check.log`. The current check is not full end-to-end retraining, and `demo` is a documented native entry point, not necessarily newly executed in full during preparation.
