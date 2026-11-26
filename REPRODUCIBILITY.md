# Reproducibility

1. Install the pinned Python dependencies using [QUICKSTART.md](QUICKSTART.md).
2. Verify the source SHA-256 manifest with `python verify_integrity.py`.
3. Run the frozen native check. The historical command is `python test_hu1_f11.py`.
4. Run `python run.py --keep ../twm-hu1-f11-repro demo` to retain outputs and compare them against [archived results](research/TWM_HU1_F11/results/SUMMARY.json). The direct native demo command is `python test_hu1_f11.py`.

## Training or calibration

Train the independent and cross-mask diagnostic arms under the original frozen protocol and EXAM unlock rules.

```bash
python run.py --keep ../twm-hu1-f11-training native -- hu1_f11.py train --seed 821
```

[original guide](research/TWM_HU1_F11/README_START_HERE_RU.md) · [Original release guide](docs/REPRODUCTION.md) · [Release validation](validation/linux-cpu.md)
