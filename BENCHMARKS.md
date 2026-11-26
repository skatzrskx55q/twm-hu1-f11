# Benchmarks

These metrics describe the original synthetic evaluation. Exact trajectory scores refer to each native protocol. Consult the source for definitions of endpoints, trajectories, seeds and held-out splits.

| Experiment | Result | Reference |
|---|---:|---|
| Known-mode EXAM | 354/640 independent · 337/640 cross-mask | 339/640 F9 |
| Exact H90 | 0/32 each | 0/32 F9 |

[archived results](research/TWM_HU1_F11/results/SUMMARY.json) · [original guide](research/TWM_HU1_F11/README_START_HERE_RU.md)

## Release validation

The current CPU replay passed. The earlier archived run exceeded the original 1e-6 tolerance. Both results are preserved. See [Linux CPU validation](validation/linux-cpu.md) and [known limitations](LIMITATIONS.md).
