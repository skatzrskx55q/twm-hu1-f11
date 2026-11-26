# Architecture

Two residual scorers over 16 candidate masks: cross-mask attention and independent scoring; frozen F9/F10 ancestry.

```mermaid
flowchart TD
    A["World context and 16 masks"]
    B["Frozen inherited scores"]
    C["Cross-mask or independent residual"]
    D["Mask selection and rollout"]
    A --> B --> C --> D
```

## Data and model state

The four F11 checkpoints and the original F10 archive are included.

## Implementation

[original guide](research/TWM_HU1_F11/README_START_HERE_RU.md) · [archived results](research/TWM_HU1_F11/results/SUMMARY.json) · [Model card](docs/MODEL_CARD.md)

`release.json` identifies the native directory and the exact commands executed by the launcher. The source tree contains the implementation, synthetic data or generators, historical protocols and experiment logs.
