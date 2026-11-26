# Model card — TWM H-U1 F11 — Cross-Mask Attention

## Intended use
Controlled synthetic world-dynamics research, reproduction, ablation and extensions. Not validated for real-world forecasts, production automation, robotics, financial or safety decisions.

## Design
Two residual scorers over 16 candidate masks: cross-mask attention and independent scoring; frozen F9/F10 ancestry.

## Evaluation
Known-mode EXAM F9 339/640, independent 354/640, cross-mask 337/640; all 0/32 H90.

## Known limitations
Original strict 1e-6 replay tolerance was missed in earlier CPU audit (max 1.91e-6); no promotion.

## Data and weights
The four F11 checkpoints and the original F10 archive are included.

The original protocols define split, features and seeds. See the [release validation](../validation/linux-cpu.md).

## Technical entry points
[hu1_f11.py](../research/TWM_HU1_F11/hu1_f11.py) | [checkpoints/](../research/TWM_HU1_F11/checkpoints/) | [results/SUMMARY.json](../research/TWM_HU1_F11/results/SUMMARY.json) | [docs/TECHNICAL_REPORT_RU.md](../research/TWM_HU1_F11/docs/TECHNICAL_REPORT_RU.md) | [upstream_F10.zip](../research/TWM_HU1_F11/upstream_F10.zip)

## Evidence status
Historical status: Negative diagnostic experiment. Fresh selected check: FAIL (original numerical tolerance; preserved, not waived). See `../validation/current_check.log`. Only the documented research environment is evaluated; there is no warranty of generalization.
