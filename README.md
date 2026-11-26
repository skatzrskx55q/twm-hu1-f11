# TWM H-U1 F11 — Cross-Mask Attention

[Русский](README_RU.md) · [Model card](MODEL_CARD.md) · [Releases](https://github.com/skatzrskx55q/twm-hu1-f11/releases/tag/v0.1.0-research)

> Research prerelease · 0.1.0-research · **Negative diagnostic experiment**

## Overview

Two residual scorers over 16 candidate masks: cross-mask attention and independent scoring; frozen F9/F10 ancestry.

This release studies action-conditioned transitions in structured synthetic worlds. It predicts changes to the represented world state from the evidence specified by the native protocol. It can be used for controlled ablations and replication of transition or rollout experiments.

## Architecture

```mermaid
flowchart TD
    A["World context and 16 masks"]
    B["Frozen inherited scores"]
    C["Cross-mask or independent residual"]
    D["Mask selection and rollout"]
    A --> B --> C --> D
```

Full implementation and data flow are linked in [ARCHITECTURE.md](ARCHITECTURE.md).

## Historical benchmarks

Results come from the archived synthetic protocol. The [full benchmark record](BENCHMARKS.md) links the underlying artifacts.

| Experiment | Result | Reference |
|---|---:|---|
| Known-mode EXAM | 354/640 independent · 337/640 cross-mask | 339/640 F9 |
| Exact H90 | 0/32 each | 0/32 F9 |

## Quick start

Linux x86-64 CPU, Python 3.13, and at least 1 GiB working space plus dependency space. [Installation and ZIP instructions](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-hu1-f11.git
cd twm-hu1-f11
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-hu1-f11-demo demo
```

Runs the native verification script. Its strict replay assertion can fail on CPU, as recorded in the archived and fresh checks.

## Training and reproduction

Train the independent and cross-mask diagnostic arms under the original frozen protocol and EXAM unlock rules.

```bash
python run.py --keep ../twm-hu1-f11-training native -- hu1_f11.py train --seed 821
```

[Original guide](research/TWM_HU1_F11/README_START_HERE_RU.md) · [Reproduction guide](docs/REPRODUCTION.md)

## Data and repository layout

The four F11 checkpoints and the original F10 archive are included.

Archived data, source, checkpoints and metrics are inside `research/`. The root launcher copies the native tree before execution. `research_manifest.json` lists original SHA-256 hashes and `validation/` contains archived and release-time checks.

## Validation and limitations

`check` **PASS** · `demo` **PASS**. The current CPU replay passed. The earlier archived run exceeded the original 1e-6 tolerance. Both results are preserved. [Logs and environment](validation/linux-cpu.md).

Original strict 1e-6 replay tolerance was missed in earlier CPU audit (max 1.91e-6); no promotion.

## TWM Research Series

[twm-orion-f18](https://github.com/skatzrskx55q/twm-orion-f18) · [twm-orion-nc3](https://github.com/skatzrskx55q/twm-orion-nc3) · [Series index](SERIES.md)

## License and citation

TWM-owned material uses [MIT](LICENSE). [Licensing and attribution](LICENSE_NOTICE.md) records source notices. Cite the research release with [CITATION.cff](CITATION.cff) and identify the archived benchmark and seed used.
