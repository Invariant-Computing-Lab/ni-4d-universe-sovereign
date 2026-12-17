# NI 4D Universe Sovereign — V1.0.1

**A Sovereign Four-Dimensional Physical Operator for Autonomous Neural Dynamics**

Emirhan Yıldırım · Invariant Computing Lab · [ORCID 0009-0002-5884-3660](https://orcid.org/0009-0002-5884-3660)

An energy-controlled learned dynamical operator constructed from a finite Weil metric, orthogonal lattice connection and skew nonlinear field law. The autonomous transition is the model itself: a Cayley midpoint solve advances its modal state without clipping or spherical retraction. The experiments fit a 64-mode operator to real hidden trajectories of the frozen OLMoE transformer (not its logits or weights).

## Published preprint

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25344439.svg)](https://doi.org/10.5281/zenodo.25344439)

**Zenodo DOI:** [10.5281/zenodo.25344439](https://doi.org/10.5281/zenodo.25344439). The published preprint corresponds to the [V1.0.1 release commit](https://github.com/Invariant-Computing-Lab/ni-4d-universe-sovereign/commit/bc6f74d6a5290024399be1c5a44e7adf06681903).

## Results and evidence

- V1.2.2: 10/10 experimental gates on A100; V1.3: 9/10 under the expanded eight-model, eight-transition plus four unseen-transition protocol.
- All five Cayley variants preserve finite, bounded energy over 1,000 steps from all 4,096 test states in FP32 and FP64. The canonical FP64 maximum final ratio is 0.125843.
- V43 reduces unseen-depth geometric action by 44.318%. The PCA baseline captures more ambient energy than the canonical chart, and is included alongside flat transport.
- B0-only uses 2,082 trainable scalars versus 131,106 for the complete canonical operator, with comparable in-range modal error and lower depth-OOD error. The W-only and PCA-Cayley controls separate the fixed field law from the general stability mechanism.

Read [the independent preprint](paper/PREPRINT_FULL.md), [PDF](paper/main.pdf), [numerical ledger](paper/NUMERIC_LEDGER.json) and [original receipts](receipts/). All failed gates and stronger short-horizon baselines are retained, not filtered. The paper defines the finite-system scope and the distinction between algebraic stability and trajectory accuracy.

## Build the universe from scratch

Use Python 3.11 in a clean environment. Linux/WSL is recommended for the full model cache and CUDA path. CPU construction needs no model, dataset, Modal account, or network after dependencies are installed.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_release.py
python build_universe_from_scratch.py --dim 256 --out generated/cpu
```

The builder independently evaluates the finite Weil Gram form at both prescribed precisions; creates the lattice and orthogonal links from seeded construction observations; diagonalizes the positive generator; extracts and gauges the nonlinear tensor; performs inviscid and viscous Cayley tests; and saves/reloads a fresh safetensors universe. The output is `PURE_CORE_STATE.safetensors` and `BUILD_RECEIPT.json`. Use a new output directory for each run. The release CPU test used PyTorch 2.10.0+cpu and safetensors 0.7.0; the pinned historical CUDA environment used PyTorch 2.5.1+cu124. The exact serialized bytes of a fresh construction can differ across eigensolvers and platforms. This is a new validated universe, not an impersonation of the original sealed state.

## Reproduce the local controls

```sh
python run_experiments.py local --out reproduction/quick
python run_experiments.py local --full --out reproduction/full
```

The quick path tests the 64-mode implementation, PCA, all eight architectures, gradients, checkpoint serialization and detached-client mocks. The full path additionally runs the normal and stiff synthetic fixtures (16 model trainings, 8,000 optimizer steps, full rollout protocol). It can take substantial CPU time. The original V1.3 source archive is verified and staged to a clean directory so the historical import paths are unchanged. The original fixtures are distinct from the new build output.

## Full-scale universe and independent real-model experiment

Use a CUDA-capable system with substantial FP64 compute, memory and storage; an A100-80GB is the historical GPU. A full 8192-dimensional dense eigensolve is demanding even before the real model capture. CPU construction is also supported but can be slow and memory intensive. In a separate environment, install the CUDA wheel and the pinned model dependencies:

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-real.txt
python build_universe_from_scratch.py --dim 8192 --device cuda --out generated/full
python run_experiments.py real --state generated/full/PURE_CORE_STATE.safetensors --cache hf_cache --download --device cuda --out reproduction/real
```

`--download` retrieves the pinned model and dataset revisions (model shards total approximately 27.7 GB); omit it when the matching Hugging Face cache already exists. The capture runs the frozen model through the pre-hook of layer 14; the training split alone fits the chart, connection, PCA and scaling. Real data capture and training use the historical experiment implementation. The independent runner records progress, checkpoints, and its own final receipt, and exits nonzero if a scientific gate fails. There is no automatic cloud deployment or account charge. If the original sealed state is available, substitute its path for `generated/full/PURE_CORE_STATE.safetensors` to use exact historical bytes. The fresh-state and historical-seal paths are explicitly distinguished.

Full-scale rebuild and the new standalone real-model runner have not been exercised on a GPU during release preparation; the historical A100 receipts and original replay code provide the production evidence. The fresh 256 build, release quick controls, and numerical ledger have been exercised locally. Historical source launchers in `experiments/` and `provenance/` are preserved for audit, not recommended as portable installation entry points (their original Modal environment is account-specific).

## Historical evidence versus fresh reproduction

`provenance/` preserves the exact V1.2.2 and V1.3 source ZIPs. `receipts/` preserves their real A100 JSONs, original local tests, and separate release validation results. The full historical sealed 538,379,104-byte state and the eight remote learned checkpoints are not included here. Their paths and hashes are recorded in [the remote artifact ledger](provenance/HISTORICAL_REMOTE_ARTIFACTS.json). The original state hash is `b5c347e4f814077918f5c65467327fbd5e755c55b1adafc4a058474f5c692e65`. Model weights and dataset texts are not redistributed. The model shard IDs in the historical receipts are cache IDs and sizes, not a fresh byte-by-byte hash of every shard. Fresh reconstruction uses the actual source, not the receipts as a computational oracle.

## Audit the paper and the release

`python verify_release.py` checks every manifest-listed file, immutable source and fixture hashes, original archives, fresh-build evidence, and regenerates the numerical manuscript ledger. The manifest excludes itself (self-hashing is not defined). For manuscript regeneration, install Pandoc with citeproc and a LaTeX distribution with latexmk:

```sh
python paper/generate_paper.py --check
python paper/render_paper.py --check
cd paper
latexmk -pdf main.tex
```

`main.tex` includes the rendered bibliography and can be compiled independently. `references.bib` is provided as the bibliographic source. The arXiv source archive contains the compiled-source inputs. The preprint is published on Zenodo at https://doi.org/10.5281/zenodo.25344439. No arXiv identifier is recorded.

## License and citation

Code: Apache-2.0 (see LICENSE). Manuscript and original tables: CC BY 4.0 (see LICENSE-PAPER.txt). External model and dataset assets retain their own licenses. Cite using `CITATION.cff`; Official repository: https://github.com/Invariant-Computing-Lab/ni-4d-universe-sovereign. V1.0.1 revision base commit: `7739846ee867f6b05c59cb8fe39088d3d284056c`. The preprint is published on Zenodo at https://doi.org/10.5281/zenodo.25344439. OSF deposit status is unchanged.

## V1.0.1 verification

Editorial and metadata revision only; no new GPU experiment. See `receipts/V1_0_1_CPU_BUILD_RECEIPT.json` and `fixtures/V1_0_1_CPU_STATE.safetensors` for the fresh 256-dimensional CPU build. Its distinct bytes are not the historical 8192-dimensional seal. The repository commit recorded above is the verified upstream base, not a self-referential release commit.
