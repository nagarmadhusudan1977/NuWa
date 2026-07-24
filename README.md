# NuWa Reproduction

Modular, fully reproducible implementation of [NuWa](https://arxiv.org/html/2504.03118v2) (CVPR 2026): *Deriving Lightweight Class-Specific Vision Transformers for Edge Devices*.

**Current status:** Phase 1 skeleton — loads YAML configs, logs experiment provenance, and exits. No SKP/OFP algorithm code yet.

See [docs/reproduction_audit.md](docs/reproduction_audit.md) for the full reproduction specification.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
```

## Run skeleton experiment

```bash
python scripts/run_experiment.py --config configs/experiments/deit_base_imagenet_s1.yaml
```

'''
streamlit run dashboard/app.py

'''

This writes artifacts under `runs/<experiment_name>/<timestamp>/`:

- `config.yaml` — resolved configuration snapshot
- `provenance.json` — seed, git commit, environment
- `metrics.json` — empty placeholder (Phase 2+)
- `experiment.log` — structured log output

## Tests

```bash
pytest
```

## Project layout

```
configs/          YAML configuration (no hardcoded hyperparameters)
docs/             Reproduction audit and documentation
nuwa/             Library package (algorithm modules are stubs in Phase 1)
scripts/          CLI entrypoints
tests/            Smoke tests
runs/             Experiment outputs (gitignored)
```

## Principles

1. **Reproduce before improving** — match paper exactly before any research changes
2. **Modularity** — one responsibility per module (MaskLearner, SVDEngine, etc.)
3. **Configuration driven** — everything from YAML
4. **Deterministic experiments** — seed, config, git commit, environment recorded every run
5. **Separation of concerns** — algorithm, experiment, evaluation, visualization stay separate


# NuWa Reproduction — Implementation Audit

*Audit only. No code was modified, generated, or refactored. Read the repo (53 Python modules, 5,279 LOC in `nuwa/`), the CVPR 2026 paper PDF included at `docs/Wei_NuWa_..._CVPR_2026_paper.pdf`, the 7,016‑paragraph `Mathematical Specification.docx`, the existing `docs/reproduction_audit.md` and `docs/NuWa_Module_Specifications.md`, and ran the test suite (69 tests, all passing).*

---

## 1. Project Structure

| Module | Responsibility | Completeness |
|---|---|---|
| `nuwa/core` (config, interfaces, experiment, errors) | Pydantic config, Protocol contracts, run provenance | ~95% |
| `nuwa/models` (adapter, timm_adapter, registry_entries) | ViT wrapping via timm, block/MHA/MLP views, GFLOPs | ~90% |
| `nuwa/data` (imagenet, sub_task, calibration, calibration_sampler) | Sub-task loading, calibration/eval dataloaders | ~85% |
| `nuwa/skp` (binarizer, mask_learner, trainer, head_focus) | Full SKP training loop, STE, head focus | ~90% |
| `nuwa/ofp` (svd_engine, closed_form_solver, activation_collector, feature_extractor, dimension_planner, pruning_executor, rho) | MHA SVD, MLP closed-form solve, dimension planning | ~85% |
| `nuwa/pipeline` (runner, stage, stages/*) | Topological stage orchestration, caching hooks | ~90% |
| `nuwa/eval` | Top-1 accuracy + GFLOPs only | ~30% |
| `nuwa/cache`, `nuwa/hardware`, `nuwa/registry`, `nuwa/utils` | Disk cache, hardware profiles, generic registries, seed/env/git/logging | ~90% |
| `nuwa/extensions` | Research add-ons beyond the paper (adaptive block pruning, calibration diversity, post-OFP LoRA fine-tune) | separate scope, functional |
| **Visualization / Benchmarking** | **No module exists** | **0%** |
| `configs/` | One base + one experiment YAML (`deit_base_imagenet_s1.yaml`), one hardware profile set | Partial (only S1 wired) |
| `tests/` | 69 tests, unit-level, mostly against synthetic/dummy models | Good coverage of API contracts, **no numeric fidelity test against paper Table 1/2** |

Note: `README.md` states *"Phase 1 skeleton… No SKP/OFP algorithm code yet."* This is **stale** — the code on disk contains complete, wired SKP and OFP implementations. Treat the README as out of date, not as ground truth.

---

## 2. NuWa Pipeline Coverage

| Stage | Status |
|---|---|
| Dataset | Implemented (`imagenet.py`, `sub_task.py` — official S1–S9 class-ID files present and validated) |
| Class Subset Generator | Implemented (`sub_task.py` loads/validates `T{n}-{k}.txt`) |
| ViT Loader | Implemented (`timm_adapter.py`, DeiT-Base default) |
| Forward Hooks | Implemented (mask hook in `mask_learner.py`; activation hooks in `activation_collector.py`/`feature_extractor.py`) |
| Activation Collection | Implemented |
| Self Knowledge Purification | Implemented (`trainer.py`, full 10k-step AdamW loop) |
| Binary Mask | Implemented (`binarizer.py`, top-k threshold) |
| STE | Implemented (custom `autograd.Function`) |
| Beta Initialization | Implemented (5.0 default, config-driven) |
| Mask Optimization | Implemented |
| Anchor Model | Implemented (`skp_stage.py` physically prunes MLP by mask) |
| OFP | Implemented (`ofp_stage.py` orchestrates SVD → dimension plan → activation/feature extraction → closed-form solve → assembly) |
| MHA SVD | Implemented (`svd_engine.py`, per-head, fp64 CPU) |
| Energy Retention | Implemented (`rho.py` polynomial; `_truncation_rank` cumulative energy) |
| MLP Activation Ranking | Implemented (`torch.topk`, highest activation retained) |
| Closed Form Solver | Implemented (`closed_form_solver.py`) |
| Moore-Penrose Pseudoinverse | Implemented (`torch.linalg.pinv`) |
| Evaluation | **Partially implemented** — top-1 accuracy + GFLOPs only; no per-sub-task-scale reporting, no comparison table |
| Visualization | **Missing** — no plotting/figure code anywhere in `nuwa/` |
| Benchmarking | **Missing** — no baseline methods (Random, Magnitude, Wanda-sp, Numerical Pruning, X-Pruner, DC-ViT, RECAP, MDP) are implemented; no speed/cost benchmarking harness for Table 2 |

---

## 3. Equation Coverage

| Eq. | Description | Implemented? | Correct? | Notes |
|---|---|---|---|---|
| 1 | MHA attention | Implicit (relies on timm's own forward; pruned version reimplemented in `PrunedAttention.forward`) | Believed correct | Scale factor uses the *current* (post-prune) head dim, consistent with `q_l` being block-local |
| 2 | MLP forward | Implicit (timm's standard MLP) | Correct | Unmodified pre-mask |
| 3 | Mask binarization | Implemented (`binarizer.py`) | **Deviation, functionally documented** | Uses `k = ceil(sigmoid(β)·numel)` rather than the paper's `floor`. This is called out and justified in `docs/reproduction_audit.md` §6.4 as matching the official repo, not independently re-verified by me against the official GitHub source |
| 4 | Masked MLP forward | Implemented (forward hook multiplies GELU output by `M_bin`) | Correct | |
| 5 | Physical MLP prune (row/col select) | Implemented (`skp_stage.py`) | Correct | |
| 6 | Index set `I(v)` | Implemented (`torch.where(mask > 0.5)`) | Correct | |
| 7 | MHA prune objective (Frobenius) | Not directly optimized — solved via its closed form (SVD) rather than as an explicit loss | Correct in effect | Standard for this Eckart–Young formulation |
| 8 | SVD closed-form MHA reconstruction | Implemented (`svd_engine.py`) | **Functionally equivalent, not literal** | Code splits `√Σ` onto *both* U and V factors (symmetric), whereas the paper's Eq. 8 puts full `Σ` on the U-side and none on the V-side (asymmetric). The resulting `Q·Kᵀ` and `V·W_O` products are mathematically identical either way, so this does not change model outputs, but the individual weight matrices in `PrunedMhaResult` do not literally match the paper's stated formula. Also, code concatenates a bias column into the SVD input matrices — a detail the paper omits ("bias omitted for clarity") and which the repo's own audit doc attributes to the official implementation without independent verification |
| 9 | Energy retention ratio ρ | Implemented (`_truncation_rank`, cumulative Σσ²) | Correct | |
| 10 | Uniform block MLP dimension | Implemented (`_compute_mlp_target_sum` + `enforce_sum_constraint`) | **Reformulated, plausibly equivalent** | Paper's Eq. 10 is a single closed-form `min(e_l, floor((Σe_i − e_prune)/L))`; the code instead derives a GFLOPs target budget and iteratively rebalances per-block sizes in `align_to` increments. I did not derive a proof of exact equivalence — flagged as **unverified**, not "wrong" |
| 11 | MLP least-squares objective | Not directly minimized — solved via closed form | Correct in effect | |
| 12 | MLP closed-form pseudoinverse solve | Implemented (`closed_form_solver.py`) | Correct | Matches formula; ridge-regularized variant also available (`compensate` strategy, not in paper) |
| 13 (Suppl.) | GFLOPs formula | Implemented (`models/adapter.py: gflops()`) | Correct, matches formula structure exactly | Could not independently confirm the target 17.57 GFLOPs figure since no pretrained weights were downloaded in this sandboxed audit (network access is restricted to package registries only) |

**Important discrepancy found and flagged:** the internal `docs/reproduction_audit.md` (§6.11) claims the "official repo" prunes by keeping the *lowest*-activation neurons (`torch.topk(..., largest=False)`), while the paper's prose explicitly says NuWa "retains the top `e_l'` neurons with the *highest* activation values." The actual code (`ofp_stage.py`) uses `torch.topk(scores_block, k=target_k)` with the default `largest=True`, i.e. it follows the **paper's** stated rule, not the audit doc's claimed "official repo" rule. I cannot verify which is actually correct without the official GitHub source, which I did not fetch (out of scope for this audit) — flagging this as an unresolved discrepancy between two internal documents rather than asserting a verdict.

---

## 4. Paper Fidelity

**Estimate: ~65–70% fidelity to the full paper**, with a caveat: fidelity to the *core method* (Sections 3.1–3.3, Eq. 1–12) is high (~85%), but fidelity to the *paper as a whole*, which includes six models, four datasets, detection/segmentation tasks, nine baselines, and Table 1–3 reproduction, is much lower.

- **Matches well:** SKP training loop and hyperparameters (steps, lr, optimizer, batch size, β init), STE mechanism, mask/beta parameterization, head focus, MHA SVD structure, MLP closed-form solve, GFLOPs formula, sub-task class-ID files (verified S1's 10 IDs against the doc's checklist).
- **Deviates:** SVD factor-splitting convention (functionally equivalent but not literal), GFLOPs-budget-driven MLP dimension planning instead of the paper's direct formula, bias handling in SVD not specified in the main paper.
- **Missing entirely:** DeiT-S/T, ViT-L/16, CIFAR-10/100, COCO detection/segmentation (Sec. 4 experiments), all nine comparison baselines (Magnitude, Wanda-sp, Numerical Pruning, X-Pruner, DC-ViT, RECAP, MDP, Random), fine-tuning experiments ("NuWa (FT)"), inference-time profiling (Table 3, Orin NX/RTX 4090), long-tail sub-task sampling (Suppl. Eq. 34), and any visualization/figure-reproduction code (Fig. 1, 4, 6, 9, 10). These are explicitly deferred in `docs/reproduction_audit.md` §10 as "out of initial scope," so their absence is by design, not oversight — but it means the repo **cannot currently reproduce Table 1 or Table 2 numbers end-to-end**, only the DeiT-Base/ImageNet single-model pipeline.

---

## 5. Architecture Audit

| Dimension | Rating (1–10) | Notes |
|---|---|---|
| SRP | 8 | Each file has one clear job; `dimension_planner.py` slightly overloaded (GFLOPs math + allocation + registry entries) |
| Modularity | 9 | Strategy pattern via registries (`RHO_REGISTRY`, `MLP_TARGET_REGISTRY`, `W2_STRATEGY_REGISTRY`, `SAMPLING_REGISTRY`, `PIPELINE_STAGE_REGISTRY`) is consistent and well-used |
| Dependency graph | 8 | Layered L1–L5 design (utils→core→capability services→algorithm→orchestration) is followed; `core/interfaces.py` cleanly decouples algorithm code from concrete model backends via `Protocol` |
| Separation of concerns | 8 | Config, experiment provenance, algorithm, and evaluation are cleanly separated |
| Configuration system | 9 | Pydantic-validated, three-way YAML merge (default → hardware profile → experiment), rho auto-derivation, no hardcoded hyperparameters found in algorithm code |
| Reproducibility | 6 | Seed/git/env provenance exist (`utils/seed.py`, `utils/git.py`, `utils/env.py`, `core/experiment.py`), but no test or run has actually reproduced a paper number — reproducibility infrastructure exists without reproducibility evidence |
| Cache architecture | 7 | Content-addressed disk cache with config-fingerprint-based keys is implemented and used by `SkpTrainer`; only one backend (`disk`) exists despite a registry designed for more |

---

## 6. Implementation Progress

```
Infrastructure (config/core/utils/cache/hardware/registry)   90%
Dataset / Sub-tasks                                          85%
Model Loading (DeiT-Base via timm)                            90%
SKP                                                            85%
OFP                                                             80%
Pipeline Orchestration                                         90%
Evaluation                                                     30%
Visualization                                                   0%
Benchmarking / Baselines                                        0%
Multi-model / Multi-dataset support (DeiT-S/T, ViT-L, CIFAR)     0%
Detection/Segmentation (Swin-T, COCO)                            0%

Overall (core class-specific DeiT-B/ImageNet pipeline)        ~65%
Overall (full paper, all tables/experiments)                  ~35%
```

---

## 7. Missing Components (ordered by dependency)

1. **Numeric validation harness** — a script/test that runs the real pipeline against real DeiT-Base weights on S1–S9 and checks against Table 1 target values (`docs/reproduction_audit.md` §9's own checklist is currently unchecked; nothing in `tests/` exercises this).
2. **Baseline pruning methods** (Magnitude, Wanda-sp, Numerical Pruning, Random) — needed before any training-free comparison is possible.
3. **Training-dependent baselines** (X-Pruner, DC-ViT, RECAP, MDP) — needed for Table 1.
4. **NuWa (FT) fine-tuning path** — `retrain: bool` exists in `ExperimentConfig` but I found no fine-tuning stage/trainer wired to it in the pipeline stages inspected.
5. **Evaluation reporting layer** — per-sub-task-scale aggregation (Avg. columns in Table 1), CSV/JSON summary generation.
6. **Benchmarking harness** — wall-clock/cost measurement for Table 2/3 (derivation time, speedup).
7. **Visualization module** — Fig. 1, 4, 6, 9, 10 style plots; none exist.
8. **Multi-model adapters** — DeiT-S/T, ViT-L/16 (the adapter abstraction exists and is model-agnostic in principle, but I found only `deit_base_patch16_224` registered in `models/registry_entries.py`).
9. **CIFAR-10/100 dataset support** — only ImageNet is implemented in `nuwa/data`.
10. **COCO / detection-segmentation pipeline** (Swin-T Fast/Mask R-CNN) — entirely separate task type, not started.
11. **Additional experiment configs** (S2–S9) — only `deit_base_imagenet_s1.yaml` exists under `configs/experiments/`.
12. **`tests/test_interfaces_conformance.py`** — specified in `docs/NuWa_Module_Specifications.md` (L2 section) but does not exist in `tests/`.

---

## 8. Incorrect / Deviating Components

- **SVD factor split (Eq. 8):** symmetric `√Σ` split vs. paper's asymmetric `Σ`/`Vᵀ` split. Functionally equivalent for the forward pass (product-invariant), but not a literal match — flagged, not necessarily "wrong."
- **Bias inclusion in SVD matrices:** not specified in the main paper text (which explicitly omits bias "for clarity"); the code's inclusion is justified only by an unverified internal note about "the official repo."
- **MLP dimension planning (Eq. 10):** replaced by a GFLOPs-budget iterative reallocation instead of the paper's direct closed-form assignment. Plausibly equivalent under the stated assumptions, but I did not derive a proof and could not test it against real GFLOPs numbers in this sandbox.
- **Top-k binarization uses `ceil` not `floor`** (Eq. 3 states `⌊e·σ(β)⌋`). This is acknowledged internally and attributed to matching "the official repo" — I cannot confirm that attribution independently.
- **Internal documentation conflict on MLP-neuron retention direction** (§3 above) — one internal doc says lowest-activation-pruned, the code implements highest-activation-retained (matching the paper's prose). This should be resolved by whoever wrote the audit note, since it currently reads as either a stale note or a genuine unresolved ambiguity.

I did not find any outright wrong tensor shapes, wrong optimizer, wrong initialization, or wrong training-loop logic — the deviations found are all in the "differs from literal paper formula but is a defensible/attributed design choice" category, not obvious bugs.

---

## 9. Unused Code

- No `TODO`/`FIXME`/`NotImplementedError` placeholders found anywhere in `nuwa/`, except one **intentional** guard in `mask_learner.py` that raises `NotImplementedError` if `SKPConfig.apply_to != "mlp"` — this is a deliberate scope-limiting assertion (MHA masking is explicitly out of scope per the paper), not dead code.
- **Duplicated boilerplate:** `ofp/activation_collector.py` and `ofp/feature_extractor.py` share near-identical hook-registration, chunking, and cleanup logic (~60 overlapping lines) that could be factored into a shared base class. Not dead code, but a maintainability duplication.
- No obviously dead classes, no commented-out experimental code blocks were found in the files sampled.
- `nuwa/extensions/*` (adaptive block pruning, calibration diversity, post-OFP LoRA fine-tune) are real, registry-gated, non-default code paths — not paper components, not dead, but out-of-paper-scope research extensions that add surface area without contributing to reproduction fidelity.

---

## 10. Implementation Order (next steps, dependency-ordered)

1. Add the missing `tests/test_interfaces_conformance.py` specified in the module spec doc.
2. Stand up a real (non-mocked) end-to-end run on DeiT-Base + S1 with actual pretrained weights, and check the resulting GFLOPs against the paper's 17.57 G target — this is the cheapest possible fidelity check and currently has zero evidence either way.
3. Resolve the internal documentation conflict on MLP neuron retention direction (§3/§8) by tracing it to the actual official GitHub source rather than trusting the existing audit note.
4. Add S2–S9 experiment configs and run the full anchor-model pipeline to check the ~22.61% average pruning rate claim (Fig. 6) against real output.
5. Implement an evaluation reporting layer that aggregates per-sub-task Top-1 accuracy into the Table 1 row/column structure.
6. Implement the Random baseline (simplest) as the first comparison point, then Magnitude/Wanda-sp/Numerical Pruning.
7. Implement the training-dependent baselines (X-Pruner, DC-ViT, RECAP, MDP) — largest remaining engineering lift.
8. Add the fine-tuning path for "NuWa (FT)" and wire `experiment.retrain`.
9. Add benchmarking/timing harness for Table 2/3.
10. Add visualization module for Fig. 1/4/6/9/10 reproductions.
11. Extend model registry to DeiT-S/T and ViT-L/16; extend dataset layer to CIFAR-10/100.
12. Build the COCO detection/segmentation pipeline (Swin-T) — largest, most independent remaining component.

---

## 11. Final Report

**Current completion:** The core class-specific derivation pipeline for DeiT-Base on ImageNet (SKP → head focus → OFP → basic eval) is substantively implemented, tested at the unit level (69/69 passing), and architecturally sound. Against the *full* paper (all models, datasets, baselines, and tables), overall completion is roughly **35%**; against the *narrower* DeiT-Base/ImageNet single-model core method, it is closer to **65%**.

**Biggest risks:**
- **No numeric validation has been performed against paper Table 1/2 values in this environment** (no GPU, no pretrained weight download in this sandbox), so the pipeline's *correctness in practice* is unverified beyond unit-level shape/logic tests on synthetic models.
- Two internal specification documents disagree with each other on at least one concrete algorithmic detail (top/bottom-k neuron retention), and both disagree, on some points, from what the main paper's own prose says — this needs to be resolved against the actual official repository before further work builds on top of it.
- Several "faithful to official repo" claims in `docs/reproduction_audit.md` are asserted without a visible verification trail in this codebase (I did not fetch the official GitHub repo as part of this audit).

**Most important missing modules:** baseline methods (needed for any comparative claim), the numeric validation harness (needed to know if what's built actually works), and the evaluation/reporting layer (needed to produce anything resembling Table 1).

**Estimated work remaining:** Substantial — the missing pieces (7 baseline methods, multi-model/multi-dataset support, a full detection/segmentation task, benchmarking, visualization) likely represent more total engineering effort than what already exists, even though the hardest algorithmic core (SKP + OFP) is largely done.

**Estimated probability of successfully reproducing the paper's headline numbers with the current implementation, as-is:** **Low-to-moderate for the single DeiT-Base/ImageNet core pipeline** (the algorithmic pieces look faithful enough that a real run has a reasonable chance of landing in the right neighborhood, but this is unverified), and **low for the paper as a whole**, since roughly two-thirds of the paper's experimental surface (baselines, other models/datasets, detection/segmentation, timing benchmarks) has no implementation yet. I want to be explicit that this is a qualitative estimate, not a measured probability — no actual training run was executed in this audit.





This is a much more complete, packaged version of NuWa (with a proper README, configs, tests, and even a CVPR paper). Let me read the README first since it should have the real setup instructions.Good, much simpler dependency set than the previous repo. Now let's check the configs and CLI entry point.Now let's look at the run script and data loading module to know exact CLI usage and how the ImageNet root/sub_task files are resolved.Now the dataset loading side — let's check `nuwa/data` for imagenet.py, sub_task.py, and root resolution/validation logic.Good — this confirms it works with standard ImageFolder layout (train/val with numeric or synset folders) and auto-detects alternate split names. Now let's check sub_task.py, config validation (`validate_for_run`), and where the sub-task txt files live.Good — expects `data/sub_task/imagenet/*.txt` at the project root by default. Let's confirm that folder exists in this package.Good news: this second zip (`docs.zip`) is a much more mature, actual **package** version of NuWa — proper `pyproject.toml`, Pydantic-validated YAML configs, a real pipeline (SKP → head-focus → OFP → eval), tests, and even the CVPR paper PDF. It's a different codebase from the first `NuWa-main.zip` you gave me, and it's noticeably better structured for real ImageNet use. Below is the full step-by-step, plus one gap I found that you need to patch before it will run.

## ⚠️ One thing missing from this zip

The code expects sub-task class-list files at `data/sub_task/imagenet/T*.txt` (e.g. `T1-10.txt` containing 10 ImageNet class IDs), but **that folder isn't included in this zip**. Without it, `load_sub_task()` throws `FileNotFoundError` immediately. I have the exact files from your other NuWa repo, so step 3 below recreates them.

---

## Step 1 — Extract and set up a virtual environment

```bash
unzip docs.zip -d nuwa-repro
cd nuwa-repro

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e ".[dev]"
```
This installs `pyyaml`, `pydantic>=2.0`, `numpy`, `torch>=2.0`, `torchvision>=0.15`, `timm>=0.9`, and `pytest` (dev). Much lighter than the other repo — no mmcv/mmdet needed here since COCO/Swin isn't implemented in this package yet.

If you have a GPU, install the CUDA build of torch first (from pytorch.org) before running `pip install -e ".[dev]"`, otherwise it'll pull the CPU-only wheel.

## Step 2 — Verify the install

```bash
pytest
```
Should show 69/69 passing. If this fails, fix your environment before going further.

## Step 3 — Restore the missing sub-task class files

```bash
mkdir -p data/sub_task/imagenet
```

Create each file (copy exactly — these are canonical ImageNet-1K class IDs):

```bash
cat > data/sub_task/imagenet/T1-10.txt << 'EOF'
153, 400, 549, 633, 691, 747, 773, 850, 919, 953
EOF

cat > data/sub_task/imagenet/T2-10.txt << 'EOF'
44, 95, 189, 242, 287, 560, 666, 757, 798, 925
EOF

cat > data/sub_task/imagenet/T3-10.txt << 'EOF'
4, 79, 114, 262, 315, 502, 581, 837, 957, 997
EOF

cat > data/sub_task/imagenet/T4-25.txt << 'EOF'
50, 62, 148, 272, 302, 306, 314, 331, 402, 408, 432, 531, 533, 592, 609, 713, 732, 746, 751, 905, 911, 927, 930, 981, 999
EOF

cat > data/sub_task/imagenet/T5-25.txt << 'EOF'
32, 78, 127, 146, 170, 176, 181, 227, 264, 268, 416, 581, 594, 595, 606, 625, 631, 643, 698, 712, 745, 801, 807, 865, 873
EOF

cat > data/sub_task/imagenet/T6-25.txt << 'EOF'
74, 137, 192, 210, 273, 278, 288, 308, 346, 430, 452, 483, 530, 604, 682, 712, 740, 781, 783, 845, 848, 870, 935, 950, 964
EOF

cat > data/sub_task/imagenet/T7-50.txt << 'EOF'
56, 58, 117, 119, 128, 129, 130, 163, 182, 187, 238, 250, 258, 261, 276, 304, 345, 349, 350, 359, 365, 409, 435, 441, 471, 477, 497, 512, 523, 544, 553, 571, 613, 627, 636, 680, 690, 703, 706, 748, 753, 792, 793, 827, 870, 921, 936, 952, 960, 998
EOF

cat > data/sub_task/imagenet/T8-50.txt << 'EOF'
12, 18, 45, 69, 76, 86, 87, 98, 170, 177, 189, 201, 204, 219, 236, 301, 302, 303, 322, 345, 353, 368, 377, 378, 381, 396, 557, 560, 563, 570, 600, 602, 618, 643, 664, 685, 712, 728, 740, 755, 775, 801, 865, 872, 873, 885, 961, 973, 978, 988
EOF

cat > data/sub_task/imagenet/T9-50.txt << 'EOF'
16, 29, 51, 70, 75, 87, 94, 106, 126, 159, 165, 187, 223, 264, 283, 286, 290, 295, 317, 344, 363, 404, 433, 454, 508, 509, 517, 546, 560, 600, 605, 623, 640, 650, 666, 675, 694, 696, 730, 772, 774, 780, 788, 805, 852, 900, 933, 941, 965, 975
EOF
```

`T0-1000` (all 1000 classes) also exists in the other repo if you need it — let me know and I'll give you that one too (it's just a comma list of 0–999).

## Step 4 — Prepare the real ILSVRC2012 dataset

The loader (`nuwa/data/imagenet.py`) expects standard `torchvision.ImageFolder` layout:
```
<root>/train/<class>/*.JPEG
<root>/val/<class>/*.JPEG
```
Class folders can be **numeric IDs** (e.g. `153`) or **WordNet synsets** (e.g. `n01440764`) — the code auto-detects and maps synsets to canonical IDs using timm's offline synset table.

If you're downloading raw ILSVRC2012:
- `train/` from the official tarball already comes as per-synset folders — fine as-is.
- `val/` comes as flat files with a separate ground-truth file — you must sort it into per-class folders first (the well-known `valprep.sh` script, or any ImageNet val-restructuring script does this).

## Step 5 — Point the config at your dataset

**Do not skip this.** If `dataset.root` is left unset, the code will silently auto-generate a *tiny synthetic fake dataset* (colored JPEGs) and train on that instead of ImageNet — you'd get a "successful" run with meaningless numbers.

Easiest way — set an environment variable instead of editing YAML:

```bash
export NUWA_DATASET_ROOT=/path/to/ILSVRC2012        # Linux/macOS
setx NUWA_DATASET_ROOT "D:\datasets\ILSVRC2012"      # Windows (new terminal after)
```

Or edit `configs/experiments/deit_base_imagenet_s1.yaml` directly:
```yaml
dataset:
  root: '/path/to/ILSVRC2012'
```

## Step 6 — Do a fast smoke test first (recommended, CPU-friendly)

```bash
python scripts/run_experiment.py --config configs/experiments/smoke_test.yaml
```
This uses `deit_tiny`, only 4 SKP steps, 4 calibration samples, `hardware.profile: cpu` — just confirms your environment + dataset path wiring works before committing to a full run.

## Step 7 — Run the real experiment on ImageNet

```bash
python scripts/run_experiment.py --config configs/experiments/deit_base_imagenet_s1.yaml
```

This runs on `deit_base_patch16_224`, sub-task `T1-10` (10 classes), pruning rate 0.40, and executes: SKP (10,000-step mask learning) → head-focus → OFP (SVD-based dimension reduction) → eval. Pretrained ImageNet weights are pulled automatically via `timm`.

To target a different sub-task/model, either edit that YAML or pass `--config` to a new one, e.g.:
```yaml
dataset:
  sub_task: T7-50      # 50-class sub-task instead of 10
model:
  name: deit_small_patch16_224
```
(only `deit_base/small/tiny_patch16_224` and `vit_large_patch16_224` are registered — no CIFAR/COCO/Swin support in this package version.)

## Step 8 — Check results

Output lands in `runs/<experiment_name>/<timestamp>/`:
- `metrics.json` — accuracy before/after (`v_b_top1_accuracy` = baseline, `v_a_top1_accuracy` = after SKP+OFP), GFLOPs, pruning ratio, latency
- `config.yaml` — exact resolved config used
- `provenance.json` — seed, git commit, environment for reproducibility
- `experiment.log` — full run log

---

A couple of honest caveats worth knowing: an audit doc bundled in this zip (`docs/reproduction_audit.md`) flags that **no one has yet validated this pipeline's outputs against the paper's actual Table 1/2 numbers** — it's algorithmically complete but numerically unverified. Also, only DeiT-Base/Small/Tiny + ViT-Large on ImageNet are implemented; CIFAR and COCO/Swin are stubs only, despite what the first repo you showed me suggested.

Want me to also pull the `T0-1000.txt` (full 1000-class) file, or help you write a val-set restructuring script if your ILSVRC2012 val folder is still flat files?"# NuWa" 
