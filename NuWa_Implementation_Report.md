# NuWa: A Research-Grade Implementation of Class-Specific Vision Transformer Pruning

### Implementation Report

**Subject:** Engineering implementation of the NuWa pipeline (Self-Knowledge Purification + Optimization-based Fast Pruning) for class-specific compression of DeiT/ViT backbones, together with a Streamlit-based research dashboard.

**Basis of this report:** This document describes only what is present in the supplied source tree — the `nuwa/` Python package, the `dashboard/` Streamlit application, the `configs/` YAML files, the `scripts/` entry points, the `tests/` suite, and the accompanying design documents in `docs/`. No claim in this report is drawn from the original NuWa paper except where explicitly noted as background; every architectural and algorithmic description below is cross-referenced against the actual module, class, and function names in the codebase so that it can be verified line-by-line against the source.

---

## Table of Contents

1. Implementation Overview
2. Project Architecture
3. Project Structure
4. Configuration System
5. Dataset Pipeline
6. Model Management
7. Complete NuWa Pipeline
8. Self-Knowledge Purification (SKP)
9. Head Focus
10. Optimization-based Fast Pruning (OFP)
11. Evaluation Pipeline
12. Dashboard Implementation
13. Logging System
14. Output Artifacts
15. Experiment Workflow
16. Performance Optimizations
17. Error Handling
18. Dashboard Features
19. Engineering Decisions
20. Current Limitations

---

## 1. Implementation Overview

### 1.1 Project Goal

The implementation reproduces the two-stage NuWa compression pipeline — **Self-Knowledge Purification (SKP)** followed by **Optimization-based Fast Pruning (OFP)** — for deriving a class-specific, edge-deployable Vision Transformer `V_E` from a pretrained, class-agnostic backbone `V_B` (a `timm` DeiT/ViT model). Given a sub-task `S` (a fixed subset of ImageNet-1K classes) and a target global pruning rate `alpha`, the pipeline produces a structurally smaller transformer specialised to classify only the classes in `S`, together with a complete provenance record (configuration snapshot, environment capture, per-stage metrics, and diagnostic artifacts) for every run.

The project is explicitly organised as a **reproduction system with an opt-in extensibility layer**: the default configuration reproduces the paper's algorithm exactly (uniform block-wise MLP pruning, random calibration sampling, the polynomial `rho(alpha)` energy schedule), while three additional strategies — non-uniform (`proportion`/`adaptive`) MLP planning, activation-diversity calibration sampling, and a post-OFP LoRA recovery fine-tune stage — are implemented as opt-in `extensions/` that must be explicitly enabled in `extensions.enabled` before their registration side effects even execute (`nuwa/extensions/__init__.py::register_extensions`).

### 1.2 Implementation Philosophy

Three principles recur throughout the codebase and are stated explicitly in `docs/NuWa_Phase2_Architecture.md`:

1. **Capability discovery over keyword routing.** Every place where the original design might have used an `if model_name == "deit_base..."` or `if strategy == "uniform"` branch is instead implemented as a `typing.Protocol` (`nuwa/core/interfaces.py`) plus a name-keyed `Registry[T]` (`nuwa/registry/__init__.py`). New backbones, samplers, MLP planners, W2 reconstruction strategies, cache backends, and pipeline stages are added by registering a new implementation, never by editing an `if/elif` chain in algorithm code.
2. **Reproduction is the default; improvement is opt-in.** The `extensions/` package is the only location permitted to contain behaviour that goes beyond the paper's specification, and it is inert until named in configuration.
3. **Hardware-awareness without hardware-specific code paths.** The project targets a single 4 GB-VRAM RTX 3050 as its baseline, but no module queries `torch.cuda.get_device_name()` for branching logic outside of `nuwa/hardware/profile.py`. All AMP dtype, gradient-checkpointing, and calibration chunk-size decisions are resolved once, into a `ResolvedHardwarePlan` dataclass, and threaded into the rest of the pipeline as plain data.

### 1.3 Overall Workflow

At the highest level, a single experiment proceeds as:

```mermaid
flowchart LR
    A[YAML Config] --> B[NuWaConfig validated]
    B --> C[ExperimentContext: run dir + provenance]
    C --> D[PipelineRunner]
    D --> E[SkpStage]
    E --> F[HeadFocusStage]
    F --> G[OfpStage]
    G --> H[EvalStage]
    H --> I[metrics.json + prediction_results.json + layer_statistics.json]
    I --> J[Streamlit Dashboard]
```

Every stage is a `BaseStage` subclass (`nuwa/pipeline/stage.py`) resolved from the `PIPELINE_STAGE_REGISTRY` and executed by `PipelineRunner` (`nuwa/pipeline/runner.py`) in a topologically-sorted order derived from each stage's declared `requires` tuple, not from the order the stages happen to be listed in `pipeline.stages`.

### 1.4 Engineering Objectives

The implementation optimises jointly for four objectives, each traceable to a specific mechanism in the code:

- **Reproducibility** — every run captures its exact configuration (`config.yaml`), git commit and environment (`provenance.json`), and a full metrics/log trail, via `ExperimentContext` (`nuwa/core/experiment.py`).
- **Auditability** — the SKP stage emits a per-step beta/retention diagnostic CSV (`nuwa/skp/diagnostics.py`) and the evaluation stage performs a three-way (`v_b`/`v_a`/`v_e`) stage-wise accuracy attribution directly in `EvalStage._run_impl` (`nuwa/pipeline/stages/eval_stage.py`), so that any accuracy gap can be attributed to SKP or OFP without a separate analysis pass.
- **Resource discipline on constrained hardware** — the default hardware profile (`nuwa/hardware/profiles/rtx3050_4gb.yaml`) targets a 4 GB GPU; SVD and the closed-form least-squares solve are deliberately forced onto CPU/fp64 (`nuwa/ofp/svd_engine.py::_run_svd`, `nuwa/ofp/closed_form_solver.py::_closed_form_solve_direct`) to avoid both VRAM spikes and fp16 numerical instability in ill-conditioned linear algebra.
- **Operability** — a full Streamlit dashboard (`dashboard/`) provides dataset exploration, guided experiment construction, live process monitoring, and post-hoc analysis without requiring the user to touch the CLI or read `experiment.log` directly.

---

## 2. Project Architecture

### 2.1 Layered Architecture

The system is organised into five dependency layers, matching `docs/NuWa_Phase2_Architecture.md`. Each layer depends only on layers below it; lateral coupling between L4 algorithm packages (`skp`, `ofp`, `eval`) is disallowed by convention — they communicate only through `core.interfaces` types and the registry.

```mermaid
graph TD
    subgraph L5["L5 — Orchestration"]
        Runner["pipeline/runner.py::PipelineRunner"]
        Stages["pipeline/stages/*"]
        Script["scripts/run_experiment.py"]
    end
    subgraph L4["L4 — Algorithm"]
        SKP["skp/*"]
        OFP["ofp/*"]
        EVAL["eval/*"]
    end
    subgraph L3["L3 — Capability Services"]
        MODELS["models/*"]
        DATA["data/*"]
        CACHE["cache/*"]
        HW["hardware/*"]
        REG["registry/*"]
        EXT["extensions/*"]
    end
    subgraph L2["L2 — Core"]
        CONFIG["core/config.py"]
        EXPCTX["core/experiment.py"]
        IFACE["core/interfaces.py"]
        ERR["core/errors.py"]
    end
    subgraph L1["L1 — Foundation"]
        UTILS["utils/{env,git,seed,logging}.py"]
    end

    Script --> Runner --> Stages --> SKP
    Stages --> OFP
    Stages --> EVAL
    SKP --> MODELS
    OFP --> MODELS
    EVAL --> MODELS
    SKP --> DATA
    OFP --> DATA
    SKP --> CACHE
    OFP --> HW
    MODELS --> REG
    OFP --> REG
    EXT --> REG
    MODELS --> CONFIG
    DATA --> CONFIG
    CONFIG --> IFACE
    IFACE --> ERR
    CONFIG --> UTILS
    EXPCTX --> UTILS
```

### 2.2 Package-Level Description

| Package | Responsibility | Key modules |
|---|---|---|
| `nuwa/utils` | Zero-dependency primitives: environment capture, git provenance, seeding, logging setup. | `env.py`, `git.py`, `seed.py`, `logging.py` |
| `nuwa/core` | Configuration schema/loading, experiment lifecycle, cross-layer `Protocol` contracts, exception hierarchy. | `config.py`, `experiment.py`, `interfaces.py`, `errors.py` |
| `nuwa/registry` | Generic `Registry[T]` used everywhere a keyword-routing `if/elif` would otherwise appear. | `__init__.py` |
| `nuwa/models` | Vision-transformer adapter abstraction over `timm`. | `adapter.py`, `timm_adapter.py`, `registry_entries.py`, `flops.py` |
| `nuwa/data` | Sub-task parsing, ImageNet dataset/dataloader construction, calibration sampling, synthetic fixture bootstrap. | `sub_task.py`, `imagenet.py`, `calibration.py`, `calibration_sampler.py`, `fixtures.py` |
| `nuwa/cache` | Content-addressed disk cache for expensive intermediate artifacts (anchor model, activations). | `backend.py`, `disk_backend.py` |
| `nuwa/hardware` | Declarative hardware profile → concrete AMP/checkpointing/chunk-size plan. | `profile.py`, `profiles/rtx3050_4gb.yaml` |
| `nuwa/skp` | Self-Knowledge Purification: mask/beta learning, STE binarization, training loop, head focus, diagnostics. | `binarizer.py`, `mask_learner.py`, `trainer.py`, `head_focus.py`, `diagnostics.py` |
| `nuwa/ofp` | Optimization-based Fast Pruning: rho schedule, SVD engine, dimension planner, activation/feature collectors, closed-form solver, pruning executor. | `rho.py`, `svd_engine.py`, `dimension_planner.py`, `activation_collector.py`, `feature_extractor.py`, `closed_form_solver.py`, `pruning_executor.py` |
| `nuwa/eval` | Accuracy/complexity evaluation shared by all three model variants (`v_b`, `v_a`, `v_e`). | `evaluator.py` |
| `nuwa/extensions` | Opt-in, non-default strategies (activation-diverse sampling, adaptive block planning, LoRA recovery fine-tune). | `calibration_diversity.py`, `adaptive_block_pruning.py`, `post_ofp_lora_finetune.py` |
| `nuwa/pipeline` | Stage protocol, dependency-respecting runner, and the four concrete pipeline stages. | `stage.py`, `runner.py`, `stages/*.py` |
| `dashboard/` | Streamlit research platform: 15 pages plus a backend layer for run discovery, config building, dataset scanning, inference, and report generation. | `app.py`, `backend/*.py`, `pages/*.py`, `components/*.py` |
| `scripts/` | CLI entry points: experiment runner, dashboard launcher, fixture bootstrap. | `run_experiment.py`, `run_dashboard.py`, `bootstrap_fixture_dataset.py` |
| `tests/` | Unit/integration tests, one file per L2–L5 package, matching the module specification 1:1. | `test_*.py` (13 files, ~2,250 lines) |

### 2.3 Module Dependency Graph (Enforced by Convention)

```mermaid
graph TD
    utils --> core
    core --> registry
    registry --> models
    registry --> data
    registry --> cache
    registry --> hardware
    registry --> extensions
    models --> skp
    models --> ofp
    models --> eval
    data --> skp
    data --> ofp
    data --> eval
    cache --> skp
    cache --> ofp
    hardware --> skp
    hardware --> ofp
    skp --> pipeline
    ofp --> pipeline
    eval --> pipeline
    extensions -.->|registers into| registry
    pipeline --> scripts["scripts/run_experiment.py"]
```

`extensions/*` never appears as an import target of `skp/*`, `ofp/*`, or `eval/*` — the dependency arrow is inverted: extensions import `core.interfaces` and `registry`, and register themselves; core algorithm modules simply resolve whatever is registered under a config-supplied key (e.g. `ofp.mlp_target: adaptive`).

---

## 3. Project Structure

### 3.1 Directory Tree (as supplied)

```
.
├── configs/
│   ├── default.yaml
│   ├── experiments/            # 14 experiment YAMLs (deit_base_imagenet_s1..s4, smoke_test, wf_run_*, ...)
│   └── hardware/               # cpu.yaml, rtx3050_4gb.yaml
├── dashboard/
│   ├── app.py
│   ├── assets/style.css
│   ├── backend/                # 9 backend modules (non-UI logic)
│   ├── components/             # 4 shared UI widgets (header, metric_card, chart_theme, run_selector)
│   ├── pages/                  # 15 Streamlit pages
│   └── utils/                  # formatting.py, colors.py
├── docs/                        # architecture, module spec, reproduction audit, forensic analysis reports
├── nuwa/
│   ├── cache/ core/ data/ eval/ extensions/ hardware/ models/ ofp/ pipeline/ registry/ skp/ utils/
│   └── dashboard/               # placeholder package (currently only __pycache__, no source files present)
├── runs/                        # historical experiment output directories (7 experiments, ~30 timestamped runs)
├── scratch/                     # ad-hoc forensic analysis artifacts (CSV + PNG) referenced by docs/scientific_conclusion.md
├── scripts/                     # run_experiment.py, run_dashboard.py, bootstrap_fixture_dataset.py
├── tests/                       # 13 test modules, ~2,250 lines
└── nuwa.egg-info/                # setuptools packaging metadata (editable-install artifact)
```

One structural note verified directly against the filesystem: the codebase references `data/sub_task/imagenet/T*-N.txt` class-list files and a `data/fixtures/imagenet/` synthetic dataset root throughout (`nuwa/data/sub_task.py`, `nuwa/data/fixtures.py`), but **no top-level `data/` directory is present in this snapshot**. This is consistent with those paths being either (a) populated only on the original author's machine (the experiment YAMLs hard-code a Windows path, `C:\Users\Madhusudan\Desktop\ViT\data\fixtures\imagenet\imagenet-mini`), or (b) intentionally excluded from the exported archive because the sub-task files and fixture images are regenerable/user-specific. This is noted here as a factual observation about the supplied tree, not as a defect in the source code itself.

### 3.2 Why Each Top-Level Folder Exists

- **`configs/`** exists to keep every run's parameters in versioned, diffable YAML rather than in code or CLI flags, and to separate hardware-specific knobs (`configs/hardware/`) from experiment-specific ones (`configs/experiments/`) so the same experiment definition can be replayed on different hardware profiles.
- **`nuwa/`** is the installable library (per `nuwa.egg-info/`, it is set up as an editable package) and is the only part of the tree imported by both `scripts/run_experiment.py` and `dashboard/`.
- **`dashboard/`** is deliberately outside the `nuwa/` package — it is a *consumer* of `nuwa`'s public artifacts (`runs/*/metrics.json`, `config.yaml`, checkpoints) and of a handful of `nuwa.*` imports (for inference and dataset scanning), not a producer of pipeline behaviour.
- **`runs/`** is the append-only artifact store; each experiment name maps to a directory containing one sub-directory per UTC timestamp, so re-running the same experiment name never overwrites a previous run.
- **`scratch/`** holds one-off forensic analysis outputs (histograms, scatter plots, CSVs) produced while writing `docs/scientific_conclusion.md` — it is not read by any pipeline code, only by the human-authored markdown reports in `docs/`.
- **`tests/`** mirrors the L2–L5 package layout exactly (one test file per package, e.g. `test_ofp.py`, `test_skp.py`, `test_hardware.py`), which keeps the "did I test the thing I just built" question trivial to answer by filename.

---

## 4. Configuration System

### 4.1 Schema

Configuration is entirely Pydantic-validated (`nuwa/core/config.py`). `NuWaConfig` is the root model, composed of ten typed sub-models:

```mermaid
classDiagram
    class NuWaConfig {
        ExperimentConfig experiment
        ModelConfig model
        DatasetConfig dataset
        SKPConfig skp
        OFPConfig ofp
        LoggingConfig logging
        HardwareConfig hardware
        CacheConfig cache
        PipelineConfig pipeline
        ExtensionsConfig extensions
        derive_rho() NuWaConfig
        resolve_runtime_settings()
        validate_for_run()
        resolved_output_dir() Path
    }
    NuWaConfig --> ExperimentConfig
    NuWaConfig --> ModelConfig
    NuWaConfig --> DatasetConfig
    NuWaConfig --> SKPConfig
    NuWaConfig --> OFPConfig
    NuWaConfig --> HardwareConfig
    NuWaConfig --> CacheConfig
    NuWaConfig --> PipelineConfig
    NuWaConfig --> ExtensionsConfig
```

Each sub-model uses Pydantic `Field` constraints to enforce paper-faithful defaults directly in the type system rather than in downstream `if` checks — for example `SKPConfig.apply_to: Literal["mlp"] = "mlp"` makes any other value a validation error before the config object even exists, and `ExperimentConfig.pruning_rate: float = Field(default=0.40, ge=0.0, lt=1.0)` bounds the pruning rate at the schema boundary.

### 4.2 Loading and Three-Way Merge

`load_config()` (`nuwa/core/config.py`) performs a deterministic three-way deep merge — **default → hardware profile → experiment override**, later values winning (`_deep_merge`) — and only then validates the merged dictionary through `NuWaConfig.model_validate`. The hardware profile is resolved by name (`hardware.profile: rtx3050_4gb`) and searched first under `configs/hardware/<name>.yaml`, falling back to `nuwa/hardware/profiles/<name>.yaml`; an unresolvable profile name raises `FileNotFoundError` listing every profile actually found on disk, rather than a bare "file not found."

After the Pydantic model is constructed, a `model_validator(mode="after")` named `derive_rho` runs automatically: if `ofp.rho` was not set explicitly, it dynamically imports `nuwa.ofp.rho` (to populate `RHO_REGISTRY` without importing the rest of `nuwa.ofp`), resolves the strategy named by `ofp.rho_strategy` (default `"polynomial"`), and computes `rho = strategy(pruning_rate, ofp_config)`. This means `config.ofp.rho` is always populated by the time any other code reads it — no downstream module needs a `None`-check.

### 4.3 Runtime Resolution and Validation

Two further methods on `NuWaConfig` are called, in order, immediately before pipeline execution (`PipelineRunner.run` → `ctx.config.validate_for_run()`):

1. **`resolve_runtime_settings()`** calls `nuwa.data.fixtures.ensure_dataset_available` to resolve or bootstrap `dataset.root`, and — if CUDA is unavailable but the configured hardware profile targets a GPU — logs a warning and demotes the profile to `"cpu"` in place, zeroing the GPU-specific fields (`vram_gb`, `gradient_checkpointing_threshold_gb`) and forcing `default_amp="off"`.
2. **`validate_for_run()`** re-invokes `resolve_runtime_settings()` and then raises `ConfigValidationError` (`nuwa/core/errors.py`) if `dataset.root` is still unset after resolution — this is the single point where "no dataset configured" becomes an actionable, typed error rather than a downstream `FileNotFoundError` inside `ImageFolder`.

### 4.4 Experiment, Hardware, and Extension Configs

Fourteen experiment YAMLs are present under `configs/experiments/`. They range from `smoke_test.yaml` (4 SKP steps, `deit_tiny_patch16_224`, `hardware.profile: cpu`, used for CI-style smoke testing) to the four sub-task sweep configs `deit_base_imagenet_s1.yaml`…`s4.yaml` and a full-run config `deit_base_imagenet_full.yaml`. A family of `wf_run_<epoch>.yaml` files also exists — these are timestamp-named configs, evidently produced by the dashboard's **Experiment Builder**/**Research Workflow** pages (`dashboard/backend/config_builder.py::save_config`) rather than hand-authored, which is consistent with the dashboard's role as a config-generation front-end over the same YAML schema the CLI consumes.

Two hardware profiles are shipped: `rtx3050_4gb.yaml` (`vram_gb: 4.0`, `gradient_checkpointing_threshold_gb: 6.0`, `default_amp: fp16`, `default_calibration_chunk: 16`) and `cpu.yaml` (all GPU-specific fields `null`, `default_amp: "off"`). Both live in `configs/hardware/`; a duplicate copy of the RTX profile also exists at `nuwa/hardware/profiles/rtx3050_4gb.yaml`, and `_resolve_profile_path` in `core/config.py` checks the `configs/hardware/` location first, falling back to the package-bundled copy — a deliberate two-location lookup so profiles can be either project-level (versioned per repo) or package-level (versioned with `nuwa` itself).

---

## 5. Dataset Pipeline

### 5.1 Sub-Task Definition and Integrity Checking

`nuwa/data/sub_task.py::load_sub_task(name, root)` parses a sub-task name such as `"T1-10"`, extracts the expected class count from the numeric suffix (`10`), reads the corresponding `T1-10.txt` file (comma- or newline-delimited integers), and performs two integrity checks before returning a frozen `SubTask` dataclass (`nuwa/core/interfaces.py`): duplicate class IDs raise `SubTaskIntegrityError`, and a parsed count that disagrees with the filename-encoded count also raises `SubTaskIntegrityError`. This directly implements the audit requirement (`docs/reproduction_audit.md` §6.1) that a silently-short sub-task must never produce Table-1-incomparable numbers without an error.

### 5.2 ImageNet Dataset Construction

`nuwa/data/imagenet.py::SubTaskImageFolder` wraps `torchvision.datasets.ImageFolder` and filters its samples down to only the class IDs in a given `SubTask`, while preserving **original** ImageNet-1K label indices (0–999) rather than remapping to a dense `0..|S|-1` label space — a design decision the module docstring ties directly to `docs/reproduction_audit.md` §6.14 ("no index remapping"), since the classifier head itself is never resized and Head Focus operates by suppressing non-target logits, not by using a smaller head.

Because dataset folders may name classes either by raw ImageNet-1K index (`"153"`) or by WordNet synset (`"n01440764"`), `_build_class_mapping` resolves both conventions: numeric folders are used as-is; synset folders are mapped via `timm`'s bundled, offline `ImageNetInfo` table (`_official_synset_to_index`, `@lru_cache(maxsize=1)`); and only if that table is unavailable **and** all 1000 canonical classes are present does the code fall back to alphabetical-ordering equivalence (logged as a `WARNING`, since it is mathematically — not incidentally — equivalent to the canonical mapping only in that specific full-1000-class case). Any folder name that is neither numeric, a known synset, nor eligible for the fallback raises `SubTaskIntegrityError` naming the offending folder.

`build_dataset()` resolves `train`/`val` split directories with an auto-detection fallback (`"validation"` as an alternate name for `val`), then applies a `timm`-matched preprocessing transform resolved and memoized once per model name via `_resolve_transform` (`@lru_cache(maxsize=8)`), using `timm.data.resolve_model_data_config` with a hardcoded fallback (`224×224`, bicubic, ImageNet mean/std) only if `timm` cannot resolve the model's native config.

### 5.3 Calibration Sampling

Sample selection for the OFP calibration set is registry-driven (`SAMPLING_REGISTRY`). The paper-default strategy, `RandomSampling` (`nuwa/data/calibration_sampler.py`), draws `k` indices via a **local** `torch.Generator` seeded from `experiment.seed` — explicitly not the global RNG — so calibration sampling never perturbs the RNG stream consumed elsewhere in the pipeline (e.g. dataloader shuffling, SKP's own dataloader iteration order). A second built-in strategy, `MaxNormSampling`, selects the `k` samples with the largest input L2 norm; this is a same-file sibling, not an `extensions/`-gated strategy, and is exposed via `ofp.sampling: max`.

`nuwa/data/calibration.py::build_calibration_dataloader` is a thin orchestration layer that resolves the sampler from the registry, builds a `torch.utils.data.Subset` over the selected indices, and — critically — **never raises** if the dataset contains fewer than the requested `K` samples (e.g. on the small ImageNet-mini fixture); instead it logs a warning, uses every available sample, and records both `nuwa_calibration_requested` and `nuwa_calibration_used` as attributes on the returned `DataLoader` so the actual count used is always visible in `metrics.json` (`OfpStage._run_impl` reads these attributes into `state.metrics["calibration_samples_requested"/"_used"]`).

### 5.4 Dataloader Construction and Hardware-Aware Defaults

`build_dataloader()` (`nuwa/data/imagenet.py`) auto-resolves `num_workers` (`min(4, os.cpu_count())`) and `batch_size` when either is left `None`: batch size is derived from free CUDA memory (`torch.cuda.mem_get_info()`), rounded down to the nearest power of two and capped at 128, or — on CPU — capped at `min(32, len(dataset))`. An explicit `0` for `num_workers` is always honoured (only `None` triggers auto-detection), which lets a user deliberately force single-process loading for debugging without the auto-resolution logic silently overriding the choice. Deterministic multi-worker shuffling is supported via a seeded `torch.Generator` plus a `seed_worker` `worker_init_fn` that reseeds NumPy/`random` inside each worker process from `torch.initial_seed()`.

### 5.5 Synthetic Fixture Dataset

`nuwa/data/fixtures.py` provides an offline-only bootstrap path so the full pipeline (SKP → OFP → Eval) can execute end-to-end without ImageNet-1K present. `ensure_dataset_available()` resolves `dataset.root` in order of precedence — explicit config value, `NUWA_DATASET_ROOT` environment variable, an already-populated default fixture directory — and, failing all three, calls `bootstrap_imagenet_fixture()` to generate a minimal `train/`/`val` tree with deterministically-coloured synthetic JPEGs (colour derived from `class_id`/`image_idx` so the fixture is reproducible across machines) for every class ID in the active sub-task. This is the mechanism `NuWaConfig.resolve_runtime_settings()` invokes automatically (`bootstrap_if_missing=True`), which is also why a fresh checkout of this repository (lacking the `data/` directory noted in §3.1) is nonetheless runnable out of the box for smoke-testing purposes.

---

## 6. Model Management

### 6.1 The `VitAdapter` Abstraction

Every backbone-specific detail is confined behind the `VitAdapter` `Protocol` (`nuwa/core/interfaces.py`), a structurally-typed (`@runtime_checkable`) interface exposing `.blocks()`, `.embed_dim()`, `.num_patches()`, `.mha(block)`, `.mlp(block)`, `.head()`, `.gflops()`, `.state_dict()`/`.load_state_dict()`. Four dataclasses — `BlockView`, `MhaView`, `MlpView`, `ClassifierView` — carry the actual tensors as **views**, not copies, into the underlying `nn.Module`'s parameters, which is what allows `nuwa/skp` and `nuwa/ofp` to read and (later) mutate weights without either package needing to know it is looking at a `timm` model specifically.

`nuwa/models/adapter.py::BaseVitAdapter` is the concrete ABC that implements the boilerplate shared by any backbone family: `state_dict()`/`load_state_dict()` delegate straight to the wrapped `nn.Module`; `clone()` deep-copies the underlying module and re-wraps it; and `gflops()` computes Eq. 13 by reading shapes off `self.blocks()` and delegating the actual arithmetic to the single authoritative formula in `nuwa/models/flops.py`. Four abstract methods (`_blocks_impl`, `_mha_impl`, `_mlp_impl`, `_head_impl`) are left for a concrete subclass.

### 6.2 `TimmVitAdapter`

`nuwa/models/timm_adapter.py::TimmVitAdapter` is the only file in the codebase aware of `timm`'s concrete attribute layout. Its most notable behaviour is fused-QKV splitting: `timm` DeiT/ViT blocks store `attn.qkv` as a single fused `Linear(d, 3d)`; `_mha_impl` uses `torch.split(attn.qkv.weight, d, dim=0)` (a view operation, not a copy) to expose separate `w_q`/`w_k`/`w_v` tensors matching the `MhaView` contract the rest of the system expects. `_mha_impl` also transparently supports an **already-pruned** attention module (`attn.q_proj`/`k_proj`/`v_proj` instead of a fused `qkv`) via an `is_pruned_attn` branch — this is what lets the same adapter class wrap both the original `V_B` and a structurally-pruned `V_E` produced by `PruningExecutor`, since the latter's blocks use the `PrunedAttention` module defined in `nuwa/ofp/pruning_executor.py` rather than `timm`'s native attention.

Every accessor performs a defensive `hasattr`/`isinstance` check before touching the expected attribute and raises `AdapterCompatibilityError` naming the actual attributes present on failure (e.g. `_blocks_impl` checks `isinstance(self.model.blocks, nn.Sequential)`), which is the concrete mechanism behind the architecture doc's stated goal of "no bare `AttributeError` three frames deep."

### 6.3 Registered Backbones

`nuwa/models/registry_entries.py` registers four backbones into `MODEL_REGISTRY`, each a `functools`-style factory delegating to `TimmVitAdapter.load`: `deit_base_patch16_224`, `deit_small_patch16_224`, `deit_tiny_patch16_224`, `vit_large_patch16_224`. `TimmVitAdapter.load()` itself wraps `timm.create_model()` in a `try/except`, converting any failure into `AdapterCompatibilityError`; an explicit `checkpoint` path that does not exist raises `FileNotFoundError` **before** any GPU allocation happens (fail fast, per the module specification).

### 6.4 GFLOPs — The Single-Owner Formula

`nuwa/models/flops.py` implements Eq. 13 as a set of small, pure functions (`embed_flops`, `head_flops`, `mha_block_flops`, `mlp_block_flops`, `total_flops`) plus `infer_patch_shape()`, which best-effort-extracts the patch embedding convolution's `(in_channels, patch_h, patch_w)` from `model.patch_embed.proj.weight`, falling back to the DeiT/ViT default `(3, 16, 16)` only if that attribute path is absent. The module's docstring states its reason for existing explicitly: both `BaseVitAdapter.gflops()` (measuring the *current* model) and `nuwa/ofp/dimension_planner.py` (which must evaluate a *hypothetical* post-MHA-pruning FLOPs count before MLP planning has even run) call into these same functions, so the two usages structurally cannot drift apart — there is no second, slightly-different GFLOPs formula anywhere else in the codebase.

---

## 7. Complete NuWa Pipeline

### 7.1 Stage Sequence

```mermaid
sequenceDiagram
    participant Runner as PipelineRunner
    participant SKP as SkpStage
    participant HF as HeadFocusStage
    participant OFP as OfpStage
    participant Eval as EvalStage

    Runner->>Runner: HardwareProfile.resolve(config.hardware)
    Runner->>Runner: MODEL_REGISTRY.get(model.name) -> v_b
    Runner->>SKP: run(ctx, state)
    SKP->>SKP: MaskLearner + SkpTrainer.run() (10k steps)
    SKP->>SKP: physically prune MLP by binarized mask -> v_a
    SKP-->>Runner: state.v_a populated
    Runner->>HF: run(ctx, state)
    HF->>HF: apply_head_focus(v_a, sub_task)
    HF-->>Runner: v_a classifier head mutated in place
    Runner->>OFP: run(ctx, state)
    OFP->>OFP: SVDEngine.prune_block per block -> mha_results
    OFP->>OFP: PruningExecutor.execute (MHA only) -> v_a_pruned_mha
    OFP->>OFP: MLP_TARGET_REGISTRY planner -> dimension_plan
    OFP->>OFP: ActivationCollector + FeatureExtractor
    OFP->>OFP: ClosedFormSolver per block -> mlp_plan
    OFP->>OFP: PruningExecutor.execute (MHA + MLP) -> v_e
    OFP-->>Runner: state.v_e populated
    Runner->>Eval: run(ctx, state)
    Eval->>Eval: Evaluator.evaluate(v_b), (v_a), (v_e)
    Eval->>Eval: write prediction_results.json, layer_statistics.json
    Eval-->>Runner: state.metrics populated
    Runner->>Runner: metric_sink.record(run_dir, state.metrics)
    Runner->>Runner: save v_b/v_a/v_e state_dicts to run_dir
```

### 7.2 Stage Contract

Every stage subclasses `BaseStage` (`nuwa/pipeline/stage.py`), which is itself a concrete implementation of the `PipelineStage` Protocol declared in `core/interfaces.py`. `BaseStage.run()` performs four responsibilities uniformly for all four stages, so no individual stage implementation has to:

1. **Dependency verification** — before calling `self._run_impl`, it checks every name in `self.requires` against `state.completed_stages`, raising `StageDependencyError` naming the missing dependency and the stages actually completed so far.
2. **Resource-usage logging** — CPU RSS (`psutil`) and GPU allocated/peak memory are logged at stage start and end, and a `pipeline_timeline` entry (`start_time`, `end_time`, `duration`, `memory_mb`) is recorded into `state.metrics` inside a `finally` block, so timing is captured **even when the stage raises**.
3. **Exception propagation** — the `try/except Exception as e: ... raise e` inside `run()` exists purely to log the exception against the stage name before re-raising; it never swallows it. `PipelineRunner` itself does not catch stage exceptions at all — a mid-pipeline failure aborts the whole run without writing a (misleadingly complete-looking) `metrics.json`.
4. **Completion marking** — `state.completed_stages.add(self.name)` only executes after `_run_impl` returns successfully.

`get_cache_key()` on `BaseStage` builds a content-addressed cache key from exactly the config fields each stage declares via its `config_fingerprint_fields` property (e.g. `SkpStage` declares `("skp", "model")`; `OfpStage` declares `("ofp", "model")`), traversing dot-separated config paths (`_get_config_value`) and serialising Pydantic sub-models recursively (`_serialize_config_value`) before hashing — this is the concrete mechanism ensuring a stage's cache key is provably tied to only the configuration it actually reads.

### 7.3 Topological Ordering

`PipelineRunner._topological_sort()` performs an iterative DFS over each stage's `.requires` tuple, using a three-colour visited map (`0=unvisited, 1=visiting, 2=visited`) to detect cycles; a cycle raises `PipelineConfigError` naming the exact cycle path (e.g. `"skp -> ofp -> skp"`). Crucially, **the sort order is independent of the order stages are listed in `pipeline.stages`** — moving `eval` to the front of the YAML list would have no effect, since `EvalStage.requires = ("ofp",)`, `OfpStage.requires = ("head_focus",)`, and `HeadFocusStage.requires = ("skp",)` chain the four default stages into a strict total order regardless of listing order.

### 7.4 Model Snapshot Persistence

At the end of `PipelineRunner.run()`, the state_dicts of whichever of `v_b`/`v_a`/`v_e` are populated are saved directly to the run directory (`v_b_model.pth`, `v_a_model.pth`, `v_e_model.pth`) via a locally-defined `_save_model` helper, wrapped in a `try/except` that only logs a warning on failure rather than failing the whole run — this is deliberately treated as a "nice to have for the dashboard's Inference Studio," not a correctness requirement of the experiment itself (contrast with `metrics.json`, whose write failure in `JsonMetricSink.record` **does** propagate).

---

## 8. Self-Knowledge Purification (SKP)

### 8.1 Purpose

SKP learns, per MLP block, a continuous mask `M ∈ R^{e_l}` and a scalar control factor `beta`, such that a differentiable top-k binarization of `M` (parameterised by `sigmoid(beta)`) selects which of the block's `e_l` hidden neurons survive. Training proceeds by ordinary backpropagation of the classification loss through a straight-through estimator, freezing every other backbone parameter.

### 8.2 `TopKBinarizer` — the STE Primitive

`nuwa/skp/binarizer.py::TopKBinarizer(torch.autograd.Function)` implements the forward/backward pair in isolation from the rest of SKP:

- **Forward:** casts `M` and `beta` to `fp32` internally regardless of ambient AMP dtype (an explicit design decision documented in the module, since top-k thresholding on fp16-rounded values could non-deterministically flip mask membership near ties); computes `k = floor(sigmoid(beta) * numel(M))`, clamps `k` to `[0, numel(M)]`; if `k >= numel`, returns an all-ones mask; if `k == 0`, returns an all-zero mask (both degenerate cases handled without raising, since they are valid points on the optimisation trajectory); otherwise uses `torch.topk(..., largest=True, sorted=False)` and `scatter_` to build the binary mask.
- **Backward:** implements the straight-through estimator exactly — `grad_M = grad_output` (gradient passes straight through the non-differentiable top-k op), and `grad_beta = sum(grad_output * M_bin)` (accumulated in `fp32` for stability, then cast back to `grad_output`'s dtype).

**Cross-check against `docs/NuWa_Module_Specifications.md`:** the module specification for `binarizer.py` states `k = ceil(sigmoid(beta) * numel(M))`, while the shipped implementation (and its diagnostics-module mirror in `nuwa/skp/diagnostics.py::_layer_stats`, which explicitly comments "matches binarizer forward") both use `math.floor`. This is a genuine, verifiable discrepancy between the design specification and the implementation; the implementation is internally self-consistent (the diagnostics module was written to match the binarizer, not the other way around), so it does not produce an inconsistent pipeline, but it means the design doc's rounding convention was not what was ultimately implemented. This is flagged here as a documentation/implementation drift rather than a functional bug.

### 8.3 `MaskLearner`

`nuwa/skp/mask_learner.py::MaskLearner(nn.Module)` owns the `nn.ParameterDict`s `masks` and `betas`, one entry per block index, initialised to all-ones (`skp.mask_init: "ones"`) and `beta_init` (default `5.0`) respectively. `install_hooks()` registers a `_MaskedMlpHook` forward hook on each block's `MlpView.activation` module (i.e., directly on the GELU module inside `timm`'s MLP, the same accessor `ActivationCollector`/`FeatureExtractor` later reuse in OFP), multiplying its output by the top-k-binarized mask — this is the runtime realisation of Eq. 4 (masked MLP forward), applied **post-activation, pre-`W_2`**. Hook installation is idempotent (`if self._hooks: return self._hooks`) and `remove_hooks()` clears the handle list, so a `MaskLearner` can be safely reused across a checkpoint-resume without double-registering hooks.

`MaskLearner` explicitly guards `config.apply_to != "mlp"` with `NotImplementedError`, even though `SKPConfig.apply_to` is already a `Literal["mlp"]` at the Pydantic level — a defence-in-depth check for any caller (extensions, tests) that constructs `SKPConfig` programmatically, bypassing YAML validation.

### 8.4 `SkpTrainer` — the Optimisation Loop

`nuwa/skp/trainer.py::SkpTrainer.run()` is the orchestration responsibility, deliberately separated from parameter ownership (`MaskLearner`) and from the binarization math (`TopKBinarizer`). Its responsibilities, in execution order:

1. **Cache check** — computes a cache key from `self.adapter.name`, a fixed set of SKP hyperparameters, and `cache_context` (seed, sub-task, checkpoint path); on a cache hit, deserialises a previously-trained `AnchorModelResult` and returns immediately, skipping the entire training loop.
2. **Parameter freezing** — every parameter of the underlying model is set to `requires_grad = False`; only `MaskLearner`'s mask and beta parameters are re-enabled.
3. **Optimizer construction** — `torch.optim.AdamW` with two parameter groups: masks at `lr_mask` (default `1e-3`) with the configured `weight_decay` (default `0.05`), and betas at `lr_beta` (default `0.1`) with **`weight_decay=0.0` explicitly**. The code comment attached to this line is significant: it documents an empirically-discovered failure mode — applying weight decay to `beta` causes it to collapse from `beta_init=5.0` toward `0.0` as soon as task loss vanishes (observed by the implementer to happen around step 100–200 on a small calibration set), yielding `sigmoid(beta) → 0.5` and roughly 50% neuron pruning instead of the paper's reported ~22.61% anchor pruning rate. This is recorded in the code as a corrective deviation from a naive reading of "AdamW with `weight_decay=0.05`" applied uniformly.
4. **AMP/GradScaler setup** — `torch.cuda.amp.GradScaler` is only constructed when `hardware_plan.amp_dtype == torch.float16` **and** running on CUDA (bf16 does not need loss scaling).
5. **Gradient checkpointing** — enabled via `adapter.set_grad_checkpointing(True)` (or `adapter.model.set_grad_checkpointing`) if `hardware_plan.gradient_checkpointing` is `True`, wrapped in its own `try/except` so an adapter lacking this method degrades silently (logged at DEBUG) rather than failing the run.
6. **Checkpoint-resume** — if `run_dir/skp_checkpoints/` contains `step_*.pt` files, the highest-numbered checkpoint is loaded (masks, betas, optimizer state, loss curve), and training resumes from `start_step` rather than restarting — the concrete implementation of the architecture doc's "a crash mid-SKP loses progress" risk mitigation.
7. **Training loop** — for `skp.steps` iterations (10,000 by default), pulls a batch (re-creating the dataloader iterator on `StopIteration`), forwards under `autocast` if `amp_dtype` is set, computes `nn.CrossEntropyLoss()` against **original** 1000-way ImageNet labels (not a remapped |S|-way head, per audit §6.2), checks for NaN/Inf loss (`TrainingDivergenceError` with the last 10 loss values if triggered), and steps the optimizer (via `GradScaler` if in use). A CUDA OOM `RuntimeError` is caught and re-raised as `HardwareBudgetExceededError` with the current AMP/checkpointing settings embedded in the message.
8. **Diagnostics** — every `skp.diag_every` steps (default 500; `0` disables), `log_beta_snapshot`/`append_csv_rows` (`nuwa/skp/diagnostics.py`) are invoked, and checkpoints are written every `skp.eval_every` steps.
9. **Finalisation** — hooks are removed, the final state_dict and binarized masks are captured into an `AnchorModelResult`, `log_neuron_retention_table` prints a final per-layer retention table plus a uniformity/early-late-bias analysis, and the result is written to cache.

### 8.5 Physical Pruning of the Anchor Model

The masks learned by `SkpTrainer` are **soft** during training (a hook multiplying activations). `SkpStage._run_impl` (`nuwa/pipeline/stages/skp_stage.py`) performs the **structural** conversion to a genuinely smaller model afterward: for each block, `keep_indices = torch.where(mask > 0.5)[0]` is computed from the binarized mask, and new, smaller `nn.Linear` modules are constructed for `fc1` (row-selected) and `fc2` (column-selected), replacing the block's MLP layers in place. This mirrors — but does not literally share code with — the equivalent structural-surgery logic in `nuwa/ofp/pruning_executor.py`; both design docs (`NuWa_Module_Specifications.md`) explicitly flag this duplication as a candidate for extraction into a shared `StructuralPruner` utility, deliberately deferred until a second real call site existed (which it now does — see §19.4).

### 8.6 Diagnostics Module

`nuwa/skp/diagnostics.py` is explicitly documented as **instrumentation only** — it has zero effect on gradient flow or model weights. `log_beta_snapshot()` computes, per layer, mean/min/max beta, mean `sigmoid(beta)`, the implied `k` (neurons retained) using the same floor-based formula as the binarizer, and mask sparsity; `append_csv_rows()` appends one row per layer per snapshot to `run_dir/skp_beta_evolution.csv` (creating the header only on first write, so the file survives checkpoint-resume restarts); `log_neuron_retention_table()` runs once at the end of training and additionally computes a **uniformity classification** (`UNIFORM` / `MILDLY LAYER-AWARE` / `STRONGLY LAYER-AWARE`, thresholded on the standard deviation of per-layer retention percentages) and an **early-vs-late bias** classification (comparing the mean retention of the first half of blocks against the second half).

---

## 9. Head Focus

### 9.1 Purpose and Placement

Head Focus (`nuwa/skp/head_focus.py::apply_head_focus`) implements the paper's non-target-class suppression as a single, one-shot, in-place mutation of the classifier head — deliberately **not** implemented as a learned/optimised step (unlike SKP's mask training), and therefore not folded into `SkpTrainer`. It is invoked by its own pipeline stage, `HeadFocusStage` (`nuwa/pipeline/stages/head_focus_stage.py`), which `requires=("skp",)` and runs immediately after SKP, before OFP.

### 9.2 Implementation

Given a `VitAdapter`'s `ClassifierView` (weight `∈ R^{C×d}`, bias `∈ R^{C}`) and a `SubTask`'s `class_ids`, `apply_head_focus`:

1. Validates every target class ID is within `[0, num_classes)` **before mutating anything** — a fail-before-partial-mutation guard, since a half-mutated classifier head would be a worse failure mode than an unmutated one (it would fail silently-differently on a re-run).
2. Computes `non_target_indices` as the set complement of `class_ids` against `range(num_classes)`.
3. Under `torch.no_grad()`, zeroes `head.weight[non_target_indices]` and sets `head.bias[non_target_indices] = non_target_bias` (default `-1e9`, matching `SKPConfig.non_target_bias`).

Target-class rows and biases are left completely untouched. The operation is idempotent by construction (re-applying it to an already-mutated head simply re-zeros already-zero rows and re-assigns the same bias value).

### 9.3 Gating

`HeadFocusStage._run_impl` checks `ctx.config.skp.head_focus` (a boolean, default `True`) and only calls `apply_head_focus` if it is set; if disabled, it logs an explicit `INFO` line stating that head focus was skipped by configuration — the stage still executes and is still marked `completed_stages`, so a reviewer reading `experiment.log` sees a deliberate no-op rather than inferring the stage simply didn't run.

### 9.4 A Documented Metric Artifact Caused by Head Focus

`docs/reproduction_and_novelty.md` and `docs/scientific_conclusion.md` document a specific, verified numerical side effect of Head Focus that is directly relevant to interpreting this project's own evaluation metrics: on small sub-tasks (e.g. `S1`, 10 target classes out of 1000), the `-1e9` bias assigned to the 990 non-target logits dominates the Frobenius norm of the full logit vector (`‖logits‖_F ≈ sqrt(990 × (10^9)^2) ≈ 3.14×10^9`), which artificially deflates any *relative* Frobenius-error metric computed against that norm to a value below `1e-6` — an artifact of the suppression constant, not evidence that `v_a` and `v_e` logits are nearly identical. The same two documents report that, on the full 1000-class evaluation (no Head Focus suppression applied), the true relative Frobenius error between `v_a` and `v_e` logits is **122.30%** (mean logit L2 perturbation of 30.457 against a mean `v_a` logit L2 norm of 24.903). This is recorded here as a documented finding of the project's own forensic analysis, not an inference drawn independently by this report.

---

## 10. Optimization-based Fast Pruning (OFP)

OFP is the second pipeline stage family, orchestrated end-to-end by `OfpStage._run_impl` (`nuwa/pipeline/stages/ofp_stage.py`). It has two structurally distinct sub-phases — MHA compression via SVD, then MLP compression via activation-ranked neuron selection plus a closed-form least-squares solve — connected by an intermediate "MHA-pruned-only" model copy (`state.v_a_pruned_mha`) used purely to collect calibration activations from the *post-MHA-pruning* computation graph (since MLP neuron importance should be measured against the model as it will actually run downstream of the already-pruned attention layers, not against the original `v_a`).

### 10.1 The Energy Schedule — `rho.py`

`nuwa/ofp/rho.py::PolynomialRho` (`RHO_REGISTRY["polynomial"]`) implements the paper's cubic energy-retention polynomial:

```
rho(alpha) = -0.41*alpha^3 + 0.14*alpha^2 - 0.03*alpha + 1.0
```

evaluated once by `NuWaConfig.derive_rho()` at config-load time and stored as `config.ofp.rho`, a plain float consumed by `SVDEngine`. Extracting this into its own `Strategy`-conforming class (rather than an inline formula inside `svd_engine.py`) is exactly the seam that would let an extension substitute an alternative energy schedule via `ofp.rho_strategy`, without touching any SVD code.

### 10.2 SVD Engine — MHA Compression

`nuwa/ofp/svd_engine.py::SVDEngine.prune_block(mha, rho)` is the most mathematically dense module in the codebase. Its structure is a three-pass per-block algorithm:

**Pass 1 — per-head SVD.** For each of `num_heads` heads, the bias-augmented `W_QK` matrix is formed as `[W_Q_h; b_Q_h]^T @ [W_K_h; b_K_h]` (concatenating a bias column, per audit §6.7-adjacent bias-handling), and similarly for `W_VO`; `_run_svd()` runs `torch.linalg.svd` in **fp64 on CPU** (an explicit, unconditional design choice — SVD is never attempted in the ambient AMP dtype nor on GPU by default — with a regularised retry (`work + eps`) on `torch.linalg.LinAlgError`).

**Pass 2 — shared per-layer rank selection (Eq. 9).** This is the module's most carefully-documented piece of numerical fidelity: Eq. 9 defines the retained-energy ratio at candidate rank `k` as the **average across all heads in the layer** of each head's own cumulative sigma-squared energy ratio, not a per-head-independent threshold. `_layer_truncation_rank()` implements this directly — stacking each head's cumulative-energy-ratio curve, averaging across heads, then finding the smallest `k` at which the *averaged* curve first reaches `rho`, floor-aligned to `ofp.align_to` (default 8). A single shared rank (`r_qk_aligned`, `r_vo_aligned`) is then applied to **every** head in the layer during reconstruction — every head is truncated to the same width, even though its own energy profile differs from its neighbours. A lower-level single-head primitive, `_truncation_rank()`, is retained in the module as a standalone, independently-testable utility, but `prune_block` uses the multi-head `_layer_truncation_rank` for actual reconstruction, with an in-code comment explaining exactly why the two are not interchangeable for multi-head layers.

**Pass 3 — reconstruction.** Each head's `W_Q'`/`W_K'` are reconstructed from the truncated `U√S` / `√S·V^T` factors, with an **additional `sqrt(r/head_dim)` scale factor applied to the Q branch only** — the module docstring flags this explicitly as an asymmetry that "must not be corrected by a future maintainer without re-reading" the relevant audit section, since the V/O branch receives no equivalent scaling. Bias vectors are recovered by slicing off the augmented bias column before recombining. All heads are concatenated back along the appropriate dimension to form the layer's new `w_q`/`w_k`/`w_v`/`w_o` (and biases), and a `retained_energy` ratio (total retained sigma-squared energy over total original) is recorded per block for later reporting (`state.metrics["layer_details"]`).

### 10.3 Dimension Planner — MLP Budget Allocation

`nuwa/ofp/dimension_planner.py` implements Algorithm 1 / Eq. 10 / Eq. 33. `_compute_mlp_target_sum()` derives the total number of MLP neurons that must be removed (`target_sum`) by taking the model's overall GFLOPs budget at the configured `pruning_rate`, subtracting the (already-computed, from `mha_results`) post-SVD MHA FLOPs, the patch-embedding FLOPs, and the classifier-head FLOPs, and converting the residual FLOPs budget into a neuron count via `2*N*d` per neuron.

`enforce_sum_constraint()` is the shared Eq. 33 utility: given `target_sum`, per-block `base_dims`, and an alignment multiple, it either divides evenly (uniform case, no `weights` argument) or proportionally (weighted case), floor-aligns each block to `align_to`, and then runs `_adjust_to_target_sum()` — a greedy increment/decrement loop that nudges individual blocks up or down in `align_to`-sized steps until the **global** sum matches `target_sum` exactly, raising `PruningBudgetError` if no valid adjustment exists (e.g. every block is already at its aligned minimum). This function is explicitly shared — imported directly by `nuwa/extensions/adaptive_block_pruning.py` — rather than duplicated, matching the module specification's stated intent that "this is exactly the kind of logic that must not be copy-pasted between the default and adaptive planner."

Two planners are registered under `MLP_TARGET_REGISTRY`: `UniformMlpPlanner` (`"uniform"`, the paper-default — equal weights) and `ProportionMlpPlanner` (`"proportion"` — weights proportional to each block's current, i.e. pre-pruning, width). A third, `AdaptiveBlockPlanner` (`"adaptive"`), lives in `nuwa/extensions/adaptive_block_pruning.py` and is only registered when `extensions.enabled` names it.

### 10.4 Activation Collection and Feature Extraction

Two structurally similar but semantically distinct collectors both hook the same accessor point (`block.mlp.activation`, i.e. the GELU module) as `MaskLearner` uses during SKP:

- **`ActivationCollector`** (`nuwa/ofp/activation_collector.py`) accumulates `|activation|.sum(dim=(0,1))` per block across up to `K` calibration images (chunked via `hardware.max_calibration_chunk`), producing a scalar-per-neuron importance score `a^(l) ∈ R^{e_l}` used purely for ranking which neurons to keep.
- **`FeatureExtractor`** (`nuwa/ofp/feature_extractor.py`) retains the **full** post-activation feature matrix `H^(l) ∈ R^{K·N × e_l}`, immediately moving each chunk to CPU (`.detach().cpu()`) to avoid VRAM accumulation, since a single block's full feature matrix for `K=128` images at `N=197` tokens is on the order of hundreds of MB in fp32. `MemoryError`/`RuntimeError` during this transfer is converted to `HardwareBudgetExceededError` naming the config knobs (`ofp.calibration_samples`, `hardware.max_calibration_chunk`) a user could reduce.

Neuron *selection* (`torch.topk` on the `ActivationCollector` scores, per block, to the planner's target width) happens in `OfpStage._run_impl` itself, not inside either collector class — keeping "how many neurons to keep" (the planner's decision) and "which specific neurons rank highest" (the collector's measurement) as separately-owned concerns.

### 10.5 Closed-Form Solver — MLP `W_2'` Reconstruction

`nuwa/ofp/closed_form_solver.py` registers three strategies under `W2_STRATEGY_REGISTRY`:

- **`ClosedFormSolver` (`"optimize"`, the paper default)** delegates to `_closed_form_solve_direct()`, which computes `W_2' = (H @ W_2^T)^T @ pinv(H_r)^T` entirely in **fp64 on CPU**, using `torch.linalg.pinv` on `H_r` directly rather than forming the Gram matrix `H_r^T H_r` — the module explains that this avoids squaring `H_r`'s condition number, which matters in practice because `H_r` (calibration activations) is frequently rank-deficient or ill-conditioned (near-duplicate or saturated GELU outputs). A `torch.linalg.LinAlgError` triggers a single regularised retry (`H_r + eps`).
- **`PruneW2Solver` (`"prune"`)** is a trivial baseline — column-selects `W_2` by the retained indices with no reconstruction — useful as an ablation reference for how much the closed-form solve actually helps.
- **`CompensateW2Solver` (`"compensate"`)** explicitly forms the Gram matrix and applies Tikhonov (ridge) regularisation before inverting, falling back to `torch.linalg.lstsq` if `pinv` still fails even after regularisation.

`build_w2_solver(config)` resolves the configured strategy (`ofp.w2_strategy`, default `"optimize"`) from the registry, so `OfpStage` never branches on strategy name directly.

### 10.6 Pruning Executor — Structural Assembly

`nuwa/ofp/pruning_executor.py::PruningExecutor.execute()` is the only OFP module that mutates model **structure** (as opposed to `HeadFocus`, which mutates only values). For each block, if MHA results are present, it constructs four new, differently-shaped `nn.Linear` layers (`q_proj`, `k_proj`, `v_proj`, `proj`) and assembles them into a purpose-built `PrunedAttention(nn.Module)` — a hand-written multi-head attention implementation supporting **per-head-varying** projection widths (`head_dim_qk`/`head_dim_vo` as lists, not a single int), since `timm`'s native fused-QKV attention module assumes uniform head dimensions. If an MLP plan is present for the block, `fc1` is row-selected and `fc2` is replaced wholesale by the closed-form solver's `w2_prime`. Assembly happens on a configurable `assemble_on` device (CPU by default) specifically to avoid a transient VRAM spike from holding both the original and the newly-allocated smaller tensors simultaneously on a 4 GB card; the model is moved back to its original device only after all blocks are reconstructed.

`OfpStage` calls `PruningExecutor.execute()` **twice** with different arguments: once with only `mha_results` (empty `mlp_plan={}`) to produce the intermediate `v_a_pruned_mha` used for calibration, and once with both `mha_results` and the completed `mlp_plan` to produce the final `v_e`.

---

## 11. Evaluation Pipeline

### 11.1 `Evaluator`

`nuwa/eval/evaluator.py::Evaluator.evaluate()` is deliberately **model-agnostic** — it accepts any `VitAdapter` and is called three times per experiment (once each for `v_b`, `v_a`, `v_e`), matching the audit requirement that Table-1-style comparisons need base/anchor/pruned accuracy reported together. Per batch, it computes Top-1 and Top-5 accuracy (comparing directly against original ImageNet label indices — no `|S|`-way remap), wall-clock inference latency (`time.perf_counter()`, CUDA-synchronized when applicable), throughput (images/sec), and peak GPU memory (`torch.cuda.max_memory_allocated`). Parameter count and model size in MB are computed by summing over `model.parameters()`/`model.buffers()`. An empty test split raises `ValueError` rather than silently reporting a `NaN` accuracy.

`EvalResult` (a frozen dataclass) carries nine fields beyond the paper's minimum requirement (`top1_accuracy`, `gflops`, `num_samples`): `top5_accuracy`, `num_params`, `model_size_mb`, `latency_ms`, `throughput`, `peak_gpu_mem`, `compression_ratio`, `pruning_ratio` — the last two default to `1.0`/`0.0` and are actually computed downstream in `EvalStage`, not inside `Evaluator` itself, since compression ratio is only meaningful relative to a **baseline** parameter count that `Evaluator` (being called once per model) does not itself have visibility into across calls.

### 11.2 `EvalStage` — Cross-Model Attribution

`nuwa/pipeline/stages/eval_stage.py::EvalStage._run_impl` builds a single shared test dataloader (evaluating on **all** available validation images for the sub-task's classes — never a subset), then runs `Evaluator` against `v_b`, `v_a`, and `v_e` in turn, computing `compression_ratio = base_params/params` and `pruning_ratio = 1 - params/base_params` relative to `v_b`'s parameter count via a local `record_metrics()` closure. Every result is written twice into `state.metrics` — once as a namespaced dict (`state.metrics["v_e"] = {...}`) and once as flattened, prefix-qualified scalar keys (`state.metrics["v_e_top1_accuracy"]`, etc.) — a deliberate redundancy that trades a small amount of metrics.json size for making both "give me the whole v_e block" and "give me just this one number" equally convenient for downstream consumers (notably the dashboard's comparison and reporting pages).

Beyond raw metrics, `EvalStage` performs an explicit **stage-wise accuracy attribution** entirely from already-computed `EvalResult`s (no extra forward passes): it computes the Top-1/Top-5 accuracy drop attributable to the SKP stage (`v_b → v_a`) versus the OFP stage (`v_a → v_e`) versus the full pipeline (`v_b → v_e`), the corresponding GFLOPs and parameter reduction percentages for each stage, and a "dominant stage" classification (whichever of SKP/OFP contributes the larger share of the total Top-1 drop) — all logged in a formatted table and also persisted into `state.metrics["stage_accuracy_analysis"]`.

Finally, `EvalStage` captures three dashboard-facing artifacts directly during the evaluation forward passes (no separate re-inference pass): per-image top-5 predictions for all three models (`prediction_results.json`), per-block parameter counts, attention/MLP dimension before-and-after, energy-retained, and reconstruction-error (`layer_statistics.json`, sourced from `state.metrics["layer_details"]` computed earlier in `OfpStage`), and the accumulated `pipeline_timeline` dict written to both `runtime_statistics.json` and `memory_statistics.json` (both files currently contain identical content — see §20).

---

## 12. Dashboard Implementation

### 12.1 Entry Point and Global Chrome

`dashboard/app.py` is the Streamlit entry point (`streamlit run dashboard/app.py`). It sets global page configuration, injects `dashboard/assets/style.css` plus Google Fonts (Inter, JetBrains Mono) for a consistent visual theme, renders a branded sidebar, and shows a landing hero with quick-navigation cards to five key pages (Home, Dataset Explorer, Experiment Builder, Live Monitor, Research Workflow) plus a live system-status strip (GPU name, CUDA version, RAM, PyTorch version) sourced from `dashboard/backend/system_info.py::get_system_info()`.

### 12.2 Backend Layer (Non-UI Logic)

The `dashboard/backend/` package cleanly separates business logic from Streamlit rendering, so every page imports backend functions rather than embedding logic inline:

- **`paths.py`** centralises every filesystem location the dashboard touches (`runs_root()`, `configs_root()`, `sub_task_root()`, `cache_root()`, plus a dashboard-private metadata area `.nuwa_dashboard/` for saved reports, custom sub-task files, and per-run UI metadata).
- **`experiment_store.py`** discovers runs (`discover_runs()`), builds `RunInfo`/`RunData` value objects, loads a run's `metrics.json`/`config.yaml`/`provenance.json` (`load_run()`), loads `prediction_results.json`, computes summary statistics across all discovered runs, and builds a comparison `pandas.DataFrame` across multiple runs (`build_comparison_dataframe()`). It also supports run lifecycle operations — `save_run_metadata`, `delete_run`, `rename_run`.
- **`config_builder.py`** is the dashboard's config-authoring layer: `build_config_dict()` assembles a full YAML-shaped dict from UI widget state, `validate_config()` returns a list of human-readable validation warnings, `save_config()` writes it to `configs/experiments/`, and `estimate_runtime()`/`estimate_gpu_memory()` provide rough pre-flight estimates (likely heuristic, given SKP's step count and model size) before a user commits to launching a potentially multi-hour run. `get_available_models()`/`get_available_hardware_profiles()` introspect the actual registries/profile directories rather than hardcoding the list shown in the UI.
- **`dataset_scanner.py`** discovers and characterises ImageNet-style directory trees (`scan_dataset()`, `discover_datasets()`), resolving synset/numeric class names to human-readable labels via the same `timm`-backed `ImageNetInfo` mechanism used by `nuwa/data/imagenet.py` (kept as an independent implementation in the dashboard package rather than importing `nuwa.data.imagenet` directly, since the dashboard needs richer per-class metadata — names, not just canonical indices — for display purposes).
- **`inference_engine.py`** loads a model for ad-hoc single-image inference (`load_model_for_inference`, `load_model_from_checkpoint`), preprocesses uploaded images to match a chosen backbone's expected input, runs inference, and computes Grad-CAM saliency maps (`compute_gradcam`, `overlay_gradcam`) using forward/backward hooks on a target convolutional/attention layer — this is what powers the **Inference Studio** page.
- **`log_parser.py`** parses `experiment.log` files to reconstruct a stage timeline (`parse_timeline_from_log`) independently of the structured `pipeline_timeline` metrics dict, which is useful for older runs or runs that crashed before `metrics.json` was written.
- **`paper_benchmarks.py`** stores the paper's own published Table-1-style reference numbers and provides `compare_with_paper()` to compute the delta between a given run's metrics and the corresponding paper-reported value — this is the backend for the **Paper Comparison** page.
- **`report_builder.py`** generates the dashboard's exportable reports in four formats (`generate_markdown_report`, `generate_html_report`, `generate_csv_report`, `generate_json_report`), all built from a single `RunData` object so the four formats cannot drift apart in content.
- **`process_manager.py`** manages a background experiment subprocess: `launch_experiment()` spawns `python scripts/run_experiment.py --config <path>` via `subprocess.Popen`, a daemon thread (`_start_log_reader`) drains its stdout into a bounded `deque` (`MAX_LOG_LINES=1000`) under a module-level lock so live logs survive Streamlit's rerun-on-interaction model, `get_current_stage()`/`get_stage_progress()` parse the live log tail for stage-transition keywords and a `"Step X / Y"` pattern to estimate progress, and `kill_process()` terminates (then force-kills after a 5-second grace period) a running experiment.
- **`system_info.py`** reports live GPU/CUDA/RAM/PyTorch details for the status strip and for pre-flight hardware-fit estimation.

### 12.3 Shared Components

`dashboard/components/` holds four small, reusable UI building blocks imported across multiple pages: `header.py` (page title/breadcrumb rendering), `metric_card.py` (a styled KPI tile), `chart_theme.py` (a shared Plotly/Altair colour and typography theme so every page's charts look consistent), and `run_selector.py` (a reusable run-picking widget backed by `experiment_store.discover_runs()`).

### 12.4 Pages

Fifteen Streamlit pages live under `dashboard/pages/`, each a self-contained script (Streamlit's multipage convention). By purpose:

| Page | Role |
|---|---|
| `Home.py` | Landing dashboard: recent runs, summary KPIs across all discovered experiments. |
| `Dataset_Explorer.py` | Browse/scan ImageNet-style dataset roots, inspect class distributions and sample counts. |
| `Experiment_Builder.py` | Form-driven construction and validation of a new experiment YAML (wraps `config_builder.py`). |
| `Research_Workflow.py` | A ten-step (`wf_step` 0–9) guided wizard spanning system check → model/dataset selection → sub-task creation → config validation → launch and live monitoring → results comparison → metrics visualisation and report export, i.e. an end-to-end guided path through the same capabilities exposed piecemeal on other pages. |
| `Live_Monitor.py` | Real-time view of a running experiment subprocess (stage, progress, live log tail), backed by `process_manager.py`. |
| `SKP_Analysis.py` | Beta-evolution and loss-curve visualisation sourced from `skp_beta_evolution.csv` and `metrics.json["skp_loss_curve"]`. |
| `Head_Focus.py` | Visualises target-class suppression: which logits were zeroed/biased and the effect on classifier behaviour. |
| `OFP_Analysis.py` | SVD energy-retention and MLP reconstruction-error visualisation, sourced from `layer_statistics.json`/`layer_details`. |
| `Pipeline_Analysis.py` | Stage-by-stage timing, memory, and accuracy-drop breakdown, sourced from `pipeline_timeline` and `stage_accuracy_analysis`. |
| `Layer_Explorer.py` | Per-block, per-layer drill-down (original vs. pruned attention rank/MLP width, parameter counts, compression ratio). |
| `Model_Evaluation.py` | Detailed `v_b`/`v_a`/`v_e` metric comparison (accuracy, GFLOPs, latency, throughput, memory). |
| `Experiment_Comparison.py` | Cross-run comparison table/chart, backed by `build_comparison_dataframe()`. |
| `Paper_Comparison.py` | Run-vs-paper-Table-1 delta view, backed by `paper_benchmarks.py`. |
| `Research_Analytics.py` | Aggregate, cross-run statistical analysis (likely the dashboard-native counterpart to the forensic `docs/scientific_conclusion.md` analysis). |
| `Inference_Studio.py` | Ad-hoc single-image inference against any saved model checkpoint, with Grad-CAM overlay. |
| `Report_Generator.py` | UI wrapper over `report_builder.py`'s four export formats. |
| `Settings.py` | Dashboard-level preferences/configuration (paths, defaults). |

### 12.5 Session State and Process Management

Because Streamlit re-executes the entire page script on every user interaction, long-running state (the active experiment subprocess, its accumulated log buffer, its status) cannot live in ordinary Python locals — `process_manager.py` instead uses **module-level globals guarded by a `threading.Lock`** (`_ACTIVE_PROCESS`, `_PROCESS_LOGS`, `_PROCESS_STATUS`), which persist across Streamlit reruns within the same server process (as opposed to `st.session_state`, which is scoped per browser session and would not survive the same way for a background OS process shared across a user's interactions).

### 12.6 Experiment Discovery

`experiment_store.discover_runs()` walks `runs/<experiment_name>/<timestamp>/` and constructs a `RunInfo` per timestamped directory, tolerant of partially-complete runs (a run directory with only `config.yaml` and `provenance.json` but no `metrics.json` yet is still discoverable, e.g. while it is actively running) — this is what allows `Live_Monitor.py` and `Home.py` to show in-progress runs alongside completed ones.

---

## 13. Logging System

### 13.1 Foundation

`nuwa/utils/logging.py::setup_logging(level, log_to_file, log_file)` configures the Python root logger once per `ExperimentContext` construction: it clears any existing handlers, sets the level from `LoggingConfig.level` (default `INFO`), and attaches a console `StreamHandler` (always) plus a `FileHandler` writing to `run_dir/experiment.log` (only if `log_to_file` is true, the default). A single shared formatter (`%(asctime)s | %(levelname)s | %(name)s | %(message)s`) is used for both handlers, so console and file output are identical in structure.

### 13.2 Structured Stage Logging

`BaseStage.run()` (§7.2) logs `"Stage started: %s"`/`"Stage completed: %s"` lines carrying device, CPU/GPU memory, elapsed duration, and (for `skp`/`ofp`/`eval`) a computed throughput figure. This gives `experiment.log` a grep-able structure without introducing a second logging framework or a custom `LoggerAdapter` — plain `logging.info()` calls with consistent message templates.

### 13.3 Domain-Specific Diagnostics

Two subsystems add their own structured logging beyond the generic stage wrapper: `nuwa/skp/diagnostics.py` (per-layer beta/retention snapshots plus the final retention table, §8.6) and `nuwa/pipeline/stages/eval_stage.py` (the stage-wise accuracy attribution table, §11.2). Both are pure-logging additions with no side effect on model state, keeping the "instrumentation never touches gradients or weights" invariant explicit in `diagnostics.py`'s module docstring consistent across the codebase.

### 13.4 Metric Emission

`JsonMetricSink.record()` (`nuwa/pipeline/runner.py`) both writes `run_dir/metrics.json` and emits one `logger.info("metric %s=%s", k, v)` line per top-level metrics key — meaning every recorded metric is recoverable from `experiment.log` even if the JSON write itself is interrupted (e.g. disk full at the very end of a run).

---

## 14. Output Artifacts

Every completed (or partially-completed) run directory under `runs/<experiment_name>/<timestamp>/` accumulates the following files, all directly observed in the supplied `runs/` snapshot:

| File | Written by | Content |
|---|---|---|
| `config.yaml` | `ExperimentContext._write_config_snapshot` | Full resolved `NuWaConfig`, dumped via `config_to_dict()` (Pydantic `model_dump(mode="json")`). |
| `provenance.json` | `ExperimentContext._write_provenance` | Experiment name, seed, UTC timestamp, run directory, git commit/branch/dirty flag, captured environment (Python/torch/CUDA/cuDNN/GPU name/`timm` version). |
| `metrics.json` | `ExperimentContext._write_metrics_placeholder` (empty `{}` at run start) then `JsonMetricSink.record` (final content) | All stage-recorded metrics: dataset stats, SKP loss curve, calibration sample counts, per-layer OFP details, `v_b`/`v_a`/`v_e` evaluation results (namespaced and flattened), stage-wise accuracy analysis, pipeline timeline. |
| `experiment.log` | `nuwa/utils/logging.py` handlers | Full structured log trace for the run. |
| `skp_beta_evolution.csv` | `nuwa/skp/diagnostics.py::append_csv_rows` | Per-snapshot, per-layer `(step, layer, mean_beta, mean_sigmoid, neurons_retained, total_neurons, pct_retained)` rows. |
| `skp_checkpoints/step_<n>.pt` | `SkpTrainer.run()` | Mask/beta state, optimizer state, loss curve — one file every `skp.eval_every` steps, enabling crash-resume. |
| `layer_statistics.json` | `EvalStage._run_impl` | Per-block original/pruned attention rank, original/pruned MLP dimension, original/pruned parameter counts, compression ratio, energy retained, reconstruction error. |
| `prediction_results.json` | `EvalStage._run_impl` | Per-image ground truth plus base/anchor/final predictions, confidences, and top-5 lists for all three model variants. |
| `runtime_statistics.json`, `memory_statistics.json` | `EvalStage._run_impl` | The accumulated `pipeline_timeline` dict (see §20 for a note on both files currently sharing identical content). |
| `v_b_model.pth`, `v_a_model.pth`, `v_e_model.pth` | `PipelineRunner.run()` | Raw `state_dict()` of each populated model variant, primarily for the dashboard's Inference Studio. |

Historical runs present in the snapshot (`deit_base_imagenet_full`, `deit_base_imagenet_s1`–`s4`, `smoke_test`, `wf_run_1783515850`) show this artifact set evolving in completeness across timestamps — the earliest runs lack `layer_statistics.json`/`memory_statistics.json`/`runtime_statistics.json`/`prediction_results.json`, which are only produced by the more recent `EvalStage` implementation, consistent with those dashboard-facing exports having been added after the initial pipeline was already producing basic `metrics.json` output.

---

## 15. Experiment Workflow

### 15.1 From CLI Invocation to Results

`scripts/run_experiment.py::main()` is the thin composition root:

1. Parse `--config` (required), `--base-config` (optional override for `configs/default.yaml`), `--cache-dir` (optional override for `cache.dir`).
2. `load_config()` — three-way merge and Pydantic validation (§4.2).
3. `config.validate_for_run()` — dataset root resolution/bootstrap and hardware CPU fallback (§4.3).
4. `register_extensions(config.extensions.enabled)` — gated dynamic import of any named extension module, triggering its registry side effects (§10.3, §19.2).
5. `ExperimentContext(config)` — run directory creation, provenance/config/metrics-placeholder writes, seeding, logging setup (§4, §13).
6. `_build_cache()` — resolves the configured `CACHE_BACKEND_REGISTRY` entry (falling back to `DiskCacheBackend` with a logged warning if the configured backend key is unknown).
7. `PipelineRunner(ctx, cache, JsonMetricSink()).run()` — hardware resolution, base model load, stage execution in topological order, metric recording, model snapshot persistence (§7).
8. Any `NuWaError` (or unexpected exception) is caught at this single top-level boundary, logged with a full traceback via `logger.exception`, and converted to a non-zero process exit code — so shell scripts / CI can detect a failed reproduction run without parsing log text.

### 15.2 From Dashboard Click to Results

The equivalent dashboard-driven path (`Experiment_Builder.py` / `Research_Workflow.py` → `process_manager.launch_experiment()`) is functionally identical from the pipeline's point of view — it spawns exactly the same `scripts/run_experiment.py --config <path>` subprocess, just with a config file that was authored via `config_builder.build_config_dict()`/`save_config()` instead of hand-written YAML, and with `Live_Monitor.py`/the Research Workflow wizard polling the subprocess's stdout (via `process_manager.get_log_lines()`/`get_current_stage()`/`get_stage_progress()`) instead of the user watching a terminal.

---

## 16. Performance Optimizations

- **GPU/AMP policy.** `HardwareProfile.resolve()` (`nuwa/hardware/profile.py`) auto-selects `bfloat16` on Ampere-or-newer GPUs (`torch.cuda.get_device_capability()[0] >= 8`) and `float16` otherwise, only when `hardware.amp: auto` and the profile doesn't itself declare a `default_amp`. This is the single place in the codebase that queries GPU compute capability.
- **Deliberate AMP exclusions.** SVD (`svd_engine.py::_run_svd`) and the closed-form least-squares solve (`closed_form_solver.py`) are unconditionally run in fp64 on CPU regardless of the resolved AMP plan — an explicit numerical-stability decision, not an oversight, since both operations are sensitive to low-precision rounding and are not the pipeline's wall-clock bottleneck (SKP's 10,000-step training loop is).
- **Gradient checkpointing.** Auto-enabled when free VRAM (`torch.cuda.mem_get_info()`) is below `hardware.gradient_checkpointing_threshold_gb` (default 6 GB for the RTX 3050 profile), applied via `adapter.model.set_grad_checkpointing(True)` only during SKP's backward-pass-heavy training loop.
- **Chunked calibration forward passes.** Both `ActivationCollector` and `FeatureExtractor` process calibration images in `hardware.max_calibration_chunk`-sized micro-batches (default 16) rather than one large forward pass, and `FeatureExtractor` immediately transfers each chunk's features to CPU rather than accumulating them on GPU, since a single block's full `K×N × e_l` feature matrix is on the order of hundreds of MB.
- **CPU-side heavy linear algebra.** SVD and the pseudoinverse solve are run on CPU by design (§10.2, §10.5), avoiding a transient VRAM spike from holding a `25,216×3,072`-scale matrix on a 4 GB card for a one-off operation.
- **Structural assembly on CPU by default.** `PruningExecutor.execute()` defaults `assemble_on` to `"cpu"`, only moving the finished, smaller model back to the target device after reconstruction — avoiding a transient "old model + new model simultaneously in VRAM" peak during assembly.
- **Dataloader tuning.** `build_dataloader()` auto-derives batch size from free CUDA memory (rounded to a power of two, capped at 128) and uses `persistent_workers=True` plus `prefetch_factor=4` when `num_workers > 0`, reducing per-epoch worker-spawn overhead — purely a throughput optimisation that does not alter sample order or numerical output.
- **Result caching.** `DiskCacheBackend` (§ below) lets `SkpTrainer` skip its entire 10,000-step loop on a cache hit keyed by model identity, checkpoint hash, and the exact SKP hyperparameter sub-tree — directly addressing the architecture doc's stated concern that repeated OFP/eval-only debug iterations should not re-pay SKP's GPU-hour cost every time.
- **Memoized transform/synset resolution.** `nuwa/data/imagenet.py::_resolve_transform` (`@lru_cache(maxsize=8)`) and `_official_synset_to_index` (`@lru_cache(maxsize=1)`) avoid re-deriving identical, invariant lookup tables across the multiple dataset constructions (train/val/calibration) within a single run.

---

## 17. Error Handling

### 17.1 Exception Hierarchy

`nuwa/core/errors.py` defines a single common base, `NuWaError(Exception)`, with eleven concrete subclasses covering every domain-specific failure mode identified across the codebase: `AdapterCompatibilityError`, `TrainingDivergenceError`, `HardwareBudgetExceededError`, `SubTaskIntegrityError` (also subclasses `ValueError`), `PruningBudgetError` (also subclasses `ValueError`), `CacheCorruptionError`, `StageDependencyError`, `PipelineConfigError`, `RegistryError` (also subclasses `KeyError`), `ExtensionConfigError`, `ConfigValidationError` (also subclasses `ValueError`). This lets `scripts/run_experiment.py::main()` distinguish `except NuWaError` (a known, actionable failure, logged and exited cleanly) from any other unexpected exception (still logged and exited, but through a separate `except Exception` branch), without needing a large, hand-maintained tuple of exception types at the CLI boundary.

Two of these types are duplicated with slightly different implementations in more than one location: `RegistryError` exists both in `nuwa/core/errors.py` and, independently, in `nuwa/registry/__init__.py` (both subclass `KeyError`, and the registry module's own class is the one actually raised by `Registry.register`/`Registry.get`); similarly, `nuwa/data/sub_task.py` defines its own local `SubTaskIntegrityError(ValueError)` rather than importing the one from `core.errors`, and `nuwa/hardware/profile.py` defines a local `HardwareUnavailableError(Exception)` that does not subclass `NuWaError` at all. These are noted in §20 as a minor consistency gap in the exception hierarchy's centralisation, not as functional defects (each local class behaves correctly at its own call site).

### 17.2 Fail-Fast vs. Degrade-Gracefully Design Split

The codebase draws a consistent, explicit line between failures that must **stop the run** and failures that must only be **logged and bypassed**:

- **Must raise (correctness-critical):** provenance/config write failures in `ExperimentContext` (a run without provenance is scientifically invalid); `metrics.json` write failure in `JsonMetricSink.record`; loss divergence (`TrainingDivergenceError`) and CUDA OOM (`HardwareBudgetExceededError`) during SKP training; any stage exception propagating out of `PipelineRunner.run()` (a partial pipeline must not produce a metrics.json that looks complete); sub-task integrity violations; pre-mutation validation failures in `apply_head_focus`.
- **Must degrade gracefully (optimisation-only):** cache read/write failures in `DiskCacheBackend` (`.put()` logs a warning and continues without caching on `OSError`; a failed cache lookup in `SkpTrainer.run()` is caught and logged, falling through to normal training); gradient-checkpointing enablement failures (logged at DEBUG, training proceeds without it); model-snapshot persistence at the end of `PipelineRunner.run()` (`.pth` files); CSV diagnostics writes in `nuwa/skp/diagnostics.py::append_csv_rows`.

This asymmetry is explicitly called out in the architecture documentation as deliberate — a future maintainer is warned not to "fix" one branch to match the other's behaviour, since they answer different questions ("is this run scientifically valid" vs. "did an optimisation succeed").

### 17.3 Validation at the Boundary

Pydantic `Literal` and `Field(ge=..., lt=...)` constraints on `NuWaConfig`'s sub-models (§4.1) push a large class of configuration errors to load time, before any GPU resource is touched — e.g. an invalid `ofp.w2_strategy` value, an out-of-range `experiment.pruning_rate`, or an invalid `skp.apply_to` value all fail during `NuWaConfig.model_validate()`, not partway through a multi-hour SKP run.

---

## 18. Dashboard Features

Restating §12.4 from a feature-completeness angle, cross-referenced against what each page's backend module actually implements:

- **Dataset Explorer** — scans a configured ImageNet-style root (`dataset_scanner.scan_dataset`), reports per-class image counts and resolved human-readable labels, and can discover multiple candidate dataset roots under a set of base directories (`discover_datasets`).
- **Experiment Manager (Experiment Builder + Home)** — form-driven YAML authoring with live validation feedback (`config_builder.validate_config`) and rough pre-flight runtime/VRAM estimates before committing to a launch.
- **Live Monitor** — real-time subprocess log tail, current-stage inference from log content, and a coarse progress estimate for the SKP stage specifically (parsed from the `"Step X / Y"` log line pattern).
- **SKP Analysis** — beta and retention evolution over training steps, sourced directly from `skp_beta_evolution.csv`.
- **Head Focus** — visual account of which classes were suppressed and by how much, using `metrics.json`'s dataset/sub-task fields together with the classifier-head mutation semantics.
- **OFP Analysis** — per-block SVD energy retention and MLP reconstruction error, sourced from `layer_statistics.json`/`layer_details`.
- **Evaluation (Model Evaluation)** — full `v_b`/`v_a`/`v_e` metric comparison across accuracy, GFLOPs, latency, throughput, and memory.
- **Comparison (Experiment Comparison + Paper Comparison)** — both a cross-run comparison table (this project's own runs against each other) and a run-vs-paper-Table-1 delta view (`paper_benchmarks.compare_with_paper`).
- **Inference Studio** — ad-hoc single-image inference against any saved checkpoint, plus Grad-CAM saliency overlays.
- **Report Generator** — one-click export to Markdown, HTML, CSV, or JSON, all derived from the same underlying `RunData` object.
- **History** — implemented as part of `experiment_store.discover_runs()`/`Home.py` rather than a dedicated "History" page by that exact name; run lifecycle operations (rename, delete, archive) are exposed via `experiment_store.rename_run`/`delete_run`.
- **Settings** — dashboard-level preferences page (`Settings.py`), separate from experiment configuration.

---

## 19. Engineering Decisions

### 19.1 Why `Protocol` + `Registry` Instead of Inheritance-Based Plugins

`VitAdapter`, `Strategy`, `CacheBackend`, `PipelineStage`, and `MetricSink` are all declared as `typing.Protocol` classes (`@runtime_checkable`) rather than abstract base classes requiring explicit inheritance. This is a structural-typing choice: any class satisfying the shape (right methods/properties, right signatures) conforms, without needing to import and subclass a common ancestor — which is precisely what lets `nuwa/extensions/adaptive_block_pruning.py::AdaptiveBlockPlanner` inherit from `UniformMlpPlanner` for code reuse **and** conform to the `Strategy`-shaped `MLP_TARGET_REGISTRY` contract simultaneously, without a diamond-inheritance conflict against some hypothetical `Strategy` ABC.

### 19.2 Why Extensions Are Import-Gated, Not Just Config-Gated

`nuwa/extensions/__init__.py::register_extensions()` only imports an extension submodule if its key is present in `extensions.enabled` — meaning a disabled extension's registration decorators (`@EXTENSION_REGISTRY.register(...)`, `@MLP_TARGET_REGISTRY.register(...)`) never even execute. This is defence-in-depth beyond "the config just doesn't select it": it guarantees that an experiment tagged as a faithful reproduction run cannot be silently affected by an extension's import-time side effects (e.g. a hypothetical extension that monkey-patches something at import time), because the module is never imported at all in that run.

### 19.3 Why SVD and the Least-Squares Solve Run on CPU in fp64 Unconditionally

Both `svd_engine.py` and `closed_form_solver.py` deliberately opt out of the ambient AMP policy that governs the rest of the pipeline. The rationale recorded in-code is twofold: numerical stability (top-k thresholding and matrix decomposition are both sensitive to fp16 rounding, especially near-singular or near-tied inputs) and VRAM safety (transiently loading a `25,216×3,072`-scale feature matrix onto a 4 GB GPU for a single pseudoinverse call is not worth the marginal speed gain over doing it on CPU).

### 19.4 A Documented, Not-Yet-Resolved Duplication

Both `docs/NuWa_Module_Specifications.md` and the in-code comments in `nuwa/pipeline/stages/skp_stage.py` and `nuwa/ofp/pruning_executor.py` independently acknowledge that "construct a new, smaller `nn.Linear` and copy row/column-selected weights into it" is implemented **twice** — once inline in `SkpStage._run_impl` (for the SKP-stage physical MLP prune) and once inside `PruningExecutor.execute()` (for the OFP-stage MHA+MLP prune). The design documentation explicitly deferred extracting a shared `StructuralPruner` utility until a second real call site existed, reasoning that a single call site does not yet justify the abstraction (Operating-Rule-1-style "don't rewrite unnecessarily" applied to premature abstraction, not just premature optimisation). That second call site now exists in the shipped code, which means this is a live, actionable "Suggested Next Mission" rather than a purely hypothetical one — see §20.

### 19.5 Why Metrics Are Written Both Namespaced and Flattened

`EvalStage.record_metrics()`'s dual-write pattern (`state.metrics["v_e"] = {...}` and `state.metrics["v_e_top1_accuracy"] = ...`) trades a modest amount of `metrics.json` redundancy for two independently convenient access patterns — a dashboard chart iterating "give me every field for this model variant" and a quick script or Jupyter cell doing `metrics["v_e_top1_accuracy"]` without navigating a nested dict — without requiring either consumer to adapt to the other's preferred shape.

### 19.6 Trade-offs of the Two-Pass OFP Assembly

Running `PruningExecutor.execute()` twice (once for the MHA-only intermediate model, once for the final MHA+MLP model) costs one extra full model-assembly pass, but it is what allows calibration activations for MLP neuron ranking to be measured against the *actual* post-MHA-pruning computation graph rather than against `v_a`'s unpruned attention layers — a correctness-over-speed trade-off explicitly reflected in the OFP stage's data flow.

---

## 20. Current Limitations

The following are limitations and rough edges directly observable in the supplied source tree, stated at the level of what is actually present rather than what the paper describes:

1. **Supported backbones are timm-DeiT/ViT only.** `MODEL_REGISTRY` currently registers exactly four entries (`deit_base/small/tiny_patch16_224`, `vit_large_patch16_224`), all routed through the single `TimmVitAdapter`. Non-`timm` backbones, windowed-attention architectures (e.g. Swin), or non-ViT architectures would require a new `VitAdapter` implementation; none currently exists beyond the `timm` family.
2. **`data/` (sub-task class-list files and the fixture dataset root) is absent from this snapshot.** The pipeline's automatic fixture-bootstrap path (`nuwa/data/fixtures.py`) mitigates this for smoke testing, but reproduction of the paper's official S1–S9 sub-tasks requires the `data/sub_task/imagenet/T*-N.txt` files, which are referenced throughout the codebase but not present in the archive examined for this report.
3. **`nuwa/dashboard/` is an empty placeholder package** (only a `__pycache__` directory is present, no `.py` source files), while the actual dashboard implementation lives entirely under the top-level `dashboard/` directory outside the `nuwa` package. This is either a legacy/reserved namespace or an incomplete migration; either way, it currently contributes no functionality.
4. **A documented specification/implementation drift in the binarizer's rounding rule.** `docs/NuWa_Module_Specifications.md` specifies `k = ceil(sigmoid(beta) * numel(M))`; the shipped `TopKBinarizer.forward` (and its diagnostics-module mirror) both use `math.floor`. The implementation is internally consistent, but the design document was not updated to match (§8.2).
5. **The physical-MLP-pruning "build a smaller `nn.Linear` and copy selected rows/columns" logic is duplicated** between `SkpStage._run_impl` and `PruningExecutor.execute()`, with no shared `StructuralPruner` utility, despite both the design documentation and in-code comments flagging this as a deferred-but-anticipated extraction (§19.4).
6. **The exception hierarchy is not fully centralised.** `RegistryError`, `SubTaskIntegrityError`, and `HardwareUnavailableError` each have a second, independent definition local to their own module (`nuwa/registry/__init__.py`, `nuwa/data/sub_task.py`, `nuwa/hardware/profile.py` respectively) rather than importing the canonical version from `nuwa/core/errors.py`; `HardwareUnavailableError` in particular does not subclass `NuWaError` at all, so it would not be caught by a `except NuWaError` handler at the CLI boundary the way the architecture's stated exception-hierarchy goal implies it should be (§17.1).
7. **`runtime_statistics.json` and `memory_statistics.json` currently contain identical content** — both are written from the same `state.metrics["pipeline_timeline"]` dict in `EvalStage._run_impl`, with no distinct memory-specific breakdown beyond what timing already captures (§11.2, §14).
8. **No automatic acceptance test against the paper's own Table 1 numbers exists in the shipped `tests/` suite** (the design documentation describes an intended `tests/test_reproduction_targets.py` comparing `metrics.json` against Table 1 within tolerance, but no such file is present among the thirteen test modules actually shipped).
9. **The project's own forensic analysis (`docs/scientific_conclusion.md`) reports a substantial accuracy gap** — 80.58% → 63.14% Top-1 on a full ImageNet-mini validation run (17.44 percentage points) — attributed to compounding activation-mismatch under the paper-default `UniformMlpPlanner`, most pronounced in blocks 7–10, interacting with narrow ImageNet-1000 decision-boundary margins. The `adaptive`/`proportion` MLP planners exist as opt-in mitigations for exactly this finding but are not the default path.
10. **Runtime/VRAM pre-flight estimates in the dashboard (`config_builder.estimate_runtime`/`estimate_gpu_memory`) are heuristic**, not measured — they are useful for rough capacity planning in the UI but are not validated against actual measured run durations/memory in this codebase.

---

## Appendix A — Traceability Notes

This report was produced by direct inspection of the supplied archive (`docs__2_.zip`), specifically:

- Every `.py` file under `nuwa/` (39 files across 12 subpackages), `dashboard/` (34 files across 4 subpackages plus `app.py`), `scripts/` (3 files), and `tests/` (13 files).
- Every YAML file under `configs/` (default config, 2 hardware profiles, 14 experiment configs).
- All five design/analysis documents under `docs/` (`NuWa_Phase2_Architecture.md`, `NuWa_Module_Specifications.md`, `reproduction_audit.md`, `reproduction_and_novelty.md`, `scientific_conclusion.md`).
- Historical run artifacts under `runs/` (7 experiment name directories, ~30 timestamped sub-runs) for cross-checking claims about output artifact evolution.

No content in this report is drawn from the original NuWa CVPR 2026 paper except where explicitly identified as the paper's own specification (e.g. the equation inventory in `docs/reproduction_audit.md`, which is itself part of the supplied project documentation, not external material introduced by this report).
