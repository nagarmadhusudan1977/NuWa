# NuWa (CVPR 2026) — Phase 2+ Research-Grade Architecture

**Scope:** Design only, no implementation code. Extends the existing Phase 1 skeleton
(`nuwa/core`, `nuwa/skp`, `nuwa/ofp`, `nuwa/eval`, `nuwa/utils`, Pydantic-validated YAML
config, provenance-tracked runs) into a full algorithm implementation.
**Constraint:** faithful reproduction of SKP + OFP exactly as specified in
`docs/reproduction_audit.md` is the *default* behavior. Any accuracy/performance
improvement beyond the paper is additive, opt-in, and never alters the default path.
**Target hardware:** single RTX 3050, 4GB VRAM, no distributed training.

---

## 1. High-Level Architecture

Five architectural layers, each depending only on layers below it. No layer reaches
"sideways" into a peer's internals — all cross-module contact happens through
interfaces declared in `nuwa/core/interfaces.py` (new) or through the registry.

```
┌─────────────────────────────────────────────────────────────────┐
│ L5  ORCHESTRATION      scripts/run_experiment.py, nuwa/pipeline/ │
│     Pipeline state machine: SKP → head_focus → OFP → eval        │
├─────────────────────────────────────────────────────────────────┤
│ L4  ALGORITHM          nuwa/skp/, nuwa/ofp/, nuwa/eval/           │
│     Pure paper logic. No I/O paths, no device-name checks.       │
├─────────────────────────────────────────────────────────────────┤
│ L3  CAPABILITY SVCS    nuwa/models/, nuwa/data/, nuwa/cache/,     │
│     nuwa/hardware/, nuwa/registry/, nuwa/extensions/              │
│     Things algorithm modules consume via injected interfaces.    │
├─────────────────────────────────────────────────────────────────┤
│ L2  CORE               nuwa/core/ (config, experiment, interfaces)│
│     Config schema, run/provenance lifecycle, contracts.          │
├─────────────────────────────────────────────────────────────────┤
│ L1  FOUNDATION         nuwa/utils/ (env, git, logging, seed)      │
│     Zero-dependency primitives.                                  │
└─────────────────────────────────────────────────────────────────┘
```

Root cause this addresses: the Phase 1 stubs already show the right intuition
(one class per equation-group), but each stub takes a raw `config: dict` and has no
declared *interface* — meaning nothing stops a future module from importing a sibling's
concrete class and coupling to its internals. Layer 3 (capability services) is new: it
is the seam that lets model families, datasets, caching, hardware profiles, and
beyond-paper strategies vary **without touching L4 algorithm code**, satisfying
"future algorithms addable without modifying existing modules."

---

## 2. Folder Hierarchy

```
nuwa/
  core/
    config.py            # existing — Pydantic schema, YAML load/merge
    experiment.py         # existing — run dir, provenance, logging bootstrap
    interfaces.py          # NEW — Protocols: VitAdapter, Strategy, CacheBackend, MetricSink
  registry/
    __init__.py            # NEW — generic Registry[T] (register/resolve by name)
  models/
    __init__.py
    adapter.py              # NEW — VitAdapter Protocol implementation contract
    timm_adapter.py         # NEW — wraps timm ViT/DeiT models behind VitAdapter
    registry_entries.py     # NEW — registers deit_base/small/tiny, vit_large
  data/
    __init__.py
    sub_task.py              # NEW — loads T*-N.txt class lists (data/sub_task/imagenet/)
    imagenet.py               # NEW — ImageNet subset Dataset + transforms (timm-matched)
    calibration_sampler.py    # NEW — K-sample selection strategies (random / extensions)
  skp/
    mask_learner.py         # existing stub → implemented: mask/beta parameter owner
    binarizer.py              # NEW — TopKBinarizer autograd.Function (Eq. 3)
    trainer.py                 # NEW — SKP training loop (10k steps, AdamW, batch=1)
    head_focus.py                # NEW — non-target bias suppression (Sec 4.2 / 6.3)
  ofp/
    activation_collector.py  # existing stub → implemented (Eq. 9-context activations)
    feature_extractor.py     # existing stub → implemented (H^(l) post-GELU features)
    svd_engine.py              # existing stub → implemented (Eq. 7-9 MHA SVD)
    dimension_planner.py         # NEW — Algorithm 1 block-uniform e_l' allocation
    closed_form_solver.py    # existing stub → implemented (Eq. 11-12 pinv LS)
    pruning_executor.py      # existing stub → implemented (applies plan to weights)
    rho.py                       # NEW — rho(alpha) polynomial as a Strategy
  eval/
    evaluator.py            # existing stub → implemented (top-1 on D_S)
    gflops.py                  # NEW — Eq. 13 GFLOPs counter (moved out of utils)
  hardware/
    __init__.py
    profile.py                  # NEW — GPU memory budget → dtype/checkpointing plan
    profiles/rtx3050_4gb.yaml     # NEW — declarative hardware profile
  cache/
    __init__.py
    backend.py                   # NEW — CacheBackend Protocol
    disk_backend.py               # NEW — content-hash keyed local disk cache
  extensions/
    __init__.py
    README.md                     # NEW — contract: extensions never change default config
    calibration_diversity.py       # NEW (opt-in) — activation-diverse sampling strategy
    adaptive_block_pruning.py       # NEW (opt-in) — per-block non-uniform e_l'
    post_ofp_lora_finetune.py        # NEW (opt-in) — low-rank recovery fine-tune stage
  pipeline/
    __init__.py
    stage.py                     # NEW — PipelineStage Protocol (name, run, requires)
    runner.py                      # NEW — state machine executing an ordered stage list
    stages/                          # NEW — SkpStage, HeadFocusStage, OfpStage, EvalStage
  utils/                        # existing — env, git, logging, seed (unchanged)
configs/
  default.yaml                 # existing — extended with hardware/data/cache blocks
  hardware/rtx3050_4gb.yaml       # NEW
  experiments/*.yaml            # existing pattern, unchanged shape
data/sub_task/imagenet/         # existing — official T*-N.txt class lists
docs/
  reproduction_audit.md        # existing — authoritative spec, unchanged
  architecture.md                 # NEW — this document, versioned with the repo
scripts/
  run_experiment.py            # existing — becomes a thin CLI wrapper around pipeline.runner
tests/                         # existing pattern extended 1:1 with new modules
runs/                          # existing — unchanged artifact layout
```

Nothing under `nuwa/skp/ofp/eval` is renamed or removed — Operating Rule 2
(preserve public APIs) is satisfied; stub classes gain implementations, and a small
number of siblings are extracted (e.g. `rho.py`, `dimension_planner.py`,
`gflops.py`) because each stub currently mixes more than one responsibility
(see §13 justification for each split).

---

## 3. Module Dependency Graph

```
utils  ← core  ← registry
                     ↑
        ┌────────────┼─────────────┬──────────────┬─────────────┐
      models        data         cache          hardware     extensions
        ↑             ↑             ↑               ↑             ↑
        └──────┬──────┴──────┬──────┴───────┬───────┘             │
               skp           ofp            eval  ←────────────────┘
                └──────┬──────┴───────┬──────┘
                       pipeline
                          ↑
                 scripts/run_experiment.py
```

Rules enforced by this graph (checked by an import-linter / `tests/test_layering.py`,
see §6 of Verification below):

- `utils` and `core` have **zero** dependencies on anything above them.
- `skp`, `ofp`, `eval` depend on `models`, `data`, `cache`, `hardware`, `core`,
  `registry` — never on each other's internals, only on `core.interfaces`.
- `extensions/*` depend on the same interfaces as `skp`/`ofp`/`eval` and register
  themselves into `registry` at import time; core algorithm modules never import
  `extensions` directly (inverted dependency — extensions plug into core, core does
  not know extensions exist).
- `pipeline` is the only package allowed to import `skp`, `ofp`, and `eval` together.

---

## 4. Interface Definitions

All interfaces are `typing.Protocol` classes in `nuwa/core/interfaces.py`, so
concrete implementations need no inheritance — they satisfy the contract structurally.
This is the mechanism that replaces keyword/filename routing with capability discovery.

```
VitAdapter(Protocol)
  name: str
  def blocks() -> Sequence[BlockView]
  def embed_dim() -> int
  def num_patches() -> int
  def mha(block) -> MhaView          # exposes W_Q, W_K, W_V, W_O, biases, heads
  def mlp(block) -> MlpView          # exposes W_1, W_2, activation_fn, act_hook_point
  def head() -> ClassifierView       # exposes weight/bias for head_focus
  def gflops() -> float              # delegates to eval.gflops using this adapter's shape

Strategy[TInput, TOutput](Protocol)   # generic pluggable-algorithm contract
  key: str                            # registry name, e.g. "rho.polynomial", "rho.linear"
  def __call__(input: TInput, config: Any) -> TOutput

CacheBackend(Protocol)
  def get(key: str) -> bytes | None
  def put(key: str, value: bytes) -> None
  def key_for(*parts: Hashable) -> str   # content-hash composition

PipelineStage(Protocol)
  name: str
  requires: tuple[str, ...]           # names of stages that must precede this one
  def run(ctx: ExperimentContext, state: PipelineState) -> PipelineState

MetricSink(Protocol)
  def record(run_dir: Path, metrics: dict[str, Any]) -> None
```

`VitAdapter` is the single most important interface: it is what allows DeiT-B/S/T
and ViT-L to be supported by the *same* `MaskLearner`, `SVDEngine`, and
`ClosedFormSolver` without any `if "deit" in model_name` branching anywhere in L4.
A new backbone family is added by writing one adapter and registering it — zero
edits to `nuwa/skp` or `nuwa/ofp`.

---

## 5. Class Diagrams (textual)

```
ExperimentContext (existing, core/experiment.py)
 ├─ owns → NuWaConfig
 ├─ owns → run_dir, provenance
 └─ used by → PipelineRunner

PipelineRunner (pipeline/runner.py)
 ├─ holds → list[PipelineStage]
 ├─ holds → PipelineState (mutable: current model, activations, plan, metrics)
 └─ calls → each stage.run() in dependency order (topological on `requires`)

SkpStage → uses MaskLearner, Binarizer, SkpTrainer, HeadFocus
 MaskLearner
  ├─ depends on → VitAdapter (injected)
  ├─ owns → mask params M[l], beta params B[l] per MLP block
  └─ uses → Binarizer.apply(M, B)   # Eq. 3, STE forward/backward
 SkpTrainer
  ├─ depends on → MaskLearner, VitAdapter, DataLoader (from data/), SKPConfig
  └─ produces → trained masks → V_A (anchor state_dict)
 HeadFocus
  ├─ depends on → VitAdapter, SKPConfig.non_target_bias
  └─ mutates → classifier weight/bias in place on V_A

OfpStage → uses ActivationCollector, SVDEngine, DimensionPlanner,
           FeatureExtractor, ClosedFormSolver, PruningExecutor
 SVDEngine
  ├─ depends on → VitAdapter, OFPConfig.rho (via Strategy["rho"])
  └─ produces → per-layer (W_Q', W_K', W_V', W_O')
 DimensionPlanner
  ├─ depends on → GFLOPs (eval/gflops.py), Algorithm 1 constraint
  └─ produces → per-layer e_l' target dims (uniform, or extension strategy)
 ActivationCollector / FeatureExtractor
  ├─ depend on → VitAdapter (act hook point), CalibrationSampler (data/)
  └─ produce → activation scores a^(l), feature matrices H^(l)
 ClosedFormSolver
  ├─ depends on → H^(l), retained indices, W_2
  └─ produces → W_2'
 PruningExecutor
  ├─ depends on → VitAdapter, all OFP sub-outputs
  └─ produces → V_E state_dict, dimension-aligned to `align_to`

EvalStage → uses Evaluator
 Evaluator
  ├─ depends on → VitAdapter, sub-task test DataLoader
  └─ produces → top-1 accuracy, writes metrics.json via MetricSink
```

---

## 6. Data Flow

```
V_B (timm checkpoint)
   │  VitAdapter.load(model.name)
   ▼
[SkpStage] ── batch=1 forward/backward × 10k steps ── mask/beta learned
   │  Binarizer.apply (Eq. 3)  →  masked MLP forward (Eq. 4)
   ▼
V_A = physical-prune(V_B, binarized masks)  (Eq. 5, Eq. 6 keep-indices)
   │  HeadFocus mutates classifier
   ▼
[OfpStage]
   │  rho = Strategy["rho.polynomial"](pruning_rate)
   ▼
   SVDEngine: per-layer SVD(W_QK), SVD(W_VO) → q', v' meeting rho  (Eq. 7-9)
   ▼
   V_A' (MHA-pruned) ── e_prune computed from GFLOPs delta (audit §6.9)
   ▼
   DimensionPlanner: Algorithm 1 → e_l' per block, sum constraint (Eq. 33/10)
   ▼
   ActivationCollector + FeatureExtractor: K=128 calibration images → a^(l), H^(l)
   ▼
   Keep top-e_l' neurons by activation → retained indices I(v)  (Eq. 6, audit §6.11)
   ▼
   ClosedFormSolver: W_2' = W_2 Hᵀ H_r (H_rᵀH_r)⁺   (Eq. 11-12)
   ▼
   PruningExecutor: assemble V_E, align dims to multiples of 8
   ▼
[EvalStage] top-1 accuracy on D_S test split → metrics.json
```

Every arrow is a plain tensor/state_dict handoff between stages — no stage reads
another stage's private fields; the `PipelineState` object carries only the
minimal published artifacts (`v_a`, `v_a_pruned_mha`, `dimension_plan`, `v_e`,
`metrics`) declared in `pipeline/stage.py`.

---

## 7. Experiment Flow

1. `run_experiment.py --config configs/experiments/<name>.yaml`
2. `load_config()` merges `default.yaml` + hardware profile + experiment override
   → validated `NuWaConfig` (existing L2 behavior, extended with `hardware:` /
   `cache:` blocks).
3. `ExperimentContext` created: seeds RNGs, opens `runs/<name>/<timestamp>/`,
   writes `config.yaml` + `provenance.json` (existing behavior, unchanged).
4. `HardwareProfile.resolve(config.hardware)` picks AMP dtype, gradient
   checkpointing on/off, calibration batch chunk size — purely from the profile
   YAML, no `torch.cuda.get_device_name()` string matching in algorithm code.
5. `PipelineRunner` builds the stage list from config (`pipeline.stages:` list of
   registry keys, default `[skp, head_focus, ofp, eval]`) and topologically
   orders by `requires`.
6. Each stage executes; `CacheBackend` is consulted before any expensive
   sub-step (mask training, activation collection, SVD) using a key derived from
   `(model.name, model.checkpoint_hash, stage.name, relevant_config_subset)`.
7. On completion, `metrics.json` is populated (replacing the Phase 1 empty
   placeholder) and `experiment.log` has the full structured trace.
8. Acceptance is scored against `docs/reproduction_audit.md` §9 checklist
   automatically by `tests/test_reproduction_targets.py` (new) comparing
   `metrics.json` to Table 1 values within tolerance.

---

## 8. Configuration Structure

Config remains single-sourced YAML validated by Pydantic (existing pattern),
extended with three new top-level blocks — no existing keys change shape:

```yaml
experiment: {...}          # unchanged
model: {...}                # unchanged
dataset: {...}               # unchanged
skp: {...}                    # unchanged
ofp: {...}                     # unchanged, + strategy keys:
  rho_strategy: polynomial       # registry key, default = paper's exact polynomial
  mlp_target_strategy: uniform    # default = Algorithm 1, extensions register more
  sampling_strategy: random        # default per paper, extensions register more
logging: {...}               # unchanged
hardware:                    # NEW
  profile: rtx3050_4gb          # loads hardware/profiles/rtx3050_4gb.yaml
  amp: auto                       # auto | fp16 | bf16 | off
  gradient_checkpointing: auto     # auto | on | off
  max_calibration_chunk: auto       # images per forward pass during OFP
cache:                       # NEW
  backend: disk                 # registry key; disk is default/only Phase 2 backend
  dir: .cache/nuwa
  enabled: true
pipeline:                    # NEW
  stages: [skp, head_focus, ofp, eval]   # ordered registry keys
extensions:                  # NEW, empty by default — reproduction-faithful
  enabled: []                   # e.g. [adaptive_block_pruning] to opt in
```

`rho_strategy: polynomial`, `mlp_target_strategy: uniform`, `sampling_strategy:
random` are the **defaults that reproduce the paper exactly**; switching any of
them to a value registered under `nuwa/extensions/` is how "optimal accuracy
above the paper" is pursued — always an explicit, logged, config-visible choice,
never a silent code path change. This directly satisfies "no deviations from the
paper" for the default configuration while leaving the door open per Operating
Rule 5 (capability-driven, data-driven, extensible).

---

## 9. Logging Architecture

Extends the existing `nuwa/utils/logging.py` (stdlib `logging`, file + console
handlers, already wired into `ExperimentContext`) with:

- **Structured stage logging:** each `PipelineStage.run()` logs `stage.start`,
  `stage.end`, and duration via a `logging.LoggerAdapter` bound with
  `{"stage": stage.name, "run_id": ctx.timestamp}` — enables grep/parsing of
  `experiment.log` without changing the underlying formatter.
- **Metric events:** `MetricSink.record()` both writes `metrics.json` and emits a
  `logging.info("metric %s=%s", k, v)` line, so metrics are recoverable from the
  log even if the JSON write is interrupted.
- **Cache events:** hit/miss logged at DEBUG with the cache key, so cache
  effectiveness is auditable per run.
- **No new logging framework** — Operating Rule 1 (don't rewrite unnecessarily)
  and the existing `setup_logging()` signature (`level`, `log_to_file`,
  `log_file`) stays untouched.

---

## 10. Cache Architecture

Root cause this addresses: on a 4GB card, SKP (10k steps) and OFP calibration
(forward passes + SVD) are the dominant wall-clock cost, and Phase 2 development
means re-running the *same* stage repeatedly while iterating on downstream stages
or extension strategies. Without caching, every debug run of `eval` re-pays the
cost of `skp` + `ofp`.

- `CacheBackend` Protocol (`get`, `put`, `key_for`) — `disk_backend.py` is the
  only Phase 2 implementation (local filesystem under `.cache/nuwa/`, keyed by
  SHA-256 of `(model checkpoint hash, stage name, the exact config sub-tree that
  stage reads)`).
- Cached artifacts: anchor model state_dict (post-SKP), activation scores
  `a^(l)`, feature matrices `H^(l)`, SVD factors, final `V_E` state_dict.
- Cache is **content-addressed by config**, not by run name — two experiments
  with identical `skp:` blocks share the anchor-model cache entry even under
  different experiment names, which is the correct reproducibility semantic
  (same inputs → same intermediate artifact) and avoids duplicated GPU-hours.
- `cache.enabled: false` fully bypasses the backend (falls back to recompute),
  satisfying determinism audits that require a clean-room run.
- The Protocol boundary means a future remote/shared cache (e.g. for a lab with
  multiple GPUs) is a second `CacheBackend` implementation with zero changes to
  `skp`/`ofp`/`eval`.

---

## 11. Design Decisions

| Decision | Rationale | Root cause addressed |
|---|---|---|
| `VitAdapter` Protocol instead of `if model_name == "deit_base..."` branches | Capability discovery over keyword routing | Prevents the classic "one more `elif` per backbone" rot that couples L4 algorithm code to L3 model details |
| Split `rho.py`, `dimension_planner.py`, `gflops.py` out of existing stubs | Each stub docstring already names two responsibilities (e.g. `svd_engine` mixing SVD math with rho lookup) | SRP violation caught by re-reading the Phase 1 stub docstrings against the audit doc's equation table |
| `extensions/` as a strictly additive, registry-based package | Paper-faithful reproduction must stay the unconditional default | Prevents "improvement" code from silently becoming the baseline — a common failure mode when research code and reproduction code share files |
| `hardware/` profile YAML instead of inline `torch.cuda` checks | Config-driven behavior, no OS/GPU string matching | Avoids hardcoded hardware assumptions; a future A100 run only needs a new profile YAML |
| Content-addressed disk cache keyed on config sub-trees, not run names | Determinism: identical inputs must yield identical, reusable artifacts | Removes the temptation to hand-manage `.pt` checkpoint paths per experiment, which is the usual source of stale-artifact bugs |
| `PipelineStage`/`PipelineRunner` state machine instead of a linear script | `scripts/run_experiment.py` currently ends after Phase-1 provenance write; Phase 2 needs SKP→OFP→Eval ordering, and later an optional FT stage | Adding a stage (e.g. `post_ofp_lora_finetune`) never requires editing `run_experiment.py` |
| Batch size 1 / no data-parallel / no DDP anywhere in the design | Explicit non-goal (single RTX 3050) | Matches paper's own SKP batch size; avoids building distributed machinery that a 4GB single-GPU project cannot use anyway |

---

## 12. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| DeiT-Base (86M params) + activations for SVD/calibration may still pressure 4GB VRAM during OFP feature extraction (`H^(l)` for K=128×197 tokens can be large per layer) | OOM during OFP | `hardware.max_calibration_chunk: auto` chunks the K images into micro-batches accumulated on CPU; `gradient_checkpointing` only matters for SKP (backward pass), OFP is inference-only so this is lower risk than SKP |
| SKP is 10k steps at batch=1 with full backward through a frozen-but-differentiable ViT-Base — this is the true VRAM/time bottleneck on a 4GB card | Long wall-clock, possible OOM | AMP (fp16/bf16) autocast per hardware profile; cache anchor model aggressively so SKP runs once per config, not once per experiment iteration |
| Extension strategies could accidentally be exercised in a "reproduction" run if `extensions.enabled` defaults drift | Silent deviation from the paper | `tests/test_reproduction_targets.py` asserts `extensions.enabled == []` for every config under `configs/experiments/` that is tagged `reproduction: true` |
| `VitAdapter` for ViT-L or Swin (COCO scope, currently out-of-scope per audit §10) may not fit the same Protocol cleanly (e.g. windowed attention) | Interface may need extension when scope expands | Protocol is intentionally minimal (blocks/mha/mlp/head/gflops); a Swin adapter can implement it by mapping window-attention into the same `MhaView` shape, revisit only if/when Swin work actually starts |
| Content-addressed cache correctness depends on the "config sub-tree a stage reads" being exhaustively declared | Stale cache hit if a stage silently reads an undeclared config field | Each `PipelineStage` must declare `config_fingerprint_fields: tuple[str, ...]`; a lint test diffs this list against actual attribute access (static check) — flagged as a Phase 2 test to add |
| Single-GPU, single-process design has no fault tolerance for the 10k-step SKP run | A crash mid-SKP loses progress | `SkpTrainer` checkpoints mask/beta state every `eval_every` steps (already a config key) to the run dir, independent of the cache layer, so a crash resumes rather than restarts |

---

## 13. Justification for Every Module

- **`core/interfaces.py`** — single place all cross-layer contracts live; without it,
  "don't reach into a sibling's internals" has no enforcement mechanism.
- **`registry/`** — generic name→implementation lookup used by `models`,
  `extensions`, and `pipeline.stages`; this is the concrete mechanism for
  "capability discovery" instead of keyword/if-elif dispatch.
- **`models/adapter.py` + `timm_adapter.py`** — isolates the only place that
  knows timm's specific attribute layout (e.g. `blocks[i].attn.qkv`); if timm's
  API changes, one file changes.
- **`data/sub_task.py`** — owns parsing of the official `T*-N.txt` files;
  currently only referenced in the audit doc, not yet code — this is the
  concrete home for audit §4/§6.1.
- **`data/imagenet.py`** — dataset + transform construction only; kept separate
  from `sub_task.py` so class-list parsing is reusable for non-ImageNet datasets
  later (audit §10 lists CIFAR as future scope).
- **`data/calibration_sampler.py`** — owns "how K images are chosen"; separated
  from `feature_extractor.py` because sampling strategy is exactly the kind of
  thing an extension wants to swap (paper default: random).
- **`skp/binarizer.py`** — the STE forward/backward (Eq. 3, audit §6.4) is a
  self-contained autograd primitive; keeping it out of `mask_learner.py` means
  it is independently unit-testable against the closed-form threshold math.
- **`skp/trainer.py`** — the 10k-step optimization loop is an orchestration
  responsibility distinct from *owning* the mask parameters (`mask_learner.py`);
  splitting them lets the trainer be swapped (e.g. different step counts for
  DeiT-S/T) without touching parameter definitions.
- **`skp/head_focus.py`** — a one-shot weight mutation (audit §6.3) with its own
  config keys (`non_target_bias`); it is not "learning" and does not belong in
  the trainer.
- **`ofp/rho.py`** — the rho polynomial is a pure function of `pruning_rate`
  (audit §3 table); extracting it turns it into a `Strategy`, which is exactly
  the seam needed for "optimal accuracy above paper" experiments with
  alternative energy-ratio schedules.
- **`ofp/dimension_planner.py`** — Algorithm 1 (block-uniform `e_l'`
  allocation, Eq. 10/33) is a planning decision, not part of the SVD math or
  the closed-form solve; separating it is what lets `adaptive_block_pruning.py`
  exist as a drop-in alternative planner.
- **`eval/gflops.py`** — Eq. 13 is used by *both* `dimension_planner.py`
  (e_prune from GFLOPs delta, audit §6.9) and `eval/evaluator.py` (reporting);
  a shared, single-owner implementation prevents two GFLOPs formulas drifting
  apart.
- **`hardware/profile.py`** — translates a declarative profile into concrete
  runtime knobs (AMP dtype, checkpointing, chunk size); isolates the only place
  that queries `torch.cuda` device properties.
- **`cache/`** — see §10; isolates the only place that computes cache keys and
  touches the filesystem for intermediate artifacts, distinct from
  `ExperimentContext`'s run-directory/provenance responsibility.
- **`extensions/`** — see §9/§11; the *only* package allowed to contain
  non-paper logic, so a reviewer auditing "faithful reproduction" only needs to
  read `extensions.enabled` in a config plus this one folder.
- **`pipeline/`** — see §5/§7; the only package that knows the *order* of SKP,
  head-focus, OFP, and eval, so that order is declared once instead of implied
  by call order inside a script.
- **`scripts/run_experiment.py`** — thin CLI: parse args, load config, build
  `ExperimentContext`, hand off to `PipelineRunner`. No algorithm logic, matching
  its existing Phase 1 role.

---

### Summary of What Changes vs. Phase 1

- No public API removed or renamed.
- Every existing stub in `skp/` and `ofp/` gets its placeholder body implemented;
  three responsibilities are extracted into new sibling files because the stub
  docstrings already described more than one job each.
- Five new packages (`models`, `data`, `cache`, `hardware`, `registry`) and one
  new orchestration package (`pipeline`) are added — all new, none replacing
  existing code.
- `extensions/` is the single, explicit, opt-in location for anything that goes
  beyond the paper; it is empty by default and never activates itself.
