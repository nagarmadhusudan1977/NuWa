# NuWa Phase 2+ — Module Implementation Specifications

Specification only, no code. Reference shapes assume DeiT-Base/16 @ 224²:
`d=768, N=197 (196 patches + CLS), H=12 heads, head_dim=64, e=3072 (MLP hidden), L=12 blocks, C=1000 classes`.
Where a module is backbone-agnostic, shapes are given symbolically (`d, N, H, e, L, C`).

---

## L1 — Foundation

### `nuwa/utils/{env,git,seed,logging}.py` *(existing, unchanged — summarized for completeness)*

**Purpose:** Zero-dependency primitives with no knowledge of NuWa's domain.
**Responsibilities:** `env.py` captures Python/torch/CUDA/driver versions; `git.py` reads commit hash + dirty flag; `seed.py` sets `random`/`numpy`/`torch`/`torch.cuda` seeds; `logging.py` configures a root logger with console + optional file handler.
**Public APIs:** `capture_environment() -> dict`; `get_git_info() -> dict`; `set_seed(seed: int) -> None`; `setup_logging(level: str, log_to_file: bool, log_file: Path) -> None`.
**Internal classes:** none (function modules).
**Inputs/Outputs:** primitive types only (`int`, `str`, `Path`); no tensors.
**Dependencies:** stdlib + `torch` (for seeding CUDA RNG only).
**Configuration:** consumed via `LoggingConfig`/`ExperimentConfig`, no new keys.
**Error handling:** `git.py` must not raise if `.git` is absent (returns `{"commit": None, "dirty": None}`); `env.py` must not raise if CUDA is unavailable (`torch.cuda.is_available()` guarded).
**Unit testing:** mock `subprocess.run` for git; assert `set_seed` produces identical `torch.randn` sequences across two calls.
**Performance:** negligible; called once per run.

---

## L2 — Core

### `nuwa/core/config.py` *(existing, extended)*

**Purpose:** Single source of truth for all run parameters; converts YAML text into a validated, typed object graph.
**Responsibilities:** load/merge YAML (`default.yaml` + hardware profile + experiment override), validate via Pydantic, derive computed fields (`rho`), resolve path interpolation.
**Public APIs:**
- `load_config(experiment_config_path, base_config_path=None, hardware_profile_path=None) -> NuWaConfig`
- `config_to_dict(config: NuWaConfig) -> dict`
**Internal classes:** `NuWaConfig`, `ExperimentConfig`, `ModelConfig`, `DatasetConfig`, `SKPConfig`, `OFPConfig`, `LoggingConfig` *(existing)*; **new:** `HardwareConfig`, `CacheConfig`, `PipelineConfig`, `ExtensionsConfig` (Pydantic `BaseModel`s, same style as existing).
**Inputs:** file paths (str/Path) to YAML files.
**Outputs:** `NuWaConfig` instance (in-memory), no tensors.
**Dependencies:** `pyyaml`, `pydantic`; no dependency on `torch` or any L3+ package (config must stay import-light so any module can type-hint against it without a heavy import chain).
**Configuration:** *is* the configuration layer; new blocks (`hardware`, `cache`, `pipeline`, `extensions`) documented in architecture §8.
**Error handling:** `FileNotFoundError` for missing YAML (existing behavior preserved); Pydantic `ValidationError` propagates unmodified — must not be swallowed, since silent defaulting on a malformed config is exactly the failure mode a reproduction system cannot tolerate; three-way merge order must be deterministic (`default → hardware profile → experiment override`, later wins) and unit-tested explicitly.
**Unit testing:** table-driven merge tests (`base={} , override={} -> expected`); round-trip test (`config_to_dict(load_config(x)) == expected dict`); a **layering test** asserting `nuwa/core/config.py` imports nothing from `nuwa/models`, `nuwa/skp`, `nuwa/ofp` (import-graph introspection via `ast` or `importlib`).
**Performance:** loaded once per run; no hot-path concern.

### `nuwa/core/experiment.py` *(existing, unchanged in signature)*

**Purpose:** Own the lifecycle of a single reproducible run (directory, provenance, seeding, logging bootstrap).
**Responsibilities:** create `runs/<name>/<timestamp>/`; write `config.yaml`, `provenance.json`, placeholder `metrics.json`; call `set_seed`; call `setup_logging`.
**Public APIs:** `ExperimentContext(config: NuWaConfig)`; `.log_startup() -> None`; `.run_dir: Path`; `.provenance: dict`.
**Internal classes:** `ExperimentContext` only.
**Inputs:** `NuWaConfig`.
**Outputs:** filesystem side effects (`config.yaml`, `provenance.json`, `metrics.json`, `experiment.log`); no return value beyond `self`.
**Dependencies:** `nuwa/core/config.py`, `nuwa/utils/{env,git,logging,seed}.py`.
**Configuration:** reads `experiment.*`, `logging.*`.
**Error handling:** directory creation is `mkdir(parents=True, exist_ok=True)` — must not fail on rerun of the same experiment name (timestamp subfolder guarantees uniqueness); if `run_dir` write fails (disk full, permissions) raise immediately rather than continuing silently, since an experiment without provenance is scientifically invalid.
**Unit testing:** `tmp_path`-based test asserting all four artifact files exist with correct schema after construction; test that two `ExperimentContext`s built in the same second do not collide (timestamp includes seconds; if flaky, add a monotonic disambiguator — flag as a **found-elsewhere check**: this exact race applies to any other module that timestamps a directory name, none currently exist, but `cache/disk_backend.py` must NOT use timestamps for its keys for this reason — see Cache spec).
**Performance:** filesystem I/O only, once per run.

### `nuwa/core/interfaces.py` *(new)*

**Purpose:** The one file every cross-layer contract is declared in, so "no reaching into a sibling's internals" is mechanically checkable.
**Responsibilities:** define `Protocol` classes only — no logic, no default implementations, no imports of concrete L3/L4 modules (a `Protocol`-only file must be importable from anywhere without pulling in `torch`-heavy code beyond typing needs).
**Public APIs (all `typing.Protocol`):**
- `VitAdapter`: `.name: str`, `.blocks() -> Sequence[BlockView]`, `.embed_dim() -> int`, `.num_patches() -> int`, `.mha(block) -> MhaView`, `.mlp(block) -> MlpView`, `.head() -> ClassifierView`, `.gflops() -> float`, `.state_dict() -> dict`, `.load_state_dict(dict) -> None`
- `BlockView` (dataclass): `.index: int`, `.mha: MhaView`, `.mlp: MlpView`
- `MhaView` (dataclass): `.w_q, .w_k, .w_v, .w_o: Tensor`, `.b_q, .b_k, .b_v, .b_o: Tensor | None`, `.num_heads: int`, `.head_dim: int`
- `MlpView` (dataclass): `.w_1, .w_2: Tensor`, `.b_1, .b_2: Tensor | None`, `.activation: Callable`, `.hidden_dim: int`
- `ClassifierView` (dataclass): `.weight: Tensor`, `.bias: Tensor | None`
- `Strategy[TIn, TOut]`: `.key: str`, `.__call__(input: TIn, config: Any) -> TOut`
- `CacheBackend`: `.get(key: str) -> bytes | None`, `.put(key: str, value: bytes) -> None`, `.key_for(*parts: Hashable) -> str`
- `PipelineStage`: `.name: str`, `.requires: tuple[str, ...]`, `.config_fingerprint_fields: tuple[str, ...]`, `.run(ctx, state) -> PipelineState`
- `MetricSink`: `.record(run_dir: Path, metrics: dict) -> None`
**Internal classes:** the dataclasses above (data carriers, not behavior).
**Inputs/Outputs:** N/A — pure type contracts.
**Dependencies:** `typing`, `dataclasses`, `torch.Tensor` (type-only import).
**Configuration:** none.
**Error handling:** N/A (structural typing; a `mypy`/`pyright` check in CI is the enforcement mechanism, not a runtime exception).
**Unit testing:** a **conformance test suite** (`tests/test_interfaces_conformance.py`) that, for every registered `VitAdapter` implementation, asserts `isinstance(instance, VitAdapter)` under `@runtime_checkable`, and that every `BlockView` returned has non-`None` tensors of matching dtype/device.
**Performance:** none (compile-time/type-check concern only).

---

## L3 — Capability Services

### `nuwa/registry/__init__.py` *(new)*

**Purpose:** Generic name → implementation lookup, the single mechanism replacing keyword/if-elif dispatch anywhere in the system.
**Responsibilities:** register callables/classes under a string key within a namespace (`"model"`, `"rho"`, `"mlp_target"`, `"sampling"`, `"pipeline_stage"`, `"cache_backend"`, `"extension"`); resolve by key; list available keys per namespace (for error messages and `--list` CLI flags).
**Public APIs:**
- `Registry[T]` generic class: `.register(key: str) -> Callable[[T], T]` (decorator), `.get(key: str) -> T`, `.list() -> list[str]`, `.contains(key: str) -> bool`
- Module-level singletons: `MODEL_REGISTRY`, `RHO_REGISTRY`, `MLP_TARGET_REGISTRY`, `SAMPLING_REGISTRY`, `PIPELINE_STAGE_REGISTRY`, `CACHE_BACKEND_REGISTRY`, `EXTENSION_REGISTRY`
**Internal classes:** `Registry[T]` (wraps a `dict[str, T]`), `RegistryError(KeyError)` (raised with a message listing valid keys).
**Inputs:** registration calls at import time (decorator usage in `models/registry_entries.py`, `ofp/rho.py`, `extensions/*`, etc.).
**Outputs:** resolved implementation instance/class.
**Dependencies:** stdlib only (`typing`, `dataclasses`); zero dependency on any L3+ package — every other L3/L4 package depends on `registry`, never the reverse.
**Configuration:** registry keys are what config string values (`ofp.rho_strategy: polynomial`) resolve against.
**Error handling:** `.get()` on an unknown key raises `RegistryError` with the exact requested key and the sorted list of valid keys — this is the primary defense against silent typos in YAML (e.g. `rho_strategy: polynomal`), which would otherwise fail with an opaque `KeyError` deep in `ofp/svd_engine.py`.
**Unit testing:** duplicate-registration test (registering the same key twice must raise, not silently overwrite — a common source of "which strategy actually ran" bugs); unknown-key test asserts the error message contains all valid keys; test that `PIPELINE_STAGE_REGISTRY` import order does not affect resolution (import in isolation, populate via explicit `import nuwa.skp.stages` before resolving).
**Performance:** O(1) dict lookup; irrelevant at scale.

### `nuwa/models/adapter.py` *(new)*

**Purpose:** Define what a "backbone" must provide to the rest of the system, independent of the underlying library (timm, torchvision, custom).
**Responsibilities:** house `VitAdapter`'s companion **abstract base** (a concrete-but-unimplemented class, distinct from the pure `Protocol` in `core/interfaces.py`) that provides shared boilerplate (e.g. `state_dict`/`load_state_dict` delegating to an internal `nn.Module`), so real adapters (`timm_adapter.py`) implement only the model-specific accessor methods.
**Public APIs:** `class BaseVitAdapter(VitAdapter, ABC)`: abstract `_blocks_impl()`, `_mha_impl(block)`, `_mlp_impl(block)`, `_head_impl()`; concrete `blocks()`, `mha()`, `mlp()`, `head()`, `state_dict()`, `load_state_dict()`, `gflops()` (delegates to `eval/gflops.py` with shapes read from `blocks()`).
**Internal classes:** `BaseVitAdapter`.
**Inputs:** a loaded `torch.nn.Module` instance (injected at construction, not created here — construction is `timm_adapter.py`'s job).
**Outputs:** `BlockView`/`MhaView`/`MlpView`/`ClassifierView` instances wrapping *views* (not copies) of the underlying module's parameter tensors.
**Tensor shapes (DeiT-Base):** `w_q, w_k, w_v ∈ R^{d×d} = R^{768×768}`, `w_o ∈ R^{d×d}`, `b_* ∈ R^{768}`; `w_1 ∈ R^{e×d} = R^{3072×768}`, `w_2 ∈ R^{d×e} = R^{768×3072}`, `b_1 ∈ R^{3072}`, `b_2 ∈ R^{768}`; classifier `weight ∈ R^{C×d} = R^{1000×768}`.
**Dependencies:** `core/interfaces.py`, `torch`.
**Configuration:** none directly (model name/checkpoint is `models/timm_adapter.py`'s concern).
**Error handling:** if the wrapped module lacks an expected submodule (e.g. no `.attn.qkv`), raise `AdapterCompatibilityError` at `blocks()` call time with the module's actual attribute list in the message, not a bare `AttributeError` three frames deep.
**Unit testing:** construct with a minimal fake `nn.Module` (2 blocks, small `d`) and assert `blocks()` returns views whose `.data_ptr()` matches the underlying parameters (proving no copy occurred — critical, since `pruning_executor.py` mutates through these views).
**Performance:** view construction must be O(1) per block (no tensor copy); verified by the data_ptr test above.

### `nuwa/models/timm_adapter.py` *(new)*

**Purpose:** The only file that knows timm's concrete attribute layout for DeiT/ViT models.
**Responsibilities:** load a timm model by name/checkpoint, wrap it in `BaseVitAdapter`, map timm's `blocks[i].attn.qkv` (fused QKV) into the split `w_q/w_k/w_v` views the rest of the system expects.
**Public APIs:** `class TimmVitAdapter(BaseVitAdapter)`: `TimmVitAdapter.load(name: str, pretrained: bool, checkpoint: str | None, device: str) -> TimmVitAdapter`.
**Internal classes:** `TimmVitAdapter`; private `_split_qkv(fused: Tensor, d: int) -> tuple[Tensor, Tensor, Tensor]` (slices a fused `(3d, d)` weight into three `(d, d)` weights — timm stores QKV as one Linear for efficiency, but `MhaView` requires the paper's split form for Eq. 7-9).
**Inputs:** `model.name` (e.g. `"deit_base_patch16_224"`), `model.pretrained: bool`, `model.checkpoint: str | None`.
**Outputs:** `TimmVitAdapter` instance; `.gflops()` returns `17.57` (±tolerance) for unpruned DeiT-Base, matching audit doc target.
**Tensor shapes:** fused `qkv.weight ∈ R^{3·768×768}` → split into three `R^{768×768}`; `.head_dim = 768/12 = 64`.
**Dependencies:** `timm`, `torch`, `models/adapter.py`, `models/registry_entries.py` (registers itself).
**Configuration:** `model.name`, `model.pretrained`, `model.checkpoint`.
**Error handling:** unknown `model.name` for timm → wrap timm's `RuntimeError` into `AdapterCompatibilityError` naming the requested string and suggesting `MODEL_REGISTRY.list()`; checkpoint path not found → `FileNotFoundError` before any GPU allocation (fail fast, don't allocate then fail).
**Unit testing:** load `deit_base_patch16_224` (small integration test, network-gated/skippable in CI) and assert `.gflops()` within 1% of 17.57 (this is audit doc checklist item 1 made executable); assert `_split_qkv` reconstructs the original fused tensor when concatenated back (`torch.cat([w_q, w_k, w_v]) == qkv.weight`).
**Performance:** one-time model load (~330MB fp32 for DeiT-Base); `_split_qkv` must return **views** via `torch.split`, not `.clone()`, to avoid doubling VRAM on a 4GB card.

### `nuwa/models/registry_entries.py` *(new)*

**Purpose:** Declarative list of supported backbones — the only file edited to add a new model family entry point (not new adapter *logic*, just registration).
**Responsibilities:** `@MODEL_REGISTRY.register("deit_base_patch16_224")` etc. for `deit_base/small/tiny_patch16_224`, `vit_large_patch16_224` (audit §6.13 checkpoint list), each mapped to `TimmVitAdapter.load` with the matching name.
**Public APIs:** none beyond side-effecting registration; imported once at startup (`nuwa/models/__init__.py` imports this module to populate the registry).
**Internal classes:** none.
**Inputs/Outputs:** N/A.
**Dependencies:** `registry`, `models/timm_adapter.py`.
**Configuration:** `model.name` values must match keys registered here.
**Error handling:** N/A (see `registry.get()` error handling above).
**Unit testing:** assert every key in `docs/reproduction_audit.md` §6.13's checkpoint list (`deit_base`, `deit_small`, `deit_tiny`, `vit_large`) is present in `MODEL_REGISTRY.list()` — this test fails loudly if a future paper-scope addition (e.g. Swin for COCO, audit §10) is used without first being registered.
**Performance:** negligible (import-time side effect).

### `nuwa/data/sub_task.py` *(new)*

**Purpose:** Own parsing and validation of the official ImageNet sub-task class-list files (audit §4/§6.1).
**Responsibilities:** parse `data/sub_task/imagenet/T{k}-{n}.txt` into an ordered list of ImageNet-1K class indices; validate count matches the filename's `n`.
**Public APIs:** `load_sub_task(name: str, root: Path) -> SubTask`; `SubTask` dataclass: `.name: str`, `.class_ids: tuple[int, ...]`, `.size: int`.
**Internal classes:** `SubTask` (frozen dataclass).
**Inputs:** `dataset.sub_task: str` (e.g. `"T1-10"`), `dataset.sub_task_file: str | None` (override path).
**Outputs:** `SubTask` with `class_ids` in file order (order matters for reproducibility of any downstream deterministic sampling).
**Dependencies:** stdlib `pathlib`; no `torch` dependency (pure data).
**Configuration:** `dataset.sub_task`, `dataset.sub_task_file`.
**Error handling:** if parsed count ≠ the `n` encoded in the filename (e.g. `T1-10` but 9 lines found), raise `SubTaskIntegrityError` immediately — a silently-short sub-task would produce Table-1-incomparable numbers without any visible error, the exact class of bug this module exists to prevent; duplicate class IDs within a file → raise (paper defines sub-tasks as class *sets*).
**Unit testing:** parametrized over all nine official files (S1–S9) asserting `size` matches audit doc §4 table (`10,10,10,25,25,25,50,50,50`); malformed-file fixture (wrong count) asserts `SubTaskIntegrityError`.
**Performance:** trivial (≤50 lines parsed once per run); no caching needed.

### `nuwa/data/imagenet.py` *(new)*

**Purpose:** Construct the `Dataset`/`DataLoader` for a given sub-task, with transforms matching timm's expected preprocessing.
**Responsibilities:** filter an ImageNet root to only the images whose label ∈ `SubTask.class_ids`; apply timm's `resolve_data_config` transform (resize/crop/normalize matching the checkpoint's pretraining config, per audit §6.13); expose separate calibration-pool and test-split views of the same sub-task.
**Public APIs:** `build_dataset(sub_task: SubTask, root: Path, split: Literal["calibration","test"]) -> Dataset`; `build_dataloader(dataset, batch_size, shuffle, seed) -> DataLoader`.
**Internal classes:** `SubTaskImageFolder(torch.utils.data.Dataset)` (wraps `torchvision.datasets.ImageFolder`-style indexing filtered to `class_ids`, exposes original ImageNet label, not a remapped |S|-way label — audit §6.14).
**Inputs:** `SubTask`, `dataset.root: Path`.
**Outputs:** batches of `(image: Tensor[B,3,224,224], label: Tensor[B] — original ImageNet-1K indices)`.
**Tensor shapes:** `image ∈ R^{B×3×224×224}` (timm default for `deit_base_patch16_224`), `label ∈ Z^{B}` with values in `[0, 999]`.
**Dependencies:** `torch`, `torchvision`, `timm.data`, `data/sub_task.py`.
**Configuration:** `dataset.root`, `dataset.name`, `skp.batch_size` (calibration split during SKP), `ofp.calibration_samples` (K).
**Error handling:** `dataset.root` missing/empty → `FileNotFoundError` naming the expected ImageFolder layout; zero images found for a given `class_id` → `SubTaskIntegrityError` (reuses the exception from `sub_task.py`, since it is the same integrity class of problem — **found-elsewhere check**: any module that filters-then-assumes-non-empty must raise this same error type, not silently proceed with fewer classes).
**Unit testing:** fixture with a tiny fake ImageFolder (3 classes, 2 images each) asserts filtering keeps only requested classes and preserves original label indices (not 0..N remap); assert `test` split and `calibration` split are disjoint if `dataset.calibration_holdout: true` (new config flag, default `false` to match paper's use of the same D_S for both, per audit — flagged as **explicit, documented deviation only if enabled**).
**Performance:** `DataLoader(num_workers>0, pin_memory=True)` on a 4GB-VRAM/likely modest-CPU box — `num_workers` must be config-driven (`dataset.num_workers`, default derived from `os.cpu_count()`), never hardcoded, since a low-core dev machine and a shared cluster node need different values.

### `nuwa/data/calibration_sampler.py` *(new)*

**Purpose:** Own "which K images are selected for OFP calibration" as a pluggable `Strategy`, since this is the one axis the paper explicitly says is swappable ("random" per audit §3) and where an extension is most likely to move the needle.
**Responsibilities:** given a calibration-pool `Dataset` and `K`, return exactly `K` indices deterministically from `experiment.seed`.
**Public APIs:** `Strategy["calibration_sampling"]` implementations: `RandomSampling.__call__(dataset, k, seed) -> list[int]` (paper default, registered as `"random"`); registered separately in `extensions/calibration_diversity.py` is `"activation_diverse"` (not defined here — this file only defines the default).
**Internal classes:** `RandomSampling`.
**Inputs:** `Dataset` (length), `k: int`, `seed: int`.
**Outputs:** `list[int]` of length `k`, indices into the dataset.
**Dependencies:** `numpy` or `torch.Generator` (seeded, not global RNG state — must not perturb global `torch` RNG used elsewhere in the pipeline, i.e. use a **local** `torch.Generator(device="cpu").manual_seed(seed)`).
**Configuration:** `ofp.calibration_samples`, `ofp.sampling` (registry key), `experiment.seed`.
**Error handling:** `k > len(dataset)` → raise `ValueError` with both numbers in the message (silently sampling with replacement would silently violate audit §3's "K=128 random calibration samples" spec).
**Unit testing:** same `seed` → identical index list across two calls (determinism); different `seed` → different lists (sanity); `k > len(dataset)` raises.
**Performance:** O(k); irrelevant at scale.

### `nuwa/cache/backend.py` *(new)*

**Purpose:** Declare the cache contract; no storage logic lives here.
**Responsibilities:** Protocol re-export/narrowing of `core.interfaces.CacheBackend` plus a shared `key_for()` reference implementation (SHA-256 over a canonical JSON encoding of the parts), so every backend hashes identically.
**Public APIs:** `def canonical_key(*parts: Hashable) -> str` (shared helper); `class CacheBackend(Protocol)` (re-exported).
**Internal classes:** none.
**Inputs:** hashable parts (checkpoint hash string, stage name, config sub-tree as a sorted-key dict).
**Outputs:** hex digest string, ≤ 64 chars, filesystem-safe.
**Dependencies:** stdlib `hashlib`, `json`.
**Configuration:** none directly.
**Error handling:** non-JSON-serializable part (e.g. a raw `Tensor` passed by mistake) → raise `TypeError` at key-construction time, not a confusing downstream cache-miss — this is a **found-elsewhere risk**: any future stage author who passes a tensor into `key_for` instead of its hash must get an immediate, loud error.
**Unit testing:** same logical parts in different dict key order → identical key (canonicalization test); a tensor argument raises `TypeError`.
**Performance:** hashing a small config dict is microseconds; not a bottleneck.

### `nuwa/cache/disk_backend.py` *(new)*

**Purpose:** The only Phase 2 concrete `CacheBackend` — local filesystem, content-addressed.
**Responsibilities:** store/retrieve byte blobs under `cache.dir/<key[:2]>/<key>.bin` (two-level sharding to avoid huge flat directories); atomic writes (write to temp file, `os.replace`) so a crash mid-write never leaves a corrupt cache entry that a future run would trust.
**Public APIs:** `class DiskCacheBackend(CacheBackend)`: `.get(key) -> bytes | None`, `.put(key, value) -> None`, `.key_for(*parts) -> str` (delegates to `cache/backend.py`).
**Internal classes:** `DiskCacheBackend`.
**Inputs:** `cache.dir: Path`, `cache.enabled: bool`.
**Outputs:** filesystem blobs; `torch.save`/`torch.load` (or `safetensors`) used by *callers* (e.g. `SkpTrainer`) to (de)serialize tensors into the `bytes` this backend stores — this module stays tensor-format-agnostic, storing opaque bytes only.
**Dependencies:** stdlib `pathlib`, `os`, `tempfile`; registered under `CACHE_BACKEND_REGISTRY["disk"]`.
**Configuration:** `cache.backend`, `cache.dir`, `cache.enabled`.
**Error handling:** `cache.enabled: false` → `.get()` always returns `None`, `.put()` is a no-op (single `if` at the top of each method, not scattered `if cache_enabled` checks across every caller — **this is itself a fix for a pattern**: without this, every stage would need its own enable/disable branch); disk-full on `.put()` → log a WARNING and continue without caching (a cache write failure must never fail the experiment — caching is an optimization, not a correctness requirement) — contrast with `core/experiment.py` where a provenance write failure *must* raise, since that IS a correctness requirement; this asymmetry is deliberate and documented here so a future maintainer doesn't "fix" one to match the other.
**Unit testing:** put/get round-trip; corrupted-blob simulation (truncate a file, assert `.get()` returns `None` or raises a typed `CacheCorruptionError` rather than a raw `pickle` exception — decide and test one behavior); disk-full simulated via a monkeypatched `os.replace` raising `OSError`, assert `.put()` logs and does not propagate.
**Performance:** must not block the GPU pipeline — `.put()` for large tensors (e.g. anchor model state_dict, ~330MB) should be usable from a background thread/executor in `pipeline/runner.py` (I/O bound, not CPU/GPU bound); this module's methods themselves stay synchronous and simple, threading is the caller's concern (keeps this module single-responsibility).

### `nuwa/hardware/profile.py` *(new)*

**Purpose:** Translate a declarative hardware profile into concrete runtime knobs, isolating all `torch.cuda` device queries to one file.
**Responsibilities:** load `hardware/profiles/<name>.yaml`; resolve `amp: auto` into an actual dtype (`bf16` if supported else `fp16` else off) by querying `torch.cuda.get_device_capability()` **only when `auto`**; resolve `gradient_checkpointing: auto` based on free VRAM vs. a profile-declared threshold; resolve `max_calibration_chunk: auto` similarly.
**Public APIs:** `class HardwareProfile`: `HardwareProfile.resolve(config: HardwareConfig) -> ResolvedHardwarePlan`; `ResolvedHardwarePlan` dataclass: `.amp_dtype: torch.dtype | None`, `.gradient_checkpointing: bool`, `.calibration_chunk_size: int`, `.device: torch.device`.
**Internal classes:** `HardwareProfile`, `ResolvedHardwarePlan`.
**Inputs:** `hardware.*` config block, plus live `torch.cuda.mem_get_info()` when any field is `auto`.
**Outputs:** `ResolvedHardwarePlan` consumed by `SkpTrainer` (AMP context, checkpointing flag) and `FeatureExtractor`/`ActivationCollector` (chunk size).
**Dependencies:** `torch`, `yaml`; `core/config.py` (for `HardwareConfig` type).
**Configuration:** `hardware.profile`, `hardware.amp`, `hardware.gradient_checkpointing`, `hardware.max_calibration_chunk`.
**Error handling:** no CUDA device available and profile requires GPU → raise `HardwareUnavailableError` with a clear message rather than silently falling back to CPU (CPU execution of a 10k-step SKP loop would be a multi-day silent surprise, not a graceful degradation); unknown `hardware.profile` name → same pattern as `registry.get()` (list valid profile files found under `hardware/profiles/`).
**Unit testing:** mock `torch.cuda.mem_get_info` to simulate 4GB vs 24GB and assert `gradient_checkpointing` resolves `True` vs `False` respectively for the same profile threshold; mock `get_device_capability` to simulate pre-Ampere vs Ampere+ and assert `bf16` vs `fp16` selection.
**Performance:** resolution happens once at pipeline start; `mem_get_info` calls are cheap (single CUDA driver call).

### `nuwa/hardware/profiles/rtx3050_4gb.yaml` *(new, data not code)*

**Purpose:** Declarative profile — the only artifact that changes when supporting a new GPU.
**Responsibilities:** declare `vram_gb: 4`, `gradient_checkpointing_threshold_gb: 6` (below this, force checkpointing on), `default_amp: fp16`, `default_calibration_chunk: 16` (images per micro-batch during OFP forward passes).
**Public APIs:** N/A (data file, schema validated by `HardwareConfig` in `core/config.py`).
**Configuration:** none (it *is* configuration).
**Error handling:** schema violations caught by Pydantic on load, same as any config file.
**Unit testing:** schema validation test only.
**Performance:** N/A.

### `nuwa/extensions/*.py` *(new — three initial modules; contract file `README.md` non-code)*

Each extension module follows the identical shape, so specified once with per-module deltas:

**Purpose (shared):** Provide an alternative, non-default `Strategy`/`PipelineStage` implementation that a config may opt into; must never execute unless explicitly named in `extensions.enabled` or a `*_strategy` config key.
**Responsibilities (shared):** implement one `Strategy` or `PipelineStage`; register under `EXTENSION_REGISTRY` (and the relevant typed registry, e.g. `SAMPLING_REGISTRY`) at import time; import time itself must be gated — `nuwa/extensions/__init__.py` only imports a submodule if its key appears in `config.extensions.enabled`, so disabled extensions never even execute their registration side effects (defense in depth beyond just "not selected").

- **`calibration_diversity.py`** — `ActivationDiverseSampling` (registered `"activation_diverse"` under `SAMPLING_REGISTRY`): selects K images maximizing pairwise activation-pattern diversity (greedy farthest-point selection on a cheap proxy embedding) instead of random sampling, hypothesis: better-conditioned `H^(l)` for the closed-form solve (Eq. 12) → lower reconstruction error at equal K. **Inputs:** calibration pool `Dataset`, `k`, a lightweight proxy adapter forward pass. **Outputs:** `list[int]`, length k. **Tensor shapes:** proxy embedding e.g. `R^{pool_size × 768}` (CLS token from one cheap forward pass over the pool, capped by `hardware.max_calibration_chunk`). **Error handling:** pool smaller than requested diversity window → fall back to random with a WARNING log (never silently — extension failures degrade to paper-default behavior, loudly).
- **`adaptive_block_pruning.py`** — `AdaptiveBlockPlanner` (registered `"adaptive"` under `MLP_TARGET_REGISTRY`): replaces Algorithm 1's uniform `e_l'` with a per-block allocation weighted by measured block sensitivity (e.g. accuracy drop from a quick single-block ablation on the calibration pool), still respecting the global sum constraint (Eq. 33). **Inputs:** same as `dimension_planner.py`'s default, plus a sensitivity score vector `R^{L}`. **Outputs:** `list[int]` length L, same contract as the default planner (drop-in). **Error handling:** if the adaptive allocation violates the GFLOPs budget after rounding to `align_to`, must clamp and re-normalize rather than silently exceeding the target — reuses `dimension_planner.py`'s constraint-check helper (shared, not duplicated — **duplication check**: this is exactly the kind of logic that must not be copy-pasted between the default and adaptive planner; both call a shared `enforce_sum_constraint()` utility in `ofp/dimension_planner.py`).
- **`post_ofp_lora_finetune.py`** — `LoraFinetuneStage` (registered `"post_ofp_lora_finetune"` under `PIPELINE_STAGE_REGISTRY`, `requires=("ofp",)`): optional low-rank-adapter recovery fine-tune on `V_E` using a small number of steps/images, explicitly the paper's "NuWa (FT)" variant (audit §10, out of initial baseline scope) — sized for 4GB via LoRA (rank-r adapters, base frozen) rather than full fine-tune. **Inputs:** `V_E` from `PipelineState`, a held-out subset of D_S, `extensions.lora.rank/lr/steps` config. **Outputs:** updated `V_E` state_dict, `PipelineState.metrics["lora_finetune"]` sub-dict. **Tensor shapes:** LoRA adapters `A ∈ R^{r×d_in}, B ∈ R^{d_out×r}` per targeted linear layer, `r` typically 4–16 ≪ `d`. **Error handling:** must assert `experiment.retrain == True` is explicitly set when this stage is enabled — running it while the config still claims `retrain: false` is a **contradiction the pipeline must refuse to run**, not silently allow (this is the exact "extension silently becomes baseline" risk called out in the architecture doc, made concrete here).

**Dependencies (all three):** `core/interfaces.py`, `registry`, the L4 package whose `Strategy`/`PipelineStage` type they implement; explicitly **not** imported by any L4 module.
**Unit testing (all three):** (a) registration test — importing the module populates the correct registry key; (b) opt-out test — with `extensions.enabled: []`, the module is never imported by `nuwa/extensions/__init__.py` (verified via `sys.modules` absence check); (c) contradiction test for `post_ofp_lora_finetune` — enabling it with `experiment.retrain: false` raises `ExtensionConfigError` before any GPU work starts.
**Performance:** each documents its own added cost in its docstring (e.g. diversity sampling adds one extra forward pass over the pool; LoRA fine-tune adds `extensions.lora.steps` × forward+backward passes) so a user opting in understands the wall-clock trade against the paper-default path.

---

## L4 — Algorithm

### `nuwa/skp/binarizer.py` *(new)*

**Purpose:** Implement Eq. 3's top-k binarization with a straight-through estimator as an isolated, independently testable autograd primitive.
**Responsibilities:** forward — given continuous mask `M` and scalar `beta`, compute `k = ceil(sigmoid(beta) * numel(M))`, return a binary mask keeping the top-`k` values of `M`; backward — `grad_M = grad_output` (straight-through), `grad_beta = sum(grad_output * M_bin)` (audit §6.4).
**Public APIs:** `class TopKBinarizer(torch.autograd.Function)`: `.forward(ctx, M: Tensor, beta: Tensor) -> Tensor`, `.backward(ctx, grad_output: Tensor) -> tuple[Tensor, Tensor]`; convenience wrapper `def apply_topk_binarize(M, beta) -> Tensor`.
**Internal classes:** `TopKBinarizer`.
**Inputs:** `M ∈ R^{e}` (per-block mask, `e = hidden_dim = 3072` for DeiT-Base MLP), `beta ∈ R^{1}` (scalar per block).
**Outputs:** `M_bin ∈ {0,1}^{e}`, same shape as `M`.
**Dependencies:** `torch` only.
**Configuration:** none directly (consumer `mask_learner.py` reads `skp.mask_init`, `skp.beta_init`).
**Error handling:** `k=0` (degenerate, `sigmoid(beta)→0`) must produce an all-zero mask, not raise — this is a valid (if extreme) point in the optimization trajectory and must not crash a 10k-step run at step 4000; `k > numel(M)` (ceil overshoot at `sigmoid(beta)→1`) must clamp to `numel(M)`.
**Unit testing:** gradcheck-style test comparing `grad_beta` against a finite-difference approximation for a small `M`; boundary tests at `beta → -∞` (k=0) and `beta → +∞` (k=numel); determinism test — identical `M, beta` on identical hardware/dtype yields identical `M_bin` (top-k ties broken consistently, e.g. by index, matching the official repo's `torch.topk` tie-break behavior per audit §6.4).
**Performance:** `torch.topk` is O(e log k); called once per MLP block per forward pass × 10k steps × 12 blocks — must run in the same AMP context as the rest of SKP (autocast-safe: cast `M`/`beta` to fp32 internally regardless of ambient AMP dtype, since top-k thresholding on fp16-rounded values could flip mask membership non-deterministically — **explicit design decision**, not an oversight).

### `nuwa/skp/mask_learner.py` *(existing stub → implemented)*

**Purpose:** Own the mask (`M`) and control-factor (`beta`) parameters for every MLP block and expose them for optimization.
**Responsibilities:** initialize `M` (ones, per `skp.mask_init`) and `beta` (5.0, per `skp.beta_init`) for each of `L` blocks; wire `TopKBinarizer` into each block's MLP forward such that the hidden activation is scaled by `M_bin` **post-GELU, pre-`W_2`** (audit §6.5, equivalent to scaling `W_2` columns); expose `.parameters()` grouped for the optimizer (`M` group at `lr_mask`, `beta` group at `lr_beta`).
**Public APIs:** `class MaskLearner`: `MaskLearner(adapter: VitAdapter, config: SKPConfig)`; `.mask_parameters() -> list[Tensor]`; `.beta_parameters() -> list[Tensor]`; `.install_hooks() -> RemovableHandle list` (registers forward hooks on each block's MLP per `adapter.mlp(block).activation` output point); `.binarized_masks() -> dict[int, Tensor]` (post-training snapshot); `.remove_hooks() -> None`.
**Internal classes:** `MaskLearner`; private `_MaskedMlpHook` (the installed forward hook closure, wrapped as a class for testability rather than an anonymous lambda).
**Inputs:** `VitAdapter` (frozen `V_B`), `SKPConfig`.
**Outputs:** during training — masked forward passes (no new external output, mutates activation flow in place); after training — `binarized_masks(): dict[block_index, Tensor[e]]`.
**Tensor shapes:** `M[l] ∈ R^{3072}`, `beta[l] ∈ R^{1}` per block, `l ∈ [0, 12)`.
**Dependencies:** `core/interfaces.py` (`VitAdapter`), `skp/binarizer.py`.
**Configuration:** `skp.mask_init`, `skp.beta_init`, `skp.apply_to` (must be `"mlp"` — audit §6.6; any other value raises, see below).
**Error handling:** `skp.apply_to != "mlp"` raises `NotImplementedError("SKP is MLP-only per paper Sec 3.2; MHA masking is not part of the reproduction target")` — this is a **deliberate guard against silent scope creep**, since the Pydantic `Literal["mlp"]` in `core/config.py` already prevents this at config-parse time, this is a defense-in-depth runtime assertion for callers that construct `SKPConfig` programmatically (e.g. tests, extensions) bypassing YAML; hook installation on a block lacking the expected `activation` attribute → `AdapterCompatibilityError` (reuses the type from `models/adapter.py`).
**Unit testing:** forward-pass equivalence test — with `M_bin` all-ones, masked MLP output must equal unmasked MLP output exactly (mask is a no-op at initialization, sanity check on hook wiring); with `M_bin` all-zero for one block, that block's MLP contribution must be exactly zero; hook removal test — after `.remove_hooks()`, forward pass matches the original unmodified adapter forward (no lingering hook state).
**Performance:** hooks add one elementwise multiply per block per forward (`R^{B×N×3072}` — negligible vs. attention/MLP matmul cost); memory overhead is `L × (3072 + 1)` floats for `M`/`beta`, trivial on 4GB.

### `nuwa/skp/trainer.py` *(new)*

**Purpose:** Own the 10k-step SKP optimization loop — orchestration only, no parameter ownership (that's `mask_learner.py`) and no binarization math (that's `binarizer.py`).
**Responsibilities:** build AdamW optimizer with two param groups (`lr_mask`, `lr_beta`) and shared `weight_decay`; iterate `skp.steps` batches of `skp.batch_size` (=1 per paper) from the calibration `DataLoader`; compute `nn.CrossEntropyLoss` over the full 1000-way head on original labels (audit §6.2, explicitly **not** a remapped |S|-way head); step optimizer; checkpoint mask/beta state every `skp.eval_every` steps to `run_dir/skp_checkpoints/step_<n>.pt` (crash-resume, per architecture §12 risk mitigation); consult `CacheBackend` before starting — if a cached anchor model exists for this exact config fingerprint, skip training entirely and load it.
**Public APIs:** `class SkpTrainer`: `SkpTrainer(adapter, mask_learner: MaskLearner, dataloader, config: SKPConfig, hardware_plan: ResolvedHardwarePlan, cache: CacheBackend)`; `.run() -> AnchorModelResult` (`AnchorModelResult` dataclass: `.state_dict: dict`, `.binarized_masks: dict[int, Tensor]`, `.training_loss_curve: list[float]`).
**Internal classes:** `SkpTrainer`, `AnchorModelResult`.
**Inputs:** frozen `VitAdapter` (`V_B`, `requires_grad=False` on all backbone params except mask/beta), calibration `DataLoader` yielding `(image[1,3,224,224], label[1])` batches.
**Outputs:** `AnchorModelResult` → consumed by `SkpStage` to produce `V_A`.
**Tensor shapes:** per-step batch `image ∈ R^{1×3×224×224}`, `logits ∈ R^{1×1000}`, `loss ∈ R^{}` (scalar).
**Dependencies:** `torch`, `skp/mask_learner.py`, `data/imagenet.py` (dataloader construction happens in the calling `SkpStage`, injected here), `hardware/profile.py` (`ResolvedHardwarePlan` for AMP autocast context), `cache/backend.py`.
**Configuration:** `skp.steps, batch_size, lr_mask, lr_beta, weight_decay, optimizer, lr_scheduler, eval_every`.
**Error handling:** NaN/Inf loss at any step → raise `TrainingDivergenceError` immediately with the step number and last 10 loss values (do not let a 10k-step run silently burn GPU-hours on a diverged trajectory — on a 4GB card every wasted hour is expensive); OOM mid-step → caught, logged with current AMP/checkpointing settings, re-raised as `HardwareBudgetExceededError` suggesting the user lower `hardware.max_calibration_chunk` or confirm `gradient_checkpointing` is on (actionable message, not a bare CUDA OOM traceback).
**Unit testing:** short-run test (`skp.steps=5`, tiny fake adapter) asserting loss is computed and optimizer state changes; checkpoint-resume test — kill after step 3 of a 5-step run (simulated), restart, assert final mask/beta values match an uninterrupted 5-step run bit-for-bit given the same seed (this is the concrete test for the crash-resume risk mitigation in architecture §12); cache-hit test — pre-populate the cache, assert `.run()` returns without any forward/backward calls (mock the adapter's `__call__` and assert zero invocations).
**Performance:** dominant cost in the whole pipeline on a 4GB card; must run under `hardware_plan.amp_dtype` autocast and `hardware_plan.gradient_checkpointing` (applied via `torch.utils.checkpoint` wrapping each block's forward, toggled by the resolved plan, never hardcoded on/off in this file).

### `nuwa/skp/head_focus.py` *(new)*

**Purpose:** One-shot post-SKP weight mutation suppressing non-target classes (audit §6.3), kept separate from the trainer because it is not a learned/optimized step.
**Responsibilities:** given the anchor model's `ClassifierView` and a `SubTask.class_ids`, set `weight` rows and `bias` entries for all classes **not** in `class_ids` to zero weight / `skp.non_target_bias` (default `-1e9`); leave target-class rows untouched.
**Public APIs:** `def apply_head_focus(adapter: VitAdapter, sub_task: SubTask, non_target_bias: float) -> None` (in-place mutation, matches audit's description of the official repo's `head_focus()`).
**Internal classes:** none (single function is the whole responsibility — no class needed, avoiding an unnecessary abstraction for a one-shot op).
**Inputs:** `VitAdapter.head() -> ClassifierView`, `SubTask.class_ids`, `float`.
**Outputs:** none (mutates `ClassifierView.weight`/`.bias` tensors in place); caller re-reads `adapter.state_dict()` afterward if a snapshot is needed.
**Tensor shapes:** `weight ∈ R^{1000×768}` (rows outside `class_ids` zeroed), `bias ∈ R^{1000}` (entries outside `class_ids` set to `non_target_bias`).
**Dependencies:** `core/interfaces.py`, `data/sub_task.py`.
**Configuration:** `skp.head_focus: bool` (gate), `skp.non_target_bias`.
**Error handling:** `skp.head_focus: false` → function is not called by `SkpStage` at all (not called-then-no-op — architecture principle: disabled features should not execute, per the extensions pattern above, applied consistently here too — **found-elsewhere consistency check**); `class_ids` containing an out-of-range index (≥1000 or <0) → raise `ValueError` before mutating any tensor (fail before partial mutation, not after — a half-mutated classifier head is worse than an unmutated one, since it fails silently-differently on rerun).
**Unit testing:** assert exactly `len(class_ids)` rows retain original weight values (`torch.equal`) and the remaining `1000 - len(class_ids)` rows are exactly zero; assert bias vector matches expected pattern exactly (`torch.allclose` for target entries, exact `== non_target_bias` for the rest); idempotency test — applying twice yields the same result as applying once (mutation must not compound).
**Performance:** O(1000×768) tensor op, negligible; runs once per experiment.

### `nuwa/ofp/rho.py` *(new)*

**Purpose:** Own the rho(alpha) energy-ratio function as a pluggable `Strategy`, isolating the one polynomial the paper hardcodes so it can be swapped by extensions without touching `svd_engine.py`.
**Responsibilities:** implement and register `"polynomial"` (paper default, audit §3: `rho = -0.41α³ + 0.14α² - 0.03α + 1.0`).
**Public APIs:** `Strategy["rho"]` implementation: `class PolynomialRho`: `.key = "polynomial"`, `.__call__(alpha: float, config: OFPConfig) -> float`.
**Internal classes:** `PolynomialRho`.
**Inputs:** `alpha = experiment.pruning_rate ∈ [0, 1)`.
**Outputs:** `rho ∈ (0, 1]` (energy retention target for SVD truncation).
**Dependencies:** `registry` (self-registers under `RHO_REGISTRY`).
**Configuration:** `ofp.rho_strategy` (default `"polynomial"`), `experiment.pruning_rate`.
**Error handling:** `alpha` outside `[0, 1)` → `ValueError` (already enforced by `ExperimentConfig`'s Pydantic `Field(ge=0.0, lt=1.0)`, but this module must not assume upstream validation always ran — e.g. an extension or test constructing `PolynomialRho` directly).
**Unit testing:** exact-value test at `alpha=0.40` (`rho ≈ 0.984`) and `alpha=0.60` (`rho ≈ 0.944`), matching audit §3's worked examples to the documented tolerance.
**Performance:** O(1); called once per experiment.

### `nuwa/ofp/svd_engine.py` *(existing stub → implemented)*

**Purpose:** Compute the MHA SVD truncation (Eq. 7-9) producing pruned `W_Q', W_K', W_V', W_O'`.
**Responsibilities:** for each block, form `W_QK = [W_Q; b_Q]ᵀ[W_K; b_K]` (bias concatenated per audit §6.8) and `W_VO` similarly; run SVD; truncate to the smallest rank meeting the `rho` energy threshold (Eq. 9), aligned up to `ofp.align_to` (multiples of 8); reconstruct `W_Q' = U_q[:, :r]·√S_q[:r]` with an additional `√(r/head_dim)` scale on the Q branch only (audit §6.7 — **no** such scaling on the V/O branch, an explicit asymmetry that must not be "corrected" by a future maintainer without re-reading audit §6.7).
**Public APIs:** `class SVDEngine`: `SVDEngine(config: OFPConfig)`; `.prune_block(mha: MhaView, rho: float) -> PrunedMhaResult` (`PrunedMhaResult` dataclass: `.w_q, .w_k, .w_v, .w_o: Tensor`, `.b_q, .b_k, .b_v, .b_o: Tensor | None`, `.new_qk_dim: int`, `.new_vo_dim: int`, `.retained_energy: float`).
**Internal classes:** `SVDEngine`, `PrunedMhaResult`.
**Inputs:** `MhaView` (original block weights), `rho: float`.
**Outputs:** `PrunedMhaResult` per block, `new_qk_dim`/`new_vo_dim` ≤ original `head_dim × num_heads = 768`, aligned to multiples of 8.
**Tensor shapes:** `W_QK ∈ R^{(d+1)×(d+1)} = R^{769×769}` (bias-augmented) per head-group (or per full `d` depending on whether SVD is per-head or whole-matrix — **must match official repo exactly**, audit doesn't disambiguate this explicitly, flagged in Risks below as an open verification item); `U, S, V` from `torch.linalg.svd`; truncated `W_Q' ∈ R^{r×d}`, `r ≤ d` and a multiple of 8.
**Dependencies:** `torch` (`torch.linalg.svd`), `core/interfaces.py`, `ofp/rho.py` (via `RHO_REGISTRY`).
**Configuration:** `ofp.align_to`, `ofp.rho` (or derived), `ofp.rho_strategy`.
**Error handling:** `torch.linalg.svd` non-convergence (rare but possible on ill-conditioned matrices) → catch `torch._C._LinAlgError`, retry once on CPU in fp64 (SVD is numerically sensitive; fp16/AMP must be disabled for this specific op regardless of ambient hardware plan — **explicit exception to the AMP policy**, documented here so it isn't "optimized away" later); resulting rank `r < 8` after alignment → raise `PruningBudgetError` (a block cannot be pruned to zero effective dimension — this indicates `rho`/`alpha` is set too aggressively for the given model, an actionable config error, not a crash).
**Unit testing:** reconstruction-error test — for `rho=1.0` (no truncation), verify `W_Q'ᵀW_K' ≈ W_QᵀW_K` (Eq. 7 objective at zero pruning is exact reconstruction, within SVD numerical tolerance); alignment test — `new_qk_dim % align_to == 0` for a range of `rho` values; Q-branch-only scaling test — assert `w_v`/`w_o` reconstruction does **not** include the `√(r/head_dim)` factor while `w_q` does (regression test directly encoding audit §6.7, the single easiest-to-regress detail in this module).
**Performance:** SVD on a `≤769×769` matrix is fast (milliseconds) even on CPU; running it in fp64 on CPU (per error-handling note) is a deliberate, small, one-time-per-block cost, not a hot loop — safe on 4GB VRAM since it doesn't touch GPU memory at all if executed on CPU by default for numerical stability (**design option to consider**: run SVD on CPU unconditionally, since matrices are small and CPU fp64 SVD avoids the fp16-AMP conflict entirely — flagged as a design decision to finalize in code review, not resolved here).

### `nuwa/ofp/dimension_planner.py` *(new)*

**Purpose:** Implement Algorithm 1 (block-uniform MLP dimension assignment, Eq. 10/33) as a planning step separate from SVD math and separate from the closed-form solve.
**Responsibilities:** given `e_prune` (total neurons to remove, derived from GFLOPs delta per audit §6.9) and current per-block `e_l`, compute `e_l' = min(e_l, floor((Σe_i − e_prune)/L))` for every block, then run `enforce_sum_constraint()` to correct any rounding drift so `Σe_l' = Σe_l − e_prune` exactly (Eq. 33).
**Public APIs:** `Strategy["mlp_target"]` implementation: `class UniformBlockPlanner`: `.key = "uniform"`, `.__call__(e_l: list[int], e_prune: int, align_to: int) -> list[int]`; shared helper `def enforce_sum_constraint(e_l_prime: list[int], target_sum: int, align_to: int) -> list[int]` (imported by `extensions/adaptive_block_pruning.py` — the shared-utility point noted earlier).
**Internal classes:** `UniformBlockPlanner`.
**Inputs:** `e_l: list[int]` length `L=12` (current MLP hidden dims, `3072` each pre-prune), `e_prune: int` (scalar, from GFLOPs budget), `align_to: int`.
**Outputs:** `e_l': list[int]` length `L`, each a multiple of `align_to`, summing to exactly `Σe_l − e_prune`.
**Dependencies:** `registry` (`MLP_TARGET_REGISTRY`), `eval/gflops.py` (for the `e_prune` computation, which lives in `svd_engine`'s caller — this module only consumes `e_prune`, doesn't compute it, to avoid duplicating GFLOPs math — see `eval/gflops.py` spec).
**Configuration:** `ofp.mlp_target` (registry key), `ofp.align_to`.
**Error handling:** if `e_prune ≥ Σe_l` (would prune every neuron), raise `PruningBudgetError` (same type as in `svd_engine.py` — a shared exception class in `core/interfaces.py` or a new `nuwa/core/errors.py`, avoiding duplicate exception hierarchies across `ofp/*` — **duplication check applied**); negative `e_l'` after alignment correction → same error.
**Unit testing:** exact Eq. 33 test — for a range of `(e_l, e_prune)` inputs, assert `sum(e_l') == sum(e_l) - e_prune` and every entry is `align_to`-divisible; comparison test against a hand-computed Algorithm 1 trace from the audit doc's worked example (if the audit doc's appendix has one — otherwise construct one from Suppl. Eq. 10 by hand as a fixture, documented in the test file with the manual derivation).
**Performance:** O(L) — negligible.

### `nuwa/ofp/activation_collector.py` *(existing stub → implemented)*

**Purpose:** Collect per-neuron mean activation scores `a^(l)` used to rank neurons for retention (Eq. 6, audit §6.10/6.11).
**Responsibilities:** register a forward hook on each block's post-GELU activation output (`adapter.mlp(block).activation`, i.e. the `MlpView.activation` hook point, reusing the same accessor `mask_learner.py` uses — **shared accessor, not a duplicated hook mechanism**); accumulate `a^(l) += |output|.sum(dim=(0,1))` across the calibration batches sampled by `CalibrationSampler`; return the final per-block score vectors.
**Public APIs:** `class ActivationCollector`: `ActivationCollector(adapter: VitAdapter, config: OFPConfig)`; `.collect(dataloader) -> dict[int, Tensor]` (block index → `R^{e_l}` score vector).
**Internal classes:** `ActivationCollector`; private `_ActivationAccumulatorHook`.
**Inputs:** anchor/MHA-pruned model `VitAdapter`, calibration `DataLoader` restricted to the `CalibrationSampler`-chosen K indices.
**Outputs:** `dict[block_index, Tensor[e_l]]`, `e_l` = current (post-SKP, post-MHA-prune) MLP hidden dim for that block.
**Tensor shapes:** per-batch hook input `output ∈ R^{B×N×e_l}`; accumulated `a^(l) ∈ R^{e_l}`.
**Dependencies:** `core/interfaces.py`, `hardware/profile.py` (chunking large K into `calibration_chunk_size` micro-batches to respect 4GB VRAM, per architecture §12).
**Configuration:** `ofp.calibration_samples`, `hardware.max_calibration_chunk`.
**Error handling:** hook double-registration (e.g. `.collect()` called twice without `.remove_hooks()`) → raise `RuntimeError` naming the block, rather than silently double-accumulating (which would corrupt every downstream ranking); mirrors `mask_learner.py`'s hook lifecycle discipline — **found-elsewhere check applied**: both hook-installing modules (`mask_learner.py`, `activation_collector.py`) now share the same "no double-install" guard pattern, worth factoring into a shared `HookLifecycleMixin` in `core/interfaces.py` if a third hook-installing module ever appears (flagged as a Suggested Next Mission item, not done preemptively — avoiding speculative abstraction for only two current users).
**Unit testing:** synthetic-input test — feed a known constant tensor through a fake block and assert `a^(l)` equals the analytically expected sum; chunking equivalence test — collecting with `chunk_size=128` vs `chunk_size=16` over the same K images must produce bit-identical (or tolerance-identical under AMP) `a^(l)` — this is the key regression test proving chunking is purely a memory optimization, not a semantic change.
**Performance:** memory-bound by `chunk_size × N × e_l`; this is the primary lever `hardware/profile.py` tunes for the 4GB constraint.

### `nuwa/ofp/feature_extractor.py` *(existing stub → implemented)*

**Purpose:** Extract the full post-GELU feature matrix `H^(l)` (not just summary statistics) needed by the closed-form solver (Eq. 11-12).
**Responsibilities:** same hook point as `activation_collector.py` but retains full per-token features rather than summing, reshaping to `(K·N, e_l)` per block; because full features for K=128 images are memory-heavier than scalar activation sums, this module chunks more aggressively and may spill accumulated features to CPU RAM between micro-batches (GPU→CPU transfer per chunk, not one giant GPU tensor).
**Public APIs:** `class FeatureExtractor`: `FeatureExtractor(adapter: VitAdapter, config: OFPConfig)`; `.extract(dataloader) -> dict[int, Tensor]` (block index → `Tensor[K·N, e_l]`, **on CPU** by design).
**Internal classes:** `FeatureExtractor`; reuses `_ActivationAccumulatorHook`'s sibling `_FeatureCollectorHook` (structurally similar but semantically distinct — sum vs. retain-all — kept as two classes rather than one parameterized class, since conflating "reduce" and "retain" modes in one hook class is itself a small SRP violation to avoid).
**Inputs:** same as `ActivationCollector`.
**Outputs:** `dict[block_index, Tensor[K·N, e_l]]` — for DeiT-Base pre-prune, `e_l=3072, K·N=128×197=25216` → a single block's feature matrix is `25216×3072` fp32 ≈ 310MB; **must** live on CPU, not GPU, given the 4GB budget — this is the concrete reason this module exists separately from `ActivationCollector` rather than being one "collect everything" module (SRP justification restated concretely with numbers).
**Dependencies:** same as `ActivationCollector`, plus explicit `.cpu()` transfer logic and `hardware.max_calibration_chunk`.
**Configuration:** `ofp.calibration_samples`, `hardware.max_calibration_chunk`.
**Error handling:** CPU RAM exhaustion (less likely than VRAM but possible on a modest dev box) → catch `MemoryError` / `RuntimeError` from `.cpu()` transfer, raise `HardwareBudgetExceededError` with a suggestion to reduce `ofp.calibration_samples`.
**Unit testing:** shape test — output shape exactly `(K·N, e_l)` for a fake small block; device test — assert `.device.type == "cpu"` for every returned tensor (regression test for the design decision above); consistency test — the sum over tokens/batches of `H^(l)` values should match `ActivationCollector`'s `a^(l)` (same underlying hook point, different reduction — cross-module consistency check that would catch a hook-point drift between the two modules).
**Performance:** the single largest CPU-RAM consumer in the pipeline (~310MB × up to 12 blocks if all retained simultaneously ≈ 3.7GB CPU RAM); `dimension_planner.py`'s output determines which blocks actually need full `H^(l)` (only blocks being MLP-pruned), so `.extract()` accepts an optional `block_filter: set[int]` to avoid extracting features for blocks not being pruned — a concrete memory optimization enabled by the L4 dependency order (`dimension_planner` runs before `feature_extractor` in the pipeline).

### `nuwa/ofp/closed_form_solver.py` *(existing stub → implemented)*

**Purpose:** Compute the optimal pruned `W_2'` via Moore-Penrose pseudoinverse least-squares (Eq. 11-12, audit §6.12).
**Responsibilities:** given `H^(l) ∈ R^{K·N × e_l}`, retained indices `I(v)`, and original `W_2 ∈ R^{d×e_l}`, compute `Y = H @ W_2ᵀ`, `H_r = H[:, I(v)]`, `W_2' = (Yᵀ @ H_r @ pinv(H_rᵀ H_r))ᵀ`, matching the official repo's exact formulation (audit §6.12), not a naive re-derivation of Eq. 12 that might diverge numerically.
**Public APIs:** `class ClosedFormSolver`: `ClosedFormSolver(config: OFPConfig)`; `.solve(h: Tensor, w2: Tensor, retained_indices: Tensor) -> Tensor` (returns `W_2' ∈ R^{d×|retained_indices|}`).
**Internal classes:** `ClosedFormSolver`.
**Inputs:** `h ∈ R^{K·N × e_l}` (CPU, from `FeatureExtractor`), `w2 ∈ R^{d×e_l}`, `retained_indices ∈ Z^{e_l'}`.
**Outputs:** `w2_prime ∈ R^{d×e_l'}`.
**Tensor shapes (worked example, one block):** `h ∈ R^{25216×3072}`, `w2 ∈ R^{768×3072}`, if `e_l'=2048`: `w2_prime ∈ R^{768×2048}`.
**Dependencies:** `torch.linalg.pinv` (or `torch.linalg.lstsq` — decision flagged below), `core/interfaces.py`.
**Configuration:** `ofp.w2_strategy` (`"optimize"` = this closed-form path; `"prune"`/`"compensate"` are alternate registry-resolvable strategies for future ablation, per existing `OFPConfig` `Literal` already in Phase 1).
**Error handling:** `H_rᵀH_r` singular/ill-conditioned (common when `e_l'` retained neurons are highly correlated) → `torch.linalg.pinv` handles this numerically (unlike a naive `inverse()` call, which is exactly why the paper specifies pseudoinverse) — still, catch `torch._C._LinAlgError` and retry in fp64 on CPU (same pattern as `svd_engine.py`, reused rather than reinvented); this computation must run on CPU given `h`'s size and the 4GB VRAM budget — **explicit design decision**, not an accident: moving a `25216×3072` matrix to GPU just for one pinv operation would consume ~310MB transiently for marginal speed gain, not worth the VRAM risk during a phase already holding the model + other block features.
**Unit testing:** closed-form correctness test — construct a small synthetic `(H, W_2)` where the optimal `W_2'` is analytically known (e.g. `retained_indices` = all indices → `W_2' == W_2` exactly), assert exact recovery; reconstruction-error monotonicity test — `||H W_2ᵀ − H_r W_2'ᵀ||_F` must be ≤ the error from a naive "just slice W_2 columns without solving" baseline, for a range of random `H, W_2` — this is the test that actually validates the closed-form solve is doing something, not just running without error.
**Performance:** `pinv` on `R^{2048×2048}`-scale `H_rᵀH_r` is the second-heaviest CPU op in OFP after feature extraction; runs per-block, not batched across blocks (blocks are independent — parallelizable across CPU cores if `ofp.parallel_blocks: bool` is added later, flagged as a future performance extension, not implemented in Phase 2 baseline).

### `nuwa/ofp/pruning_executor.py` *(existing stub → implemented)*

**Purpose:** Physically assemble `V_E` from all OFP sub-results — the only module that mutates model *structure* (changes tensor shapes), as opposed to `head_focus.py` (mutates values only).
**Responsibilities:** for each block, replace `MhaView` tensors with `SVDEngine`'s pruned `PrunedMhaResult`; replace `MlpView.w_1` (row-select by `retained_indices`) and `w_2` (`ClosedFormSolver`'s output) per Eq. 5; construct a **new, smaller** underlying `nn.Module` (cannot reuse the original module's fixed-size `Linear` layers — this is real structural surgery, not masking) and wrap it in a fresh `VitAdapter`.
**Public APIs:** `class PruningExecutor`: `PruningExecutor(config: OFPConfig)`; `.execute(adapter: VitAdapter, mha_results: dict[int, PrunedMhaResult], mlp_plan: dict[int, MlpPruneResult]) -> VitAdapter` (`MlpPruneResult` dataclass: `.retained_indices: Tensor`, `.w2_prime: Tensor`).
**Internal classes:** `PruningExecutor`, `MlpPruneResult`.
**Inputs:** original `VitAdapter`, all per-block SVD and closed-form outputs.
**Outputs:** new `VitAdapter` (`V_E`) with genuinely smaller weight tensors — `.gflops()` on the result must be lower than the input and matched against the target budget within tolerance.
**Tensor shapes:** varies per block per the resolved `new_qk_dim`, `new_vo_dim`, `e_l'` — this module is where symbolic shapes become concrete integers for a specific run.
**Dependencies:** `models/adapter.py` (constructs a new `BaseVitAdapter`-conforming instance), `core/interfaces.py`.
**Configuration:** `ofp.align_to` (final dimension-alignment assertion, defense-in-depth check even though `dimension_planner.py`/`svd_engine.py` already aligned).
**Error handling:** any per-block dimension not divisible by `align_to` at assembly time → raise (should be unreachable given upstream alignment, but this module is the last line of defense before weights are serialized — an unreachable-in-theory check that is cheap to keep); shape-mismatch between `w2_prime`'s column count and `retained_indices` length → `AssertionError` with both numbers (catches an upstream bug at the earliest possible point rather than a cryptic matmul shape error at eval time).
**Unit testing:** end-to-end small-model test — construct a tiny fake ViT (2 blocks, `d=32`), run it through SVD+planner+solver+executor, assert the resulting adapter's forward pass runs without shape errors and produces `R^{B×1000}` logits; GFLOPs-reduction test — assert `result.gflops() < original.gflops()` and within the audit doc's expected ballpark for the given `alpha`.
**Performance:** one-time model assembly cost (weight copies into new, smaller tensors — unavoidable actual copies here, unlike the view-based adapters elsewhere, since the destination tensors are genuinely differently-shaped); peak VRAM during this step is `original model size + new model size` transiently if done on GPU — done on CPU by default (config `ofp.assemble_on: cpu`, default) then moved to GPU once, to avoid a transient 2× VRAM spike on a 4GB card.

### `nuwa/eval/gflops.py` *(new, extracted from audit doc §8 formula)*

**Purpose:** Single-owner implementation of Eq. 13 (ViT GFLOPs), consumed by both `dimension_planner.py` (via `e_prune` derivation, audit §6.9) and `eval/evaluator.py` (reporting).
**Responsibilities:** `GFLOPs = Σ_l [(2Nd + N²)·H_l·(q_l+v_l) + 2Nd·e_l] + embedding_term + head_term`, computed purely from shapes exposed by `VitAdapter` (no hardcoded `768`/`197`/`12` constants — those come from `adapter.embed_dim()`, `adapter.num_patches()`, `adapter.blocks()[i].mha.num_heads`, etc.).
**Public APIs:** `def compute_gflops(adapter: VitAdapter) -> float`.
**Internal classes:** none (pure function).
**Inputs:** `VitAdapter`.
**Outputs:** `float`, GFLOPs.
**Dependencies:** `core/interfaces.py` only.
**Configuration:** none (shape-derived, not config-derived — this is deliberate: GFLOPs must reflect the *actual* model, not what the config *intended*, so a bug elsewhere that produces an unexpectedly-shaped model is caught by a GFLOPs mismatch rather than masked by trusting config values).
**Error handling:** N/A beyond normal shape access (relies on `VitAdapter` contract validity, already enforced by the conformance test suite in `core/interfaces.py`'s spec).
**Unit testing:** exact-value test against audit doc's documented target (**17.57 GFLOPs** for unpruned DeiT-Base, ±1% — this is audit checklist item 1, made concrete and automatically checked here rather than only in `timm_adapter.py`'s test, avoiding duplicate-but-slightly-different GFLOPs test logic in two files — this module's test is the canonical one; `timm_adapter.py`'s test may simply call this function).
**Performance:** O(L), negligible; may be called frequently (once per `dimension_planner` iteration if adaptive re-planning is used by an extension), so no internal caching needed at this scale.

### `nuwa/eval/evaluator.py` *(existing stub → implemented)*

**Purpose:** Compute top-1 accuracy on the sub-task test split (audit §6.14) — the final scientific output of a run.
**Responsibilities:** iterate the test `DataLoader` (original ImageNet labels, no remapping), run forward passes, compare `argmax(logits)` to label, aggregate accuracy; also invoke `gflops.py` on the evaluated model and package both into the metrics dict.
**Public APIs:** `class Evaluator`: `Evaluator(adapter: VitAdapter, config: DatasetConfig)`; `.evaluate(dataloader) -> EvalResult` (`EvalResult` dataclass: `.top1_accuracy: float`, `.gflops: float`, `.num_samples: int`).
**Internal classes:** `Evaluator`, `EvalResult`.
**Inputs:** `VitAdapter` (any of `V_B`, `V_A`, `V_E` — evaluator is model-agnostic, matching the audit doc's need to report all three per Table 1), test `DataLoader`.
**Outputs:** `EvalResult`; consumed by `MetricSink.record()` to populate `metrics.json`.
**Tensor shapes:** per-batch `logits ∈ R^{B×1000}`, `preds = argmax(logits, dim=-1) ∈ Z^{B}`.
**Dependencies:** `core/interfaces.py`, `eval/gflops.py`, `data/imagenet.py` (dataloader constructed by caller, injected).
**Configuration:** none new (`dataset.*` already existing).
**Error handling:** empty test split (0 samples) → raise `ValueError` rather than silently reporting `accuracy=0/0=NaN` (a NaN accuracy silently written to `metrics.json` would be indistinguishable from a real bug at a glance — fail loudly instead).
**Unit testing:** known-accuracy synthetic test — construct a fake model that always predicts class 0 and a fake dataset where 3/10 labels are 0, assert `top1_accuracy == 0.3` exactly; label-no-remap test — assert evaluator compares against original ImageNet label indices, not a `0..|S|-1` remap (regression test directly encoding audit §6.14).
**Performance:** inference-only (`torch.no_grad()`), batchable larger than SKP/OFP steps since no gradients/activations need retention — batch size here can be config-driven (`dataset.eval_batch_size`) independent of `skp.batch_size`, sized to whatever fits in 4GB for pure inference (typically much larger than 1).

---

## L5 — Orchestration

### `nuwa/pipeline/stage.py` *(new)*

**Purpose:** Declare the `PipelineStage` contract's concrete dataclass companions (mirrors `core/interfaces.py`'s `Protocol` with the mutable state object stages operate on).
**Responsibilities:** define `PipelineState` (the single mutable object threaded through all stages) and a `BaseStage` convenience class handling common bookkeeping (timing, logging, cache-key construction from `config_fingerprint_fields`).
**Public APIs:** `PipelineState` dataclass: `.v_b: VitAdapter`, `.v_a: VitAdapter | None`, `.v_a_pruned_mha: VitAdapter | None`, `.dimension_plan: list[int] | None`, `.v_e: VitAdapter | None`, `.metrics: dict[str, Any]`; `class BaseStage(PipelineStage, ABC)`: abstract `_run_impl(ctx, state) -> PipelineState`; concrete `run()` wraps `_run_impl` with timing/logging/cache-key construction.
**Internal classes:** `PipelineState`, `BaseStage`.
**Inputs/Outputs:** N/A (structural/base classes).
**Dependencies:** `core/interfaces.py`.
**Configuration:** none directly (each concrete stage declares its own `config_fingerprint_fields`).
**Error handling:** `PipelineState` fields accessed before being populated (e.g. `OfpStage` reading `.v_a` before `SkpStage` ran) → `BaseStage.run()` checks `self.requires` against a set of "stages that have completed" tracked by `PipelineRunner`, raising `StageDependencyError` before calling `_run_impl` — this pushes dependency-order enforcement into one shared base class rather than each stage manually checking `if state.v_a is None: raise`.
**Unit testing:** dependency-violation test — construct a stage with `requires=("skp",)` and call `.run()` without `skp` marked complete, assert `StageDependencyError`; timing/logging wrapper test — assert `BaseStage.run()` logs `stage.start`/`stage.end` regardless of what `_run_impl` does (even on exception — timing/logging must use `try/finally`).
**Performance:** wrapper overhead is negligible relative to any real stage's work.

### `nuwa/pipeline/runner.py` *(new)*

**Purpose:** Execute an ordered, dependency-respecting list of stages — the only module that knows the SKP→OFP→Eval sequence.
**Responsibilities:** read `pipeline.stages` config (list of registry keys); resolve each via `PIPELINE_STAGE_REGISTRY`; topologically sort by `.requires` (detect cycles → error); execute in order, threading `PipelineState`; write final `metrics.json` via `MetricSink` after the last stage.
**Public APIs:** `class PipelineRunner`: `PipelineRunner(ctx: ExperimentContext, cache: CacheBackend, metric_sink: MetricSink)`; `.run() -> PipelineState`.
**Internal classes:** `PipelineRunner`; private `_topological_sort(stages: list[PipelineStage]) -> list[PipelineStage]`.
**Inputs:** `ExperimentContext` (for config + run_dir + logging).
**Outputs:** final `PipelineState` (also side-effects `metrics.json`).
**Dependencies:** `registry` (`PIPELINE_STAGE_REGISTRY`), `pipeline/stage.py`, `cache/backend.py`.
**Configuration:** `pipeline.stages`.
**Error handling:** unresolvable registry key → same pattern as `registry.get()`; cycle detected in `.requires` graph → raise `PipelineConfigError` naming the cycle explicitly (e.g. `"skp -> ofp -> skp"`); a stage raising mid-pipeline → `PipelineRunner` does **not** swallow it (a partial pipeline must fail the whole run, not silently produce an incomplete `metrics.json` — consistent with `core/experiment.py`'s "provenance failures must raise" philosophy, contrasted with cache's "cache failures must not raise" — the two philosophies coexist because they answer different questions: "is this run scientifically valid" vs. "was an optimization successful").
**Unit testing:** ordering test — with default `[skp, head_focus, ofp, eval]`, assert execution order matches regardless of dict/registration order (proves topological sort, not registration order, determines execution); cycle test — construct a fake circular `requires` graph, assert `PipelineConfigError`; failure-propagation test — a stage raising an exception must propagate out of `.run()`, and `metrics.json` must **not** be written (partial-state safety test).
**Performance:** orchestration overhead only; the real cost is inside stages.

### `nuwa/pipeline/stages/{skp_stage,head_focus_stage,ofp_stage,eval_stage}.py` *(new)*

Each is a thin `BaseStage` subclass wiring together the L4 algorithm classes; specified once, shared shape:

- **`SkpStage`** (`name="skp"`, `requires=()`): constructs `MaskLearner` + `SkpTrainer` from `state.v_b` and `SKPConfig`, runs training, sets `state.v_a` = a new `VitAdapter` built from `V_B`'s architecture with `AnchorModelResult.state_dict` loaded and masks physically applied (Eq. 5 keep-indices — note physical MLP pruning at this stage is a **structural** change like `pruning_executor.py`'s, so `SkpStage` internally uses a lightweight version of the same "build new smaller module" logic; if this duplication becomes non-trivial, extracting a shared `StructuralPruner` utility used by both `SkpStage` and `PruningExecutor` is a strong candidate — flagged as **Suggested Next Mission**, not resolved in this spec to avoid premature abstraction before both call sites exist in code).
- **`HeadFocusStage`** (`name="head_focus"`, `requires=("skp",)`): calls `skp/head_focus.py::apply_head_focus` on `state.v_a` in place; only registered/executed if `skp.head_focus: true` — otherwise `PipelineRunner` still lists it (config says so) but `_run_impl` is a documented no-op logged at INFO, **not silently skipped without a log line** (auditability: a reviewer reading `experiment.log` must see this stage ran and chose to do nothing, distinguishing "disabled deliberately" from "forgot to run").
- **`OfpStage`** (`name="ofp"`, `requires=("head_focus",)` — depends on head_focus rather than skp directly, since head_focus must complete first even if it was a no-op, preserving a single linear audit trail): orchestrates `ofp/rho.py` → `svd_engine.py` → `dimension_planner.py` → `activation_collector.py`/`feature_extractor.py` → `closed_form_solver.py` → `pruning_executor.py` in that exact sequence (matching architecture §6 data flow), sets `state.v_e`.
- **`EvalStage`** (`name="eval"`, `requires=("ofp",)`): runs `eval/evaluator.py::Evaluator` on `state.v_b`, `state.v_a`, and `state.v_e` (all three, matching audit Table 1's need to report base/anchor/pruned accuracy together), writes all three `EvalResult`s into `state.metrics`.

**Public APIs (all four):** each is `class <Name>Stage(BaseStage)` with `name`, `requires`, `config_fingerprint_fields` class attributes and a `_run_impl(ctx, state) -> PipelineState` method; each self-registers under `PIPELINE_STAGE_REGISTRY`.
**Dependencies:** each imports only the L4 package(s) it orchestrates, plus `pipeline/stage.py`, `registry`, `cache/backend.py` (for cache-key construction via `config_fingerprint_fields`).
**Configuration:** `config_fingerprint_fields` per stage — e.g. `SkpStage = ("model", "skp")`, `OfpStage = ("model", "ofp", "experiment.pruning_rate")` — declared explicitly so cache keys are provably tied to exactly the config a stage reads (the static-check risk flagged in architecture §12 is mitigated by keeping this list co-located with the stage class, reviewable in the same diff as any new config field the stage starts reading).
**Error handling:** each stage's `_run_impl` lets domain exceptions (`TrainingDivergenceError`, `PruningBudgetError`, `HardwareBudgetExceededError`, etc.) propagate unchanged — stages do not catch-and-wrap generically, preserving the specific, actionable exception types defined in the L4 modules (a generic `try/except Exception` here would erase the diagnostic value already built into those types).
**Unit testing:** integration test per stage using tiny fake models (2 blocks, `d=32`) proving the wiring is correct end to end; a full-pipeline integration test (`SkpStage → HeadFocusStage → OfpStage → EvalStage` on the tiny fake model) asserting `state.metrics` contains all expected keys and `state.v_e.gflops() < state.v_b.gflops()`.
**Performance:** each stage's cost is dominated by the L4 modules it calls (already specified above); the stage wrapper itself adds only logging/caching overhead.

### `scripts/run_experiment.py` *(existing, becomes thin wrapper)*

**Purpose:** CLI entry point only.
**Responsibilities:** parse `--config` (and optional `--hardware-profile`, `--cache-dir` overrides); call `load_config`; construct `ExperimentContext`; construct `CacheBackend` from `CACHE_BACKEND_REGISTRY[config.cache.backend]`; construct `PipelineRunner`; call `.run()`; exit with non-zero status on any propagated exception (so CI/shell scripts can detect failed reproduction runs).
**Public APIs:** `def main(argv: list[str] | None = None) -> int` (standard CLI pattern, testable without invoking `sys.exit`).
**Internal classes:** none (argparse setup only).
**Dependencies:** everything, transitively — this is the composition root, the one place allowed to import from every layer, by design (it is not itself imported by anything, so it cannot create a cycle).
**Configuration:** CLI flags mapping to config overrides.
**Error handling:** any exception from `PipelineRunner.run()` is caught at the top level **only** to (a) ensure `experiment.log` has a final `FATAL` line with the full traceback and (b) return a non-zero exit code — it is re-logged, not swallowed or converted into a "soft" result.
**Unit testing:** CLI argument-parsing tests (`main(["--config", "path"])` produces expected `NuWaConfig` overrides); exit-code test (mock `PipelineRunner.run` to raise, assert `main()` returns non-zero and the exception is logged).
**Performance:** N/A (thin wrapper).

---

## Cross-Cutting Notes (apply to all modules above)

- **AMP policy:** default autocast per `hardware/profile.py`'s resolved dtype applies to `SkpTrainer` forward/backward and `ActivationCollector`/`FeatureExtractor` forward passes; **explicitly excluded** from autocast: `svd_engine.py` (SVD) and `closed_form_solver.py` (pinv), both forced to fp32/fp64 regardless of ambient AMP, per their individual specs above — this is a repo-wide rule, not a per-module accident, and should be asserted by a shared test (`tests/test_amp_exclusions.py`) checking both modules explicitly disable autocast internally.
- **Exception hierarchy:** all custom exceptions (`AdapterCompatibilityError`, `SubTaskIntegrityError`, `TrainingDivergenceError`, `HardwareBudgetExceededError`, `PruningBudgetError`, `CacheCorruptionError`, `StageDependencyError`, `PipelineConfigError`, `RegistryError`, `ExtensionConfigError`) live in one new file, `nuwa/core/errors.py`, all subclassing a common `NuWaError(Exception)` — enables `except NuWaError` at the CLI boundary to distinguish "known, actionable failure" from "unexpected bug" in `run_experiment.py`'s top-level handler.
- **Hook lifecycle discipline:** `mask_learner.py` and `activation_collector.py` both install/remove forward hooks with the same double-install guard; if a third module needs hooks, factor a `HookLifecycleMixin` then (not now — avoiding speculative abstraction, per Operating Rule 1).
