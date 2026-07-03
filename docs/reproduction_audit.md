# NuWa Reproduction Audit

**Paper:** NuWa: Deriving Lightweight Class-Specific Vision Transformers for Edge Devices (CVPR 2026)  
**arXiv:** [2504.03118v2](https://arxiv.org/html/2504.03118v2)  
**Official repo (reference only):** [CGCL-codes/NuWa](https://github.com/CGCL-codes/NuWa)  
**First validation target:** DeiT-Base on ImageNet sub-tasks S1–S9 (Tables 1–2)

---

## 1. Pipeline Overview

NuWa derives a class-specific edge ViT `V_E` from a pretrained base ViT `V_B` in two serial stages:

1. **Self-Knowledge Purification (SKP)** — freeze `V_B`, learn binary masks on MLP neurons, produce anchor model `V_A`.
2. **Optimization-based Fast Pruning (OFP)** — SVD on MHA QK/VO dimensions, then closed-form least-squares on MLP `W_2`, with no post-pruning retraining.

```mermaid
flowchart LR
  VB["V_B base ViT"] --> SKP["SKP: mask learning on MLP"]
  SKP --> VA["V_A anchor model"]
  VA --> OFP_MHA["OFP: SVD MHA QK/VO"]
  OFP_MHA --> OFP_MLP["OFP: activation select + LS W2"]
  OFP_MLP --> VE["V_E edge ViT"]
```

---

## 2. Equation Inventory

| ID | Section | Description | Formula summary |
|----|---------|-------------|-----------------|
| Eq. 1 | 3.1 | MHA per head | `A = Softmax(QK^T / sqrt(q)) V W_O^T` |
| Eq. 2 | 3.1 | MLP forward | `MLP(X) = sum_i phi(X W_1[i]) (x) W_2[i]` |
| Eq. 3 | 3.2 | Mask binarization | Keep top `floor(e * sigma(beta))` entries in `M` |
| Eq. 4 | 3.2 | Masked MLP | Scale `W_2[i]` by `M_bin[i]` |
| Eq. 5 | 3.2 | Physical MLP prune | Row-select `W_1`, column-select `W_2` by mask |
| Eq. 6 | 3.2 | Keep indices | `I(v) = {i : v[i] != 0}` |
| Eq. 7 | 3.3 | MHA prune objective | Minimize `||W_Q^T W_K - W_Q'^T W_K'||_F^2` |
| Eq. 8 | 3.3 | SVD closed form | `W_Q'`, `W_K'`, `W_V'`, `W_O'` from SVD of `W_QK`, `W_VO` |
| Eq. 9 | 3.3 | Energy ratio rho | Mean retained singular-value energy `< rho` |
| Eq. 10 | 3.3 | Uniform MLP dims | `e_l' = min(e_l, floor((sum e_i - e_prune) / L))` |
| Eq. 11 | 3.3 | MLP LS objective | Minimize `||H W_2^T - H_r W_2'^T||_F^2` |
| Eq. 12 | 3.3 | MLP closed form | `W_2' = W_2 H^T H_r (H_r^T H_r)^+` |
| Eq. 13 | Suppl. 6 | ViT GFLOPs | `(2Nd + N^2) sum H_l(q_l + v_l) + 2Nd sum e_l` |
| Eq. 33 | Suppl. 11 | Block-uniform constraint | `sum e_l' = sum e_l - e_prune` |
| Eq. 34 | Suppl. 13 | Long-tail sampling | `n_i = n * IF^((1-i)/(|S|-1))` (out of initial scope) |

**Algorithms**

| ID | Section | Description |
|----|---------|-------------|
| Alg. 1 | Suppl. 11 | Block-uniform MLP dimension assignment |
| Alg. 2 | Suppl. 14 | Full NuWa pipeline pseudocode |

---

## 3. Hyperparameter Checklist

Source: main paper Sec. 4 + Suppl. Table 9.

| Component | Parameter | Paper value | Config key |
|-----------|-----------|-------------|------------|
| SKP | steps | 10,000 | `skp.steps` |
| SKP | optimizer | AdamW (betas 0.9, 0.999, eps 1e-8) | `skp.optimizer` |
| SKP | batch size | 1 | `skp.batch_size` |
| SKP | lr (masks M) | 1e-3 | `skp.lr_mask` |
| SKP | lr (beta B) | 1e-1 | `skp.lr_beta` |
| SKP | weight decay | 0.05 | `skp.weight_decay` |
| SKP | lr scheduler | constant | `skp.lr_scheduler` |
| SKP | beta init | 5.0 per layer | `skp.beta_init` |
| SKP | mask init | ones | `skp.mask_init` |
| SKP | scope | MLP only | `skp.apply_to: mlp` |
| SKP | eval interval | every 1000 steps (official) | `skp.eval_every` |
| OFP | rho | `-0.41?³ + 0.14?² - 0.03? + 1.0` | derived from `experiment.pruning_rate` |
| OFP | calibration samples K | 128 | `ofp.calibration_samples` |
| OFP | sampling | random | `ofp.sampling: random` |
| OFP | MLP target arch | uniform (Algorithm 1) | `ofp.mlp_target: uniform` |
| OFP | dim alignment | multiples of 8 | `ofp.align_to: 8` |
| OFP | W2 strategy | closed-form optimize | `ofp.w2_strategy: optimize` |
| Eval | pruning rates ? | 0.40, 0.60 | `experiment.pruning_rate` |
| Eval | sub-tasks | S1/10 … S9/50 | `dataset.sub_task` |
| Eval | seed | 42 (official default) | `experiment.seed` |

**Rho polynomial (official `pruning2energy`):**

```
rho(alpha) = -0.41 * alpha^3 + 0.14 * alpha^2 - 0.03 * alpha + 1.0
```

At ?=0.40 ? ??0.93; at ?=0.60 ? ??0.87.

---

## 4. ImageNet Sub-Tasks S1–S9

Paper Table 1 uses nine fixed sub-tasks. Class IDs from official `data/sub_task/imagenet/`:

| Sub-task | File | |S| | Class IDs (ImageNet-1K) |
|----------|------|-----|-------------------------|
| S1 | T1-10 | 10 | 153, 400, 549, 633, 691, 747, 773, 850, 919, 953 |
| S2 | T2-10 | 10 | (see repo T2-10.txt) |
| S3 | T3-10 | 10 | (see repo T3-10.txt) |
| S4 | T4-25 | 25 | (see repo T4-25.txt) |
| S5 | T5-25 | 25 | (see repo T5-25.txt) |
| S6 | T6-25 | 25 | (see repo T6-25.txt) |
| S7 | T7-50 | 50 | (see repo T7-50.txt) |
| S8 | T8-50 | 50 | (see repo T8-50.txt) |
| S9 | T9-50 | 50 | (see repo T9-50.txt) |

**Resolution:** Use official class-list files for Table 1 reproduction. Store copies under `data/sub_task/imagenet/` in this repo.

---

## 5. Table 1 Target Metrics (DeiT-Base)

Reference values for acceptance (±1% initial tolerance):

| Row | S4/25 | S5/25 | S6/25 | Avg |
|-----|-------|-------|-------|-----|
| DeiT-Base | 79.92 | 82.56 | 80.67 | 81.05 |
| Anchor Model | 94.80 | 97.92 | 96.72 | 96.48 |
| NuWa ?=0.40 | 94.40 | 97.04 | 96.72 | 96.05 |
| NuWa ?=0.60 | 89.84 | 92.00 | 92.48 | 91.44 |

Full S1–S9 values are in paper Table 1.

**Base ViT GFLOPs:** 17.57 G (paper Table 3).  
**Anchor pruning rate:** ~22.61% average (Fig. 9).

---

## 6. Ambiguity Resolutions

Each item: paper statement ? official repo behavior ? our implementation decision.

### 6.1 Sub-task class IDs

- **Paper:** "Each sub-task contains N randomly selected classes."
- **Official:** Fixed `.txt` files under `data/sub_task/imagenet/`.
- **Decision:** Ship official class lists; use them for Table 1 reproduction.

### 6.2 Task loss L_T

- **Paper:** "Original visual task loss L_T" on class-specific data D_S.
- **Official:** `nn.CrossEntropyLoss()` over full 1000-way head; labels are original ImageNet class indices.
- **Decision:** Full 1000-way cross-entropy on D_S (not |S|-way remapped head during SKP).

### 6.3 Classifier handling (head focus)

- **Paper (Sec. 4.2):** Assign large negative bias (e.g. -100) to non-target classes in V_A.
- **Official:** `head_focus()` zeros non-target weights and sets bias to `-1e9` after anchor extraction (`focus=True`).
- **Decision:** Apply head focus after SKP anchor extraction, before OFP and evaluation. Config key: `skp.head_focus: true`, `skp.non_target_bias: -1e9`.

### 6.4 STE / binarization

- **Paper:** STE with grad(M) = G, grad(beta) = inner(M_bin, G). Binarization via k-th largest threshold (Eq. 3).
- **Official:** `TopKBinarizer` autograd function:
  - Forward: `k = ceil(sigmoid(beta) * numel)`, keep top-k mask values.
  - Backward: `grad_mask = grad_output`, `grad_beta = (grad_output * mask).sum()`.
- **Decision:** Match official `TopKBinarizer` (equivalent to Eq. 3 with `k = floor(e * sigma(beta))` when using ceil on count).

### 6.5 Mask placement

- **Paper:** Mask before down-sampling weight W_2 in each MLP (Eq. 4).
- **Official:** `MaskLinear` on `fc2`: multiply hidden activations by mask, then apply `fc2` linear.
- **Decision:** Mask post-GELU, pre-`W_2` (equivalent to scaling columns of W_2).

### 6.6 SKP scope (MLP only)

- **Paper:** SKP not applied to MHA (Sec. 3.2, Suppl. Tab. 6).
- **Official:** Optimizer trains only `mlp_masks` and `mlp_betas` for DeiT; MHA masks exist but are not updated.
- **Decision:** SKP on MLP only; no MHA mask learning.

### 6.7 W_Q scaling in SVD

- **Paper:** Eq. 8 includes `sqrt(q'/q)` on W_Q'.
- **Official:** `WQ_hat_new = (U[:,:qk_dim] @ sqrt(diag(S[:qk_dim]))).T * sqrt(qk_dim/head_dim)`; VO branch has no sqrt scaling.
- **Decision:** Apply sqrt scaling on Q branch only.

### 6.8 SVD with bias

- **Paper:** Omits bias in notation.
- **Official:** Concatenates bias as extra column: `WQ_hat = cat(WQ, bQ)`, SVD on `WQ_hat.T @ WK_hat`.
- **Decision:** Include bias in SVD matrices (match official).

### 6.9 e_prune after MHA

- **Paper (Alg. 2):** `e_prune = ((1-?) F(V_B) - F(V_A)) / (2Nd)`.
- **Official:** After MHA prune, `prune_neuron_count = int((current_gflops - target_gflops) * 1e9 / (2 * N * d))`.
- **Decision:** Equivalent formulation using GFLOPs delta; use `patch_num=N`, `hidden_size=d` from model.

### 6.10 Activation tensor H^(l)

- **Paper:** Post-forward features from K sampled images, shape `(KN) x e_l`.
- **Official:** Forward hook on `mlp.act` (GELU output). `activation[l] += abs(output.sum(dim=(0,1)))`. Features = GELU output, subsampled to K batches via random perm.
- **Decision:** H^(l) = post-GELU hidden activations; mean activation `a^(l)` = sum of abs over batch and token dims.

### 6.11 Neuron retention in OFP

- **Paper:** Retain top e' neurons with highest activation.
- **Official:** `torch.topk(A[l], k=prune_cnt, largest=False)` ? prune lowest activations.
- **Decision:** Prune lowest-activation neurons; retain highest (consistent with paper).

### 6.12 Closed-form W_2

- **Paper:** Eq. 12 with Moore-Penrose pseudoinverse.
- **Official:** `Y = X @ W2.T`, `W2_pruned = Y.T @ pinv(X_prime).T` where `X_prime = X[:, retain_indices]`.
- **Decision:** Match official pinv formulation (equivalent to Eq. 12).

### 6.13 Pretrained checkpoint

- **Paper:** DeiT-B/S/T, ViT-L/16 via timm.
- **Official:** `timm.create_model("deit_base_patch16_224", pretrained=True)`.
- **Decision:** timm `deit_base_patch16_224`, ImageNet-1K pretrained.

### 6.14 Evaluation metric

- **Paper:** Class-specific accuracy on target classes.
- **Official:** Top-1 accuracy on sub-task test split; labels are original class IDs; no label remapping.
- **Decision:** Top-1 accuracy on D_S test set with original ImageNet labels.

### 6.15 No post-pruning retraining

- **Paper:** NuWa derives models without retraining.
- **Official:** `class_specific_derivation_nuwa(..., retrain=False)` by default.
- **Decision:** Baseline NuWa runs must set `retrain: false`; fine-tuning is a separate optional experiment.

---

## 7. Official Repo Cross-Reference

| Official file | Responsibility | Our modular target |
|---------------|----------------|-------------------|
| `method/get_anchor_model.py` | SKP training, TopKBinarizer, anchor extraction, head_focus | `nuwa/skp/mask_learner.py` |
| `method/get_clibration_data.py` | Activation + feature hooks, uniform/adaptive dim selection | `nuwa/ofp/activation_collector.py`, `feature_extractor.py` |
| `method/pruning.py` | SVD MHA, MLP closed-form, AttentionPruned | `nuwa/ofp/svd_engine.py`, `closed_form_solver.py`, `pruning_executor.py` |
| `method/nuwa.py` | Pipeline orchestration | `scripts/run_experiment.py` |
| `method/utils.py` | rho polynomial, mask I/O | `nuwa/core/config.py` (rho derived) |
| `engine/eval.py` | Recognition accuracy | `nuwa/eval/evaluator.py` |
| `utils/utils.py` | GFLOPs, seed, sub-task loading | `nuwa/utils/` |

**Gaps in official repo (our improvements):**

- argparse instead of YAML config
- No git commit / environment provenance
- Large monolithic files (~23–26 KB)
- Optional wandb instead of structured run artifacts

---

## 8. GFLOPs Computation (DeiT-Base)

From Suppl. Eq. 13, implemented in official `get_gflops()`:

```
N = num_patches + 1  (197 for 224x224, patch 16)
d = embed_dim = 768
For each block l:
  MHA: (2*N*d + N*N) * H_l * (qk_l + vo_l)
  MLP: 2 * N * d * e_l
Plus embedding + head terms.
```

Target: **17.57 GFLOPs** for unpruned DeiT-Base.

---

## 9. Reproducibility Checklist

Acceptance criteria for Phase 2+ (DeiT-Base / ImageNet S1–S9):

- [ ] DeiT-Base pretrained loads via timm; GFLOPs within ±1% of 17.57 G
- [ ] Sub-task class lists match official T1-10 … T9-50 files
- [ ] SKP: 10k steps, batch=1, lr_mask=1e-3, lr_beta=0.1, wd=0.05
- [ ] SKP alone yields anchor pruning rate ~22.61% (±2%)
- [ ] Anchor accuracy matches Table 1 "Anchor Model" (±1% per sub-task)
- [ ] Head focus applied: non-target bias = -1e9
- [ ] OFP: rho from polynomial; K=128 random calibration samples
- [ ] MHA dims aligned to multiples of 8
- [ ] MLP uniform block pruning via Algorithm 1
- [ ] NuWa @ ?=0.40 matches Table 1 NuWa row (±1%)
- [ ] NuWa @ ?=0.60 matches Table 1 NuWa row (±1%)
- [ ] No retraining between SKP, OFP, or after OFP
- [ ] Every run writes config snapshot, provenance.json, metrics.json
- [ ] All hyperparameters traceable to YAML + this audit doc

---

## 10. Out of Initial Scope

Documented for later phases; do not implement until Table 1 is reproduced:

- DeiT-S/T, ViT-L on CIFAR-10/100
- Fast/Mask R-CNN (Swin-T) on COCO
- Baseline methods (X-Pruner, Wanda, RECAP, etc.)
- NuWa (FT) fine-tuning experiments
- Long-tail (Eq. 34) and multi-label COCO settings
- Inference profiling on Orin NX / RTX 4090 (Table 3)

---

## 11. References

1. Wei et al., NuWa, CVPR 2026. https://arxiv.org/html/2504.03118v2  
2. Official code: https://github.com/CGCL-codes/NuWa  
3. DeiT: Touvron et al., ICML 2021  
4. timm model: `deit_base_patch16_224`
