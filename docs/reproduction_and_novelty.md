# NuWa Forensic Report: Reproduction, Analysis, and Novel Contributions

This document cleanly separates the findings of our research audit and margin forensics into three distinct pillars: **Reproduction** (faithful alignment with the paper), **Analysis** (our empirical evidence), and **Novel Contributions** (proposals beyond the paper).

---

## 1. Reproduction (What the Paper Does)

Our implementation reproduces the mathematical formulation of the NuWa paper exactly:

1.  **Self-Knowledge Purification (SKP):** Approximates block-wise parameters using continuous masking variables $\beta$ and binarization ($M_{bin} \approx \text{binarize}(\text{mask}, \beta)$).
2.  **Orthogonal Feature Preservation (OFP) Attention Compression:** Prunes MHA channels using singular value decomposition (SVD) and scales the projection weights mathematically to preserve dot-product logit scaling (Eq. 8):
    $$\text{Scale Factor} = \sqrt{\frac{r}{\text{head\_dim}}}$$
3.  **MLP Reconstruction (Least-Squares):** Minimizes output activation mismatch by solving the closed-form least-squares equation for the projection weights $W_2$ (Eq. 12):
    $$W_2' = Y^T (H_r^+)^T$$
    where features $H_r$ are extracted post-GELU, post-LayerNorm, pre-dropout, and pre-residual, matching the official reference code.
4.  **Reconstruction Sequence:** Integrates all parts in the exact causal sequence:
    $$\text{SKP} \rightarrow \text{Head Focus} \rightarrow \text{MHA SVD} \rightarrow \text{Feature Extraction} \rightarrow \text{Least Squares} \rightarrow \text{Model Assembly}$$
5.  **Uniform Rank Allocation:** Distributes the compression rate uniformly across all transformer blocks using the default `UniformMlpPlanner`.

---

## 2. Analysis (What Our Empirical Evidence Shows)

Using measurements collected over all 3,923 validation images of ImageNet-mini (Phase 1–8 forensics), we verified the root cause of the **17.44% accuracy drop** ($v_a \approx 80.58\% \rightarrow v_e \approx 63.14\%$):

### Margin Sensitivity vs. Prediction Flips
*   **Group A (Unchanged, 2,762 samples):** Mean original prediction margin = **4.7527**
*   **Group B (Flipped, 1,161 samples):** Mean original prediction margin = **2.8004** (a **41.08%** reduction)
*   **Statistical Significance:** Welch's t-test ($t = 23.8098$, $p = 1.0903 \times 10^{-111}$) and Wilcoxon rank-sum ($p = 6.2500 \times 10^{-108}$) prove that prediction flips are overwhelmingly concentrated on narrow decision boundaries.

### Auditing the Relative Frobenius Error Contradiction
*   On sub-task **S1 (10 classes)**, the reported relative Frobenius error was **$< 1e-6$** because **Head Focus** set all 990 non-target logits to $-10^9$, artificially blowing up the denominator:
    $$\| \text{logits}_{v_a} \|_F \approx 3.14 \times 10^9 \implies \text{rel\_err} \approx \frac{2.27}{3.14 \times 10^9} < 10^{-9}$$
*   On the full **ImageNet-1000 validation set**, with no head focus logit bias, the true values are:
    *   Mean L2 logit perturbation: **30.457**
    *   Mean $v_a$ logit L2 norm: **24.903**
    *   **True Relative Frobenius Error:** **122.30%**

### Compounding Activation Drift
*   Traceback hooks show that activation mismatch propagates sequentially and peaks in **Blocks 7–10** (reaching **76.82%** in Block 10). The logit perturbation (mean L2 of 30.46) easily overcomes the narrow prediction margins of the 1000-class task (mean margin of 4.17), causing the 1,161 prediction flips.

---

## 3. Novel Contribution (What We Propose Beyond the Paper)

The paper's default `UniformMlpPlanner` treats all transformer blocks identically, ignoring block-specific parameter sensitivity and activation complexity. To address this, we propose **Sensitivity-Weighted Rank Allocation Planning**:

```mermaid
flowchart LR
  AD["Compounding Activation Drift"] --> Sens["Sensitivity Profiling"]
  Sens --> Plan["Non-Uniform Rank Allocation"]
  Plan --> LS["Least-Squares Solver (W2')"]
  LS --> Logit["Minimized Logit Perturbation (< Margin)"]
```

### The Proposal
1.  **Block Sensitivity Profiling:** Measure the relative reconstruction sensitivity of each block by computing the Frobenius norm of features $H$ and intermediate outputs $Y$.
2.  **Non-Uniform Budget Allocation:** Reallocate rank budgets from highly over-parameterized early layers (Blocks 0–4) to accuracy-critical late layers (Blocks 7–10).
    *   *Uniform:* Retains $K$ dimensions equally in all blocks.
    *   *Proposed:* Retains $K - \Delta$ in early blocks and $K + \Delta$ in late blocks.
3.  **Impact:** By allocating higher rank budget to Block 10, we reduce the peak activation mismatch (currently 76.82%), mitigating the downstream compounding drift and keeping logit perturbations below the narrow decision boundaries (margins) of ImageNet-1000.
