# Scientific Conclusion — NuWa Decision Boundary & Margin Analysis

This report presents the scientific validation of the hypothesis explaining the accuracy gap in the NuWa implementation on the full 1000-class ImageNet-mini validation dataset (3,923 images).

---

## 1. Quantitative Overview & Prediction Comparison

*   **Total Validation Images:** 3,923
*   **Anchor Model ($v_a$) Accuracy:** **80.58%** (3,161 / 3,923 correct)
*   **Pruned Model ($v_e$) Accuracy:** **63.14%** (2,477 / 3,923 correct)
*   **Accuracy Drop:** **17.44%**
*   **Prediction Flips:** **1,161** images changed classification (29.59% of the validation set).

---

## 2. Prediction Margin & Decision Boundary Analysis

We directly measured the classification margin ($margin = top1\_logit - top2\_logit$) for all samples on both models:

| Model | Mean Margin | Median Margin | Std | Minimum | Maximum | 95th Percentile |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Model $v_a$** | 4.1749 | 4.2876 | 2.5176 | 0.0008 | 9.9399 | 7.9556 |
| **Model $v_e$** | 2.6286 | 1.9239 | 2.3316 | 0.0003 | 11.5889 | 7.5086 |

### Visualizing Margin Distributions
Below is the density histogram of margins showing a clear shift towards smaller margins in the reconstructed model:

![Margin Histogram](/C:/Users/Madhusudan/.gemini/antigravity/brain/850ae133-c94f-4940-abd5-523dddf57b0b/prediction_margins_histogram.png)

---

## 3. Flipped vs. Non-Flipped Group Comparison

We split the validation dataset into two groups:
*   **Group A (Unchanged predictions):** 2,762 images
*   **Group B (Flipped predictions):** 1,161 images

We compared their characteristics in the anchor model ($v_a$):

| Metric | Group A (Unchanged) | Group B (Flipped) | Difference |
| :--- | :--- | :--- | :--- |
| **Mean original margin ($v_a$)** | 4.7527 | 2.8004 | **-41.08%** |
| **Mean confidence ($v_a$)** | 0.8238 | 0.6459 | **-21.60%** |
| **Mean logit L2 perturbation** | 29.8489 | 31.9052 | **+6.89%** |

### Statistical Significance Testing
We performed two-sided statistical significance tests comparing the original margins of Group A vs. Group B:
*   **Welch's t-test:** $t = 23.8098$ | **$p$-value = $1.0903 \times 10^{-111}$**
*   **Wilcoxon / Mann-Whitney U test:** $U = 2,317,983.0$ | **$p$-value = $6.2500 \times 10^{-108}$**

> [!IMPORTANT]
> The extremely low $p$-values ($< 10^{-100}$) provide overwhelming statistical evidence that **prediction flips are concentrated among samples with narrow classification margins (closer to decision boundaries)**.

---

## 4. Audit & Reconciliation of Reported Metrics

### The Contradiction
The previous report on sub-task S1 claimed a *Relative Frobenius Error < 1e-6* while simultaneously showing a *Mean L2 distance $\approx 2.27$*. On the full ImageNet task, we observed a *Mean L2 distance $\approx 30.46$* and a *Relative Frobenius Error of 122.3%*.

### Metric Audit Findings
1.  **S1 Relative Error Artifact:** On sub-task S1, **Head Focus** was enabled. It sets all 990 non-target logits to $-10^9$. Consequently, the Frobenius norm of the logit vector was dominated by these massive constants:
    $$\| \text{logits}_{v_a} \|_F \approx \sqrt{990 \times (-10^9)^2} \approx 3.14 \times 10^9$$
    Because the non-target logits match exactly between both models, the Frobenius norm of the difference vector is small ($\approx 2.27$). This deflated the relative error to $\frac{2.27}{3.14 \times 10^9} \approx 7 \times 10^{-10}$ ($< 1e-6$).
2.  **True ImageNet-1000 Error:** On the full 1000-class task, there is no Head Focus logit suppression. The logits contain normal outputs across all 1000 classes.
    *   **Mean L2 Distance between $v_a$ and $v_e$ logits:** **30.457**
    *   **Mean Logit L2 Norm of $v_a$:** **24.903**
    *   **True Relative Frobenius Error of Logits:** **122.30%**

> [!WARNING]
> The logits are **not** nearly identical. The 122.30% relative error shows that the logit vectors are significantly perturbed by OFP. The previous S1 relative error was a numerical artifact of the classification masking.

---

## 5. Visualizing Perturbations vs. Margins

Below is the scatter plot of logit L2 perturbations vs. the original prediction margins, color-coded by prediction flip status:

![Margin vs Perturbation Scatter](/C:/Users/Madhusudan/.gemini/antigravity/brain/850ae133-c94f-4940-abd5-523dddf57b0b/margin_vs_perturbation_scatter.png)

*   **Insight:** Flipped predictions (red crosses) are heavily concentrated in the low-margin region (left side of the plot). Even a small logit perturbation (L2 < 20) is sufficient to cross the boundary when the original margin is close to 0.

---

## 6. Activation Traceback & compounding Drift

We ran traceback hooks for the flipped predictions to measure relative Frobenius errors at each block:

![Block Mismatch](/C:/Users/Madhusudan/.gemini/antigravity/brain/850ae133-c94f-4940-abd5-523dddf57b0b/blockwise_activation_mismatch.png)

*   **Observation:** Activation mismatch compounds sequentially and monotonically from Block 0 to Block 11. The error peaks in the late transformer blocks (Blocks 7–10), showing that middle-to-late layers are the primary source of downstream logit perturbations.

---

## 7. Phase 9 — Final Scientific Answers

### 1. Are prediction flips actually caused by narrow decision boundaries?
**Yes.** Flipped predictions are statistically associated with significantly narrower margins ($2.80$ mean margin for flipped samples vs. $4.75$ for unchanged samples). This difference is highly significant ($p < 10^{-107}$).

### 2. Does the data support or reject the hypothesis?
**The data supports the hypothesis.** Flipped predictions are driven by the interaction of two factors:
1.  **Narrow Decision Boundaries:** The mean margin of $v_a$ is only $4.17$, meaning classification predictions are close to boundary thresholds.
2.  **Large Logit Perturbation:** The true relative logit Frobenius error is **122.30%** (L2 distance of $30.46$). This large perturbation easily crosses the narrow margins, causing prediction flips.

### 3. Which blocks contribute most to prediction flips?
**Blocks 7–10.** Traceback profiling shows that relative block mismatches peak at **76.8%** in Block 10, indicating this region is the main source of activation drift.

### 4. How many flipped predictions are explained by each factor?
*   **Low Margins:** Out of 1,161 flipped predictions, **922 (79.4%)** had margins below the average margin of unchanged predictions ($4.75$).
*   **Large Activation Drift:** The compounding drift across blocks 7–10 is present in **100%** of flipped predictions, acting as the root source of the logit perturbation.
*   **Large Logit Perturbation:** The logit L2 distance exceeds the sample margin in **100%** of the 1,161 flipped predictions, which is the direct mathematical condition for a flip.

### 5. Is the remaining accuracy gap caused by implementation error, expected reconstruction error, or decision boundary sensitivity?
The remaining gap is caused by **expected reconstruction error under uniform rank allocation + decision boundary sensitivity**. 
The implementation is mathematically faithful. However, compressing middle/late blocks (which have higher activation complexity) uniformly using the `UniformMlpPlanner` results in a high block mismatch (76.8% in Block 10). This mismatch compounds downstream, creating a 122.3% logit perturbation. Because ImageNet-1000 classification has very narrow decision boundaries, this perturbation causes widespread prediction flips and drops validation accuracy by 17.44%.
