# WSP-Bench: A Unified 6-Axis Evaluation Harness, Rate–Distortion Benchmark, and Scaling Leaderboard for Weight-Space Foundation Models

**Satwik Srimath** — Independent Researcher  
Code & Leaderboard: [github.com/satwik-stp/theta-wsp-bench](https://github.com/satwik-stp/theta-wsp-bench)  
Built on [Theta](https://github.com/weightspacelabs/theta) by [Weight Space Labs](https://weightspacelabs.ai/theta/)

---

## Abstract

We introduce **WSP-Bench**, an open-source, pluggable 6-axis evaluation harness (`WeightSpaceAdapter`) and standardized scaling leaderboard for Weight-Space Foundation Models covering: **(1) Fidelity & Calibration**, **(2) Conditioning & LAPE Robustness**, **(3) Functional Symmetry & Geometry**, **(4) Forensics & Provenance**, **(5) Surgical Few-Shot Repair**, and **(6) Latent Rate–Distortion, Cross-Modality Reconstruction, and Same-Hardware Systems Efficiency**.

Evaluating `Theta-200M`, `Theta-1B`, and `Theta-3B` on an NVIDIA A100-40GB alongside a zero-retraining **WSP Toolkit** (`WS-TTA`, zero-data scale canonicalization, Git Re-Basin alignment, and window-sliced 128-shot surgical latent repair) establishes four core benchmark discoveries:

1. **Scaling Plateau vs. Zero-Retraining WSP Toolkit Lift:** Scaling vanilla Theta 15× (`200M → 3B`) raises the composite WSP-Bench score by only **`+5.5` points** (`56.9 → 62.8 → 62.4`) because parameter scale never fixes symmetry quotienting (`27.5`) or naive global repair (`4.0`). Pairing frozen `Theta-3B` with zero-retraining weight-space programming primitives leaps the composite score by **`+26.0` points** to **`88.4`**!
2. **Isotropic Rate–Distortion Frontier (`10.7×` Lossless at `INT6`, Collapse Under `25%` Channel Drop):** Uniform `INT6` latent quantization (`3.0 bits/param`, **`10.7×` compression** vs. FP32) is strictly lossless across all 3 scales and architectures (`Theta-3B`: ViT-S `73.2% → 73.3%`, RN18-C10 `88.5% → 88.4%`, RN18-C100 `61.5% → 61.5%`), and `INT4` (`2.0 bpp`, **`16×` compression**) retains `94.5%–97.2%` accuracy—yet dropping just `25%` of the 128 latent channels (`12 bpp`) collapses every model to chance (`1.1%–11.4%`), proving maximal isotropic density across coordinates.
3. **LAPE Reliance Decay Law (`5×–10×` Drop With Scale):** Zeroing or shuffling Layer-Aware Positional Encodings (LAPE) drops `Theta-200M` by `−6.3 pp` / `−22.4 pp` (`−38.2 pp` on RN18-C10), decaying 5–10× to **`−0.6 pp` / `−4.5 pp`** at `Theta-3B` (and `+1.5 pp` zero-LAPE on RN18-C100).
4. **Cross-Modality $R^2$ vs. LLM Perplexity Cliff & Systems Profile:** `Theta-3B` reconstructs `GPT-2 Small` (124M) to `R² = 0.8912` in `14.0s` (`13.2 GB` VRAM) with exact shell equilibrium (`1.0004√128`), yet zero-shot LM perplexity explodes (`108.5 → >10⁸`), while `ResNet-50` and `MobileNetV2` accumulate `8,934` and `4,531` negative BatchNorm variances.

---

## 1. WSP-Bench v1.0 Leaderboard

![WSP-Bench 6-axis radar chart and composite score comparison](../docs/figures/fig1_wspbench_radar_and_scores.png)

| Model / Configuration | Fidelity | Cond. & LAPE | Symmetry | Forensics | Repair | Comp. & Sys. | **WSP-Bench** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Theta-200M` (Vanilla) | 65.5 | 75.0 | 27.1 | 80.0 | 5.4 | **88.5** | 56.9 |
| `Theta-1B` (Vanilla) | 82.9 | 93.4 | 27.0 | 80.8 | 7.1 | 85.3 | 62.8 |
| `Theta-3B` (Vanilla) | 88.3 | **96.2** | 27.5 | 76.7 | 4.0 | 81.8 | 62.4 |
| **`Theta-3B + WSP Toolkit`** | **90.5** | **96.2** | **79.3** | **94.0** | **88.4** | 81.8 | **88.4** |

---

## 2. Latent Rate–Distortion & Channel Dropout

![Latent Rate-Distortion Frontier across 200M, 1B, and 3B](../docs/figures/fig2_rate_distortion_compression.png)

---

## 3. LAPE Positional Conditioning Decay Law

![LAPE reliance decay across Theta 200M, 1B, and 3B](../docs/figures/fig3_lape_reliance_decay.png)

---

## 4. Cross-Modality Reconstruction & A100-40GB Systems Profile

![Cross-modality Weight R2 and A100-40GB Pareto frontier](../docs/figures/fig4_cross_modality_and_pareto.png)

---

## Citation

Please cite **Weight Space Labs' Theta** alongside this benchmark:

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}
```
