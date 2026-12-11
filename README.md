# WSP-Bench: A Unified 6-Axis Evaluation Harness for Weight-Space Foundation Models

An extensible, pluggable Python evaluation harness (`WeightSpaceAdapter`), standardized **6-axis leaderboard**, **latent rate–distortion benchmark**, **LAPE positional conditioning ablation**, and **same-hardware A100 systems profile** for **Theta-200M**, **Theta-1B**, and **Theta-3B** by [Weight Space Labs](https://weightspacelabs.ai/theta/).

- **Author:** Satwik Srimath (Independent Researcher)
- **Interactive Leaderboard & Project Page:** [satwik-stp.github.io/theta-wsp-bench](https://satwik-stp.github.io/theta-wsp-bench/)
- **Paper:** [paper/main.md](paper/main.md) · [paper/main.tex](paper/main.tex) · [paper/references.bib](paper/references.bib)
- **Built on:** [weightspacelabs/theta](https://github.com/weightspacelabs/theta) · [Evaluation Model Zoos](https://huggingface.co/collections/weightspacelabs/eval-model-zoos)

---

## WSP-Bench v1.0 Leaderboard (0–100 Scale, BF16, NVIDIA A100-40GB)

| Model / Configuration | Fidelity | Cond. & LAPE | Symmetry | Forensics | Repair | Comp. & Sys. | **WSP-Bench** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Theta-200M` (Vanilla) | 65.5 | 75.0 | 27.1 | 80.0 | 5.4 | **88.5** | 56.9 |
| `Theta-1B` (Vanilla) | 82.9 | 93.4 | 27.0 | 80.8 | 7.1 | 85.3 | 62.8 |
| `Theta-3B` (Vanilla) | 88.3 | **96.2** | 27.5 | 76.7 | 4.0 | 81.8 | 62.4 |
| **`Theta-3B + WSP Toolkit`** | **90.5** | **96.2** | **79.3** | **94.0** | **88.4** | 81.8 | **88.4** |

> **Core Takeaway:** Scaling vanilla Theta 15× (`200M → 3B`) improves composite WSP-Bench by `+5.5` points (`56.9 → 62.4`), whereas pairing frozen `Theta-3B` with zero-retraining weight-space programming primitives (`WS-TTA`, zero-data scale canonicalization, Git Re-Basin alignment, and window-sliced 128-shot surgical latent repair) raises the composite score by **`+26.0` points** to **`88.4`**.

---

## Key Benchmark Discoveries

1. **Isotropic Latent Rate–Distortion Frontier (`10.7×` Lossless Compression):**
   - Uniform `INT6` latent quantization (`3.0` bits/param, **`10.7×` compression** vs. FP32) is strictly lossless across all 3 scales and architectures (`Theta-3B`: ViT-S `73.2% → 73.3%`, RN18-C10 `88.5% → 88.4%`, RN18-C100 `61.5% → 61.5%`), and `INT4` (`2.0` bpp, **`16×` compression**) retains `94.5%–97.2%` accuracy.
   - Dropping just `25%` of the 128 latent dimensions (`12` bpp) collapses every network to chance (`1.1%–11.4%`), proving maximal isotropic density across coordinates.
2. **LAPE Reliance Decay Law (`5×–10×` Drop With Scale):**
   - Zeroing or shuffling Layer-Aware Positional Encodings (LAPE) degrades `Theta-200M` by `−6.3 pp` / `−22.4 pp` (`−38.2 pp` on RN18-C10), shrinking 5–10× to **`−0.6 pp` / `−4.5 pp`** at `Theta-3B`.
3. **Cross-Modality Weight $R^2$ vs. LLM Perplexity Cliff & Systems Frontier:**
   - `Theta-3B` reconstructs `GPT-2 Small` (124M) to `R² = 0.8912` in `14.0s` (`13.2 GB` VRAM) with exact Gaussian shell equilibrium (`1.0004√128`), yet zero-shot LM perplexity still explodes (`108.5 → >10⁸`), while ImageNet `ResNet-50` and `MobileNetV2` accumulate `8,934` and `4,531` negative decoded BatchNorm variances.
   - Same-hardware A100-40GB encode throughput: **`41.7 Mparams/s`** (`1.6 GB` VRAM, `200M`) → **`21.9 M/s`** (`4.6 GB`, `1B`) → **`10.2 M/s`** (`13.2 GB`, `3B`).

---

## Quickstart

### Print the Leaderboard Locally

```bash
pip install -e .
wsp-bench report --scorecard results/wsp_bench_scorecard.json
```

### Plug In Any Custom Weight-Space Model

```python
from wsp_bench.adapter import WeightSpaceAdapter, ThetaAdapter

adapter = ThetaAdapter("weightspacelabs/theta-3B", device="cuda")
encoded = adapter.encode(my_pytorch_model)
reconstructed_sd = adapter.decode(encoded, my_pytorch_model.state_dict())
```

### Regenerate All 4 Figures or Re-Run Axis-6 GPU Benchmarks

```bash
python scripts/make_figures.py
# Optional GPU re-run on A100-40GB:
modal run --detach src/wsp_bench/run_modal.py
```

---

## Repository Structure

```text
theta-wsp-bench/
├── src/wsp_bench/
│   ├── adapter.py        # WeightSpaceAdapter protocol + official ThetaAdapter
│   ├── scorecard.py      # 6-axis normalization & leaderboard formatter
│   ├── cli.py            # `wsp-bench report` CLI
│   ├── cfg.py            # FastDetokenizer & internal decoder hook
│   ├── zoo.py            # Eval-zoo loaders & CIFAR-10/100 evaluators
│   └── run_modal.py      # Reproducible A100-40GB Axis-6 benchmark runner
├── scripts/
│   └── make_figures.py   # Regenerates all 4 publication figures from results/*.json
├── results/
│   ├── wsp_bench_scorecard.json
│   └── axis6_cross_rd_systems_bf16.json
├── paper/
│   ├── main.tex
│   ├── main.md
│   └── references.bib
└── docs/
    ├── index.html
    └── figures/
```

---

## Citation

If you use **WSP-Bench**, please cite **Weight Space Labs' Theta** alongside this repository:

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}

@misc{srimath2026wspbench,
  author = {Srimath, Satwik},
  title  = {WSP-Bench: A Unified 6-Axis Evaluation Harness for Weight-Space Foundation Models},
  year   = {2026},
  url    = {https://github.com/satwik-stp/theta-wsp-bench}
}
```

## License

Released under the [MIT License](LICENSE).
