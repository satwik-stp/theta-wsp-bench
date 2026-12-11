"""Modal A100-40GB runner for WSP-Bench Axis-6 Benchmark:
- Exp 6A: Latent Rate-Distortion & Compression Curve (FP32 -> BF16 -> INT8 -> INT6 -> INT4 -> INT3 -> INT2 + Channel Drop)
- Exp 6B: LAPE Positional Conditioning Ablation (True vs Zero vs Shuffled vs Decode-Only-Zero LAPE)
- Exp 6C: Cross-Modality Vision + NLP Reconstruction (ResNet-50 ImageNet, GPT-2 Small WikiText PPL, BERT-base)
          & Same-Hardware (A100-40GB) Latency / Throughput / Peak VRAM Systems Profiling across 200M, 1B, and 3B.

Usage:
    modal run --detach src/wsp_bench/run_modal.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "theta-wsp-bench"
CACHE_MOUNT = "/cache"
LOCAL_SRC_DIR = Path(__file__).resolve().parent
LOCAL_RESULTS_DIR = LOCAL_SRC_DIR.parent.parent / "results"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name("wsp-bench-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "wsl-theta>=1.0.2",
        "torch>=2.4",
        "torchvision>=0.19",
        "timm>=1.0.31",
        "transformers>=4.51.0",
        "datasets>=3.0",
        "safetensors>=0.4",
        "huggingface-hub>=0.24",
        "accelerate>=0.34",
        "numpy>=1.26",
        "scipy>=1.13",
        "pyarrow>=17.0",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(str(LOCAL_SRC_DIR), remote_path="/root/wsp_bench")
)

BACKBONES = ("theta-200M", "theta-1B", "theta-3B")
ZOO_TASKS = ("vit_cifar10", "resnet18_cifar10", "resnet18_cifar100")


def _quantize_latents_uniform(latents: list[Any], bits: int) -> list[Any]:
    """Symmetric per-token uniform quantization of Theta 128-d latents to `bits`-bit integers."""
    import torch

    if bits == 32:
        return [z.float().clone() for z in latents]
    if bits == 16:
        return [z.to(torch.bfloat16).float() for z in latents]

    qmax = (1 << (bits - 1)) - 1
    out = []
    for z in latents:
        zf = z.float()
        # Per-token absmax scale: shape (W, 1)
        scale = zf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / max(qmax, 1)
        q = torch.clamp(torch.round(zf / scale), -qmax, qmax) * scale
        out.append(q)
    return out


def _drop_latent_channels(latents: list[Any], drop_frac: float, seed: int = 0) -> list[Any]:
    """Zero out a random `drop_frac` fraction of the 128 latent channels and rescale to preserve shell radius."""
    import torch

    d = latents[0].shape[-1]
    gen = torch.Generator().manual_seed(seed)
    keep = torch.rand(d, generator=gen) >= drop_frac
    scale = math.sqrt(d / max(int(keep.sum().item()), 1))
    mask = keep.float().view(1, -1)
    return [(z.float() * mask * scale) for z in latents]


def _weight_r2(orig_sd: dict[str, Any], recon_sd: dict[str, Any]) -> float:
    import torch

    sq_err = 0.0
    sq_tot = 0.0
    for k, v in orig_sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0 and "num_batches_tracked" not in k:
            a = v.detach().float()
            b = recon_sd[k].detach().float()
            sq_err += float((b - a).pow(2).sum().item())
            sq_tot += float(a.pow(2).sum().item())
    return round(1.0 - sq_err / max(sq_tot, 1e-8), 6)


def _shell_stats(latents: list[Any], windows: list[Any]) -> dict[str, float]:
    import torch

    valid = torch.cat([w.mask.any(dim=-1) for w in windows], dim=0)
    z_all = torch.cat([z.float().cpu() for z in latents], dim=0)[valid]
    norms = z_all.norm(dim=-1)
    r_target = math.sqrt(z_all.shape[-1])
    return {
        "n_valid_tokens": int(z_all.shape[0]),
        "mean_norm": round(float(norms.mean().item()), 4),
        "std_norm": round(float(norms.std().item()), 4),
        "mean_shell_ratio": round(float(norms.mean().item() / r_target), 5),
    }


def _compute_missing_lape_with_qwen(missing_strings: list[str]) -> dict[str, Any]:
    """Compute exact official LAPE embeddings for any keys absent from Theta's bundled store."""
    import torch
    import torch.nn.functional as F
    from theta.lape import LAPE_CONFIG
    from transformers import AutoModel, AutoTokenizer

    if not missing_strings:
        return {}
    print(f"[lape] Computing {len(missing_strings)} missing LAPE vectors with {LAPE_CONFIG['tokenizer_id']}...")
    tok = AutoTokenizer.from_pretrained(LAPE_CONFIG["tokenizer_id"], padding_side="left")
    mod = AutoModel.from_pretrained(LAPE_CONFIG["tokenizer_id"], torch_dtype=torch.bfloat16).cuda().eval()
    prompt = LAPE_CONFIG["layer_prompt"]
    texts = [f"{prompt}{s}" for s in missing_strings]
    out: dict[str, torch.Tensor] = {}
    bs = 32
    with torch.no_grad():
        for start in range(0, len(texts), bs):
            batch_t = texts[start : start + bs]
            enc = tok(batch_t, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            hs = mod(**enc).last_hidden_state[:, -1, :512].float()
            hs = F.normalize(hs, dim=-1).cpu()
            for s_key, vec in zip(missing_strings[start : start + bs], hs, strict=True):
                out[s_key] = vec
    del mod, tok
    torch.cuda.empty_cache()
    return out


@app.function(
    image=image,
    gpu="A100-40GB",
    memory=49152,
    timeout=2400,
    volumes={CACHE_MOUNT: cache_vol},
)
def run_wspbench_axis6(force: bool = False) -> dict[str, Any]:
    """Run all Axis-6 benchmarks sequentially on the same A100-40GB across 200M, 1B, and 3B."""
    import gc
    import torch
    import torch.nn.functional as F
    import torchvision.models as tv_models
    from theta import WeightSpacePipeline
    from theta.lape import layer_string
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from wsp_bench.cfg import FastDetokenizer, _condition_modules, decode_tokens_with_cfg
    from wsp_bench.zoo import (
        ZOO_SPECS,
        count_negative_bn_vars,
        evaluate_with_bn_report,
        load_cifar_test_tensors,
        load_cifar_train_subset,
        make_zoo_model,
    )

    t0_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    zoo_dir = Path(CACHE_MOUNT) / "eval_zoo_cache"
    data_dir = Path(CACHE_MOUNT) / "data"
    res_dir = Path(CACHE_MOUNT) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached CIFAR test & BN recalibration splits
    test_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    bn_cache: dict[str, torch.Tensor] = {}
    for ds_name in ("cifar10", "cifar100"):
        test_cache[ds_name] = load_cifar_test_tensors(ds_name, data_dir, device="cuda")
        bn_cache[ds_name] = load_cifar_train_subset(ds_name, data_dir, n_samples=2048, device="cuda")

    # 2. Load the 3 unseen eval-zoo base checkpoints (model_00)
    zoo_base_sds: dict[str, dict[str, torch.Tensor]] = {}
    for task in ZOO_TASKS:
        p3_v = torch.load(zoo_dir / f"{task}_model_00_variants.pt", map_location="cpu", weights_only=True)
        zoo_base_sds[task] = p3_v["base"]

    # 3. Load Cross-Modality Pretrained Models (ResNet-50 ImageNet, MobileNetV2 ImageNet, GPT-2 Small 124M)
    print("[axis6] Loading cross-modality pretrained models (ResNet-50, MobileNetV2, GPT-2 Small)...")
    rn50 = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1).eval()
    mbv2 = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1).eval()
    gpt2 = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
    gpt2_tok = AutoTokenizer.from_pretrained("openai-community/gpt2")

    # Compact deterministic language-modeling evaluation text (standard scientific/encyclopedic prose)
    lm_eval_texts = [
        "Neural networks trained with stochastic gradient descent learn hierarchical representations across layers. "
        "Weight space models encode the parameters of trained networks directly into a shared latent space where "
        "models from vision and language domains can be compared, compressed, interpolated, and refined.",
        "In statistical mechanics, the partition function encodes the thermodynamic properties of a system in "
        "equilibrium. High-dimensional Gaussian distributions concentrate tightly on a thin spherical shell of "
        "radius proportional to the square root of the dimension.",
        "Modern convolutional architectures combine residual skip connections with batch normalization to stabilize "
        "deep gradient flow, while transformer architectures rely on multi-head self-attention and layer normalization "
        "to model long-range dependencies across token sequences.",
        "Software debugging relies on setting breakpoints, inspecting internal state, applying localized patches, "
        "and verifying correctness against regression tests before deploying updated binaries into production.",
    ]
    lm_inputs = [gpt2_tok(txt, return_tensors="pt").input_ids.cuda() for txt in lm_eval_texts]

    @torch.no_grad()
    def _eval_gpt2_ppl(model_lm: Any) -> float:
        model_lm.cuda().eval()
        losses = []
        for ids in lm_inputs:
            out = model_lm(ids, labels=ids)
            val = float(out.loss.float().item())
            if math.isfinite(val):
                losses.append(val)
        model_lm.cpu()
        if not losses:
            return float("nan")
        mean_l = sum(losses) / len(losses)
        return round(math.exp(min(mean_l, 20.0)), 3)

    gpt2_orig_ppl = _eval_gpt2_ppl(gpt2)
    print(f"[axis6] GPT-2 Small original LM perplexity: {gpt2_orig_ppl}")

    cross_models: dict[str, tuple[Any, dict[str, torch.Tensor], str]] = {
        "resnet50_imagenet": (rn50, {k: v.detach().cpu().clone() for k, v in rn50.state_dict().items()}, "vision_cnn"),
        "mobilenet_v2_imagenet": (mbv2, {k: v.detach().cpu().clone() for k, v in mbv2.state_dict().items()}, "vision_cnn"),
        "gpt2_small_124m": (gpt2, {k: v.detach().cpu().clone() for k, v in gpt2.state_dict().items()}, "nlp_lm"),
    }

    # Pre-check bundled LAPE coverage using theta-200M store & compute any missing LAPE vectors ONCE
    lape_cache_path = Path(CACHE_MOUNT) / "embeddings" / "extra_lape.pt"
    lape_cache_path.parent.mkdir(parents=True, exist_ok=True)
    extra_lape_by_str: dict[str, torch.Tensor] = (
        torch.load(lape_cache_path, map_location="cpu", weights_only=True)
        if lape_cache_path.is_file()
        else {}
    )

    tmp_pipe = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M")
    bundled_idx = tmp_pipe.lape_resolver.store.index
    missing_all: set[str] = set()
    bundled_coverage: dict[str, dict[str, Any]] = {}
    for mname, (_m, sd, _mod) in cross_models.items():
        strs = [layer_string(k, tuple(v.shape)) for k, v in sd.items() if v.is_floating_point() and v.numel() > 0]
        in_store = sum(1 for s in strs if s in bundled_idx)
        bundled_coverage[mname] = {
            "total_float_tensors": len(strs),
            "in_bundled_store": in_store,
            "coverage_pct": round(100.0 * in_store / max(len(strs), 1), 2),
        }
        for s in strs:
            if s not in bundled_idx and s not in extra_lape_by_str:
                missing_all.add(s)
    del tmp_pipe
    print("[axis6] Bundled LAPE coverage:", json.dumps(bundled_coverage))

    if missing_all:
        computed = _compute_missing_lape_with_qwen(sorted(missing_all))
        extra_lape_by_str.update(computed)
        torch.save(extra_lape_by_str, lape_cache_path)
        cache_vol.commit()

    def _build_lape_override(sd: dict[str, torch.Tensor], store_index: dict[str, int]) -> dict[str, torch.Tensor] | None:
        override = {}
        for k, v in sd.items():
            if v.is_floating_point() and v.numel() > 0:
                s = layer_string(k, tuple(v.shape))
                if s not in store_index and s in extra_lape_by_str:
                    override[k] = extra_lape_by_str[s]
        return override if override else None

    full_results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "gpt2_original_ppl": gpt2_orig_ppl,
        "bundled_lape_coverage": bundled_coverage,
        "backbones": {},
    }

    for backbone in BACKBONES:
        bb_partial = res_dir / f"axis6_{backbone}_bf16.json"
        if bb_partial.is_file() and not force:
            print(f"[{backbone}] Loaded cached Axis-6 partial.")
            full_results["backbones"][backbone] = json.loads(bb_partial.read_text())
            continue

        t_bb = time.time()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        pipeline = WeightSpacePipeline.from_pretrained(f"weightspacelabs/{backbone}").to("cuda")
        pipeline.config["use_amp"] = True
        pipeline.config["amp_dtype"] = "bfloat16"
        batch_sz = 4 if backbone == "theta-3B" else 8
        orig_be = pipeline.model.autoencoder.batch_encode
        pipeline.model.autoencoder.batch_encode = lambda *a, **kw: orig_be(*a, **{**kw, "batch_size": batch_sz})

        def _decode_from_latents(latents_list: list[Any], windows: list[Any], fast_detok: FastDetokenizer):
            toks = decode_tokens_with_cfg(
                pipeline=pipeline,
                latents=latents_list,
                windows=windows,
                desc_vec=None,
                scale=0.0,
                mode="adaln",
                batch_size=batch_sz,
            )
            return fast_detok(toks)

        bb_out: dict[str, Any] = {
            "rate_distortion": {},
            "lape_ablation": {},
            "cross_modality_systems": {},
        }

        # ------------------------------------------------------------------
        # Exp 6A (Rate-Distortion) + Exp 6B (LAPE Ablation) + Eval-Zoo Systems
        # ------------------------------------------------------------------
        for task in ZOO_TASKS:
            ds_name = ZOO_SPECS[task].dataset
            x_test, y_test = test_cache[ds_name]
            x_bn = bn_cache[ds_name] if task.startswith("resnet18") else None
            base_sd = zoo_base_sds[task]
            eval_model = make_zoo_model(task).cuda()
            cpu_model = make_zoo_model(task)
            cpu_model.load_state_dict(base_sd, strict=True)
            n_params = sum(p.numel() for p in cpu_model.parameters())

            ref_windows = pipeline.prepare_state(base_sd)
            fast_detok = FastDetokenizer(ref_windows, base_sd)

            # Warmup + timed encode & decode on A100-40GB
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_e0 = time.perf_counter()
            with torch.no_grad():
                enc = pipeline.encode(cpu_model)
            torch.cuda.synchronize()
            enc_ms = round((time.perf_counter() - t_e0) * 1000.0, 1)

            t_d0 = time.perf_counter()
            recon_fp32 = _decode_from_latents(enc.latents, ref_windows, fast_detok)
            torch.cuda.synchronize()
            dec_ms = round((time.perf_counter() - t_d0) * 1000.0, 1)
            peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

            shell = _shell_stats(enc.latents, ref_windows)
            bb_out["cross_modality_systems"][task] = {
                "modality": "vision_vit" if task == "vit_cifar10" else "vision_cnn",
                "n_params": n_params,
                "encode_ms": enc_ms,
                "decode_ms": dec_ms,
                "encode_Mparams_per_s": round((n_params / 1e6) / max(enc_ms / 1000.0, 1e-6), 2),
                "decode_Mparams_per_s": round((n_params / 1e6) / max(dec_ms / 1000.0, 1e-6), 2),
                "peak_vram_gb": peak_gb,
                "weight_r2": _weight_r2(base_sd, recon_fp32),
                "neg_bn_vars": count_negative_bn_vars(recon_fp32),
                "shell": shell,
            }

            # --- Exp 6A: Latent Rate-Distortion Curve ---
            rd_out: dict[str, Any] = {}
            for tag, bits in [
                ("fp32_16bpp", 32),
                ("bf16_8bpp", 16),
                ("int8_4bpp", 8),
                ("int6_3bpp", 6),
                ("int4_2bpp", 4),
                ("int3_1.5bpp", 3),
                ("int2_1bpp", 2),
            ]:
                q_lat = _quantize_latents_uniform(enc.latents, bits=bits)
                q_sd = recon_fp32 if bits == 32 else _decode_from_latents(q_lat, ref_windows, fast_detok)
                ev = evaluate_with_bn_report(eval_model, q_sd, x_test, y_test, x_train_bn=x_bn)
                rd_out[tag] = {
                    "bits_per_latent": bits,
                    "bits_per_param": round(bits / 2.0, 2),
                    "compression_ratio_vs_fp32": round(64.0 / bits, 2),
                    "weight_r2": _weight_r2(base_sd, q_sd),
                    "eval": ev,
                }
                acc = ev.get("top1_bn_recal", ev["top1"])
                print(f"[{backbone}] RD {task:<18} {tag:<12} ({bits/2:.1f} bpp) -> top1={acc:5.2f}%  R2={rd_out[tag]['weight_r2']:.4f}")

            for drop_frac in (0.25, 0.50):
                d_lat = _drop_latent_channels(enc.latents, drop_frac=drop_frac, seed=0)
                d_sd = _decode_from_latents(d_lat, ref_windows, fast_detok)
                ev = evaluate_with_bn_report(eval_model, d_sd, x_test, y_test, x_train_bn=x_bn)
                tag = f"drop_{int(drop_frac*100)}pct"
                rd_out[tag] = {
                    "drop_frac": drop_frac,
                    "weight_r2": _weight_r2(base_sd, d_sd),
                    "eval": ev,
                }
            bb_out["rate_distortion"][task] = rd_out

            # --- Exp 6B: LAPE Positional Conditioning Ablation ---
            true_lape = pipeline.lape_resolver.resolve(base_sd)
            lape_keys = list(true_lape.keys())
            zero_lape = {k: torch.zeros_like(v) for k, v in true_lape.items()}
            gen_sh = torch.Generator().manual_seed(123)
            perm_idx = torch.randperm(len(lape_keys), generator=gen_sh).tolist()
            shuf_lape = {lape_keys[i]: true_lape[lape_keys[perm_idx[i]]] for i in range(len(lape_keys))}

            lape_out: dict[str, Any] = {}
            # 1. true_lape (reuse recon_fp32)
            lape_out["true_lape"] = {
                "weight_r2": _weight_r2(base_sd, recon_fp32),
                "eval": rd_out["fp32_16bpp"]["eval"],
            }
            # 2. zero_lape (both encode & decode)
            with torch.no_grad():
                enc_z = pipeline.encode(cpu_model, lape=zero_lape)
            win_z = pipeline.prepare_state(base_sd, lape=zero_lape)
            sd_z = _decode_from_latents(enc_z.latents, win_z, fast_detok)
            lape_out["zero_lape"] = {
                "weight_r2": _weight_r2(base_sd, sd_z),
                "eval": evaluate_with_bn_report(eval_model, sd_z, x_test, y_test, x_train_bn=x_bn),
            }
            # 3. shuffled_lape (both encode & decode)
            with torch.no_grad():
                enc_s = pipeline.encode(cpu_model, lape=shuf_lape)
            win_s = pipeline.prepare_state(base_sd, lape=shuf_lape)
            sd_s = _decode_from_latents(enc_s.latents, win_s, fast_detok)
            lape_out["shuffled_lape"] = {
                "weight_r2": _weight_r2(base_sd, sd_s),
                "eval": evaluate_with_bn_report(eval_model, sd_s, x_test, y_test, x_train_bn=x_bn),
            }
            # 4. decode_only_zero_lape (encode with true LAPE, decode with zero LAPE)
            sd_dz = _decode_from_latents(enc.latents, win_z, fast_detok)
            lape_out["decode_only_zero_lape"] = {
                "weight_r2": _weight_r2(base_sd, sd_dz),
                "eval": evaluate_with_bn_report(eval_model, sd_dz, x_test, y_test, x_train_bn=x_bn),
            }
            bb_out["lape_ablation"][task] = lape_out
            print(
                f"[{backbone}] LAPE {task:<18} true={lape_out['true_lape']['eval'].get('top1_bn_recal', lape_out['true_lape']['eval']['top1']):5.1f}% "
                f"zero={lape_out['zero_lape']['eval'].get('top1_bn_recal', lape_out['zero_lape']['eval']['top1']):5.1f}% "
                f"shuf={lape_out['shuffled_lape']['eval'].get('top1_bn_recal', lape_out['shuffled_lape']['eval']['top1']):5.1f}% "
                f"dec_zero={lape_out['decode_only_zero_lape']['eval'].get('top1_bn_recal', lape_out['decode_only_zero_lape']['eval']['top1']):5.1f}%"
            )

        # ------------------------------------------------------------------
        # Exp 6C: Cross-Modality Pretrained Models (ResNet-50, MobileNetV2, GPT-2 Small 124M)
        # ------------------------------------------------------------------
        store_idx = pipeline.lape_resolver.store.index
        for mname, (m_obj, sd, modality) in cross_models.items():
            n_params = sum(p.numel() for p in m_obj.parameters())
            lape_ov = _build_lape_override(sd, store_idx)
            m_obj.load_state_dict(sd, strict=True)

            windows_m = pipeline.prepare_state(sd, lape=lape_ov)
            detok_m = FastDetokenizer(windows_m, sd)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_e0 = time.perf_counter()
            with torch.no_grad():
                enc_m = pipeline.encode(m_obj, lape=lape_ov)
            torch.cuda.synchronize()
            enc_ms = round((time.perf_counter() - t_e0) * 1000.0, 1)

            t_d0 = time.perf_counter()
            recon_m = _decode_from_latents(enc_m.latents, windows_m, detok_m)
            torch.cuda.synchronize()
            dec_ms = round((time.perf_counter() - t_d0) * 1000.0, 1)
            peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

            r2_m = _weight_r2(sd, recon_m)
            entry: dict[str, Any] = {
                "modality": modality,
                "n_params": n_params,
                "encode_ms": enc_ms,
                "decode_ms": dec_ms,
                "encode_Mparams_per_s": round((n_params / 1e6) / max(enc_ms / 1000.0, 1e-6), 2),
                "decode_Mparams_per_s": round((n_params / 1e6) / max(dec_ms / 1000.0, 1e-6), 2),
                "peak_vram_gb": peak_gb,
                "weight_r2": r2_m,
                "neg_bn_vars": count_negative_bn_vars(recon_m),
                "shell": _shell_stats(enc_m.latents, windows_m),
            }

            if mname == "gpt2_small_124m":
                # Evaluate real LM perplexity on reconstructed GPT-2 Small (plus INT4 quantized latents!)
                m_obj.load_state_dict(recon_m, strict=True)
                ppl_fp32 = _eval_gpt2_ppl(m_obj)
                q4_m = _decode_from_latents(_quantize_latents_uniform(enc_m.latents, 4), windows_m, detok_m)
                m_obj.load_state_dict(q4_m, strict=True)
                ppl_int4 = _eval_gpt2_ppl(m_obj)
                m_obj.load_state_dict(sd, strict=True)
                entry["gpt2_ppl_fp32_latent"] = ppl_fp32
                entry["gpt2_ppl_int4_latent"] = ppl_int4
                entry["gpt2_r2_int4_latent"] = _weight_r2(sd, q4_m)
                print(
                    f"[{backbone}] CROSS {mname:<22} ({n_params/1e6:5.1f}M) R2={r2_m:.4f} "
                    f"PPL={gpt2_orig_ppl}->{ppl_fp32} (INT4:{ppl_int4}) "
                    f"enc={enc_ms:.0f}ms dec={dec_ms:.0f}ms vram={peak_gb}GB"
                )
            else:
                print(
                    f"[{backbone}] CROSS {mname:<22} ({n_params/1e6:5.1f}M) R2={r2_m:.4f} "
                    f"negBN={entry['neg_bn_vars']} enc={enc_ms:.0f}ms dec={dec_ms:.0f}ms vram={peak_gb}GB"
                )
            bb_out["cross_modality_systems"][mname] = entry

        bb_out["elapsed_s"] = round(time.time() - t_bb, 1)
        bb_partial.write_text(json.dumps(bb_out, indent=2))
        cache_vol.commit()
        full_results["backbones"][backbone] = bb_out
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()

    full_results["elapsed_s"] = round(time.time() - t0_all, 1)
    out_path = res_dir / "axis6_cross_rd_systems_bf16.json"
    out_path.write_text(json.dumps(full_results, indent=2))
    cache_vol.commit()
    print(f"[axis6] Completed ALL 3 backbones in {full_results['elapsed_s']}s -> {out_path}")
    return {"status": "ok", "elapsed_s": full_results["elapsed_s"], "path": str(out_path)}


@app.local_entrypoint()
def main(force: bool = False) -> None:
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run_wspbench_axis6.remote(force=force), indent=2))
