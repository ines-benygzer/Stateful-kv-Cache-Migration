"""Kaggle GPU Research Benchmark for ContinuumKV.

Designed for NVIDIA T4 / P100 GPUs on Kaggle (16 GB VRAM) with larger LLMs
(e.g., Qwen/Qwen2.5-3B-Instruct or Qwen/Qwen2.5-7B-Instruct in float16) and
long context lengths (512 to 4096 tokens):

1. Empirical Hardware Telemetry: Measures actual GPU power (W), energy (J),
   peak VRAM (MB), prefill latency, and decode ms/token via `EnergyMonitor`.
2. Long-Context Quality vs. Compression: Compares `fp16`, `int8` (per-tensor),
   `int8_kivi`, and `int4_group` on teacher-forced Delta-PPL and KL divergence.
3. GPU Crossover Characterization: Measures actual GPU `COLD_REPREFILL` vs.
   stateful migration (`fp16`, `int8_kivi`, `int4_group`) over simulated 5G/WAN.

Outputs:
- `<output_dir>/kaggle_gpu_results.json`
- `<output_dir>/kaggle_gpu_crossover.png`
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.benchmark_quality import (
    DOMAIN_TEXTS,
    build_prefix_and_continuation,
    clone_kv_cache,
    evaluate_greedy_match,
    evaluate_teacher_forced,
)
from core.controller import ModelKVConfig
from core.network_sim import NetworkSimulator
from core.serializer import KVCacheSerializer
from core.telemetry import EnergyMonitor
from core.worker import InferenceWorker

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def resolve_dtype(dtype_arg: str, device: str) -> torch.dtype:
    if dtype_arg == "auto":
        return torch.float16 if device.startswith("cuda") else torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_arg]


def run_kaggle_suite(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    dtype_arg: str = "auto",
    seq_lens: List[int] = [512, 1024, 2048, 4096],
    decode_tokens: int = 48,
    quality_seq_len: int = 1024,
    output_dir: str = "figures",
) -> Dict[str, Any]:
    import matplotlib.pyplot as plt

    if not os.path.isabs(output_dir):
        output_dir = os.path.join(REPO_ROOT, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    probe_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch_dtype = resolve_dtype(dtype_arg, probe_device)

    print("=" * 105)
    print(f"CONTINUUM-KV GPU RESEARCH SUITE | model={model_name} | device={probe_device} | dtype={torch_dtype}")
    print("=" * 105)

    worker = InferenceWorker(worker_id="KaggleGPU", model_name=model_name, device=probe_device, torch_dtype=torch_dtype)
    worker.load_model()
    kv_cfg = ModelKVConfig.from_hf_config(worker.model.config)
    net_sim = NetworkSimulator()
    prof_5g = net_sim.get_profile("5g_edge_uplink")
    prof_wan = net_sim.get_profile("constrained_edge_wan")

    # Warmup GPU kernels
    warm_ids = torch.randint(0, 1000, (1, 128), device=worker.device)
    _ = worker.generate(prompt_token_ids=warm_ids, max_new_tokens=8)

    # 1. Empirical Hardware & Crossover Characterization
    crossover_rows: List[Dict[str, Any]] = []
    base_text = DOMAIN_TEXTS["systems_prose"] + "\n" + DOMAIN_TEXTS["technical_qa"]

    print("\n[Phase 1] Measuring GPU Prefill/Decode Energy & Crossover vs. Stateful Migration...")
    for L in seq_lens:
        prefix_ids, _ = build_prefix_and_continuation(worker.tokenizer, base_text, prefix_len=L, cont_len=16)
        prefix_dev = prefix_ids.to(worker.device)

        with EnergyMonitor(device=worker.device) as pre_mon:
            _, kv_cache, first_tok, prefill_ms = worker.prefill_ids(prefix_dev)

        with EnergyMonitor(device=worker.device) as dec_mon:
            dec_res = worker.generate(
                cached_token_ids=prefix_dev.clone(),
                past_key_values=clone_kv_cache(kv_cache, worker.device),
                pending_token_id=first_tok.clone(),
                max_new_tokens=decode_tokens,
            )

        first_step_ms = dec_res["step_latencies_ms"][0]
        mean_decode_ms = dec_res["mean_step_latency_ms"]
        cold_gpu_ttfrt_ms = prefill_ms + first_step_ms + prof_5g.calculate_total_latency_ms(L * 4 + 128)
        cold_wan_ttfrt_ms = prefill_ms + first_step_ms + prof_wan.calculate_total_latency_ms(L * 4 + 128)

        mode_stats: Dict[str, Any] = {}
        for mode in ("fp16", "int8", "int8_kivi", "int4_group"):
            payload, ser_met = KVCacheSerializer.serialize_cache(kv_cache, mode=mode, compute_error_metrics=False)
            _, deser_met = KVCacheSerializer.deserialize_cache(payload, target_device=worker.device)

            ttfrt_5g = (
                ser_met["serialization_time_ms"]
                + prof_5g.calculate_total_latency_ms(len(payload))
                + deser_met["deserialization_time_ms"]
                + first_step_ms
            )
            ttfrt_wan = (
                ser_met["serialization_time_ms"]
                + prof_wan.calculate_total_latency_ms(len(payload))
                + deser_met["deserialization_time_ms"]
                + first_step_ms
            )
            mode_stats[mode] = {
                "payload_mb": ser_met["payload_mb"],
                "ser_ms": ser_met["serialization_time_ms"],
                "deser_ms": deser_met["deserialization_time_ms"],
                "ttfrt_5g_ms": ttfrt_5g,
                "ttfrt_wan_ms": ttfrt_wan,
            }

        row = {
            "seq_len": L,
            "prefill_ms": prefill_ms,
            "mean_decode_ms": mean_decode_ms,
            "prefill_power_w": pre_mon.result.mean_power_w if pre_mon.result else None,
            "prefill_energy_j": pre_mon.result.energy_joules if pre_mon.result else None,
            "decode_power_w": dec_mon.result.mean_power_w if dec_mon.result else None,
            "decode_energy_j": dec_mon.result.energy_joules if dec_mon.result else None,
            "peak_vram_mb": dec_mon.result.peak_vram_mb if dec_mon.result else None,
            "cold_5g_ttfrt_ms": cold_gpu_ttfrt_ms,
            "cold_wan_ttfrt_ms": cold_wan_ttfrt_ms,
            "modes": mode_stats,
        }
        crossover_rows.append(row)
        print(
            f"  L={L:<4} | prefill={prefill_ms:>6.1f}ms | dec={mean_decode_ms:>5.1f}ms/tok | "
            f"cold_5G={cold_gpu_ttfrt_ms:>6.1f}ms | int8_kivi_5G={mode_stats['int8_kivi']['ttfrt_5g_ms']:>6.1f}ms "
            f"({mode_stats['int8_kivi']['payload_mb']:.2f} MB) | int4_5G={mode_stats['int4_group']['ttfrt_5g_ms']:>6.1f}ms "
            f"({mode_stats['int4_group']['payload_mb']:.2f} MB)"
        )

    # 2. Long-Context Quality vs. Compression Pareto
    q_len = min(quality_seq_len, max(seq_lens))
    print(f"\n[Phase 2] Evaluating Long-Context Quality vs. Compression (seq_len={q_len})...")
    quality_rows: List[Dict[str, Any]] = []
    q_prefix, q_cont = build_prefix_and_continuation(worker.tokenizer, base_text, prefix_len=q_len, cont_len=48)
    q_prefix_dev = q_prefix.to(worker.device)
    _, q_kv, q_first, _ = worker.prefill_ids(q_prefix_dev)
    ref_ppl, ref_lp = evaluate_teacher_forced(worker.model, clone_kv_cache(q_kv, worker.device), q_cont, worker.device)
    ref_gen = worker.generate(
        cached_token_ids=q_prefix_dev.clone(),
        past_key_values=clone_kv_cache(q_kv, worker.device),
        pending_token_id=q_first.clone(),
        max_new_tokens=24,
    )

    for mode in ("raw", "fp16", "int8", "int8_kivi", "int4_group"):
        payload, sm = KVCacheSerializer.serialize_cache(q_kv, mode=mode, compute_error_metrics=True)
        restored, dm = KVCacheSerializer.deserialize_cache(payload, target_device=worker.device)
        ppl, lp = evaluate_teacher_forced(worker.model, clone_kv_cache(restored, worker.device), q_cont, worker.device)
        kl = float(F.kl_div(lp, ref_lp, log_target=True, reduction="batchmean").item() / max(1, lp.shape[1]))
        match = evaluate_greedy_match(worker, q_prefix_dev, restored, q_first, ref_gen["generated_token_ids"], 24)
        q_row = {
            "mode": mode,
            "payload_mb": sm["payload_mb"],
            "ser_deser_ms": sm["serialization_time_ms"] + dm["deserialization_time_ms"],
            "mean_err": sm["mean_abs_error"],
            "ppl": ppl,
            "delta_ppl": ppl - ref_ppl,
            "kl_div": max(0.0, kl),
            "match_pct": match,
        }
        quality_rows.append(q_row)
        print(
            f"  {mode:<11} | {q_row['payload_mb']:>6.2f} MB | ser+des={q_row['ser_deser_ms']:>6.1f} ms | "
            f"dPPL={q_row['delta_ppl']:>+6.3f} | KL={q_row['kl_div']:.5f} | match={q_row['match_pct']:>5.1f}%"
        )

    # Save JSON summary
    summary = {
        "model_name": model_name,
        "device": worker.device,
        "dtype": str(torch_dtype),
        "kv_config": {
            "num_layers": kv_cfg.num_layers,
            "num_kv_heads": kv_cfg.num_kv_heads,
            "head_dim": kv_cfg.head_dim,
        },
        "crossover": crossover_rows,
        "quality_seq_len": q_len,
        "quality": quality_rows,
    }
    json_path = os.path.join(output_dir, "kaggle_gpu_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n>> Saved JSON results to {json_path}")

    # Plot Crossover Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    xs = [r["seq_len"] for r in crossover_rows]
    ax1.plot(xs, [r["cold_5g_ttfrt_ms"] for r in crossover_rows], "r--o", linewidth=2.2, label="GPU Cold Re-Prefill (5G)")
    ax1.plot(xs, [r["modes"]["fp16"]["ttfrt_5g_ms"] for r in crossover_rows], "b-s", linewidth=2.0, label="Stateful FP16 (5G)")
    ax1.plot(xs, [r["modes"]["int8_kivi"]["ttfrt_5g_ms"] for r in crossover_rows], "g-^", linewidth=2.2, label="Stateful KIVI-INT8 (5G)")
    ax1.plot(xs, [r["modes"]["int4_group"]["ttfrt_5g_ms"] for r in crossover_rows], "m-d", linewidth=2.0, label="Stateful INT4-Group (5G)")
    ax1.set_title(f"A. GPU Cold Re-Prefill vs. Stateful Migration (5G 50 Mbps)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Context Sequence Length (Tokens)")
    ax1.set_ylabel("TTFRT (ms)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8.5)

    q_plot = [r for r in quality_rows if r["mode"] != "raw"]
    for r, col in zip(q_plot, ["#2980b9", "#e74c3c", "#27ae60", "#8e44ad"]):
        ax2.scatter(r["payload_mb"], r["kl_div"], s=140, color=col, label=r["mode"])
        ax2.annotate(r["mode"], (r["payload_mb"], r["kl_div"]), textcoords="offset points", xytext=(6, 5), fontsize=9)
    ax2.set_title(f"B. Long-Context Size vs. KL Divergence (L={q_len})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Payload Size (MB)")
    ax2.set_ylabel("Mean Next-Token KL Divergence")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8.5)

    plt.suptitle(f"ContinuumKV Kaggle GPU Evaluation ({model_name} on {worker.device})", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "kaggle_gpu_crossover.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f">> Saved figure to {fig_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ContinuumKV GPU suite on Kaggle.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--decode-tokens", type=int, default=48)
    parser.add_argument("--quality-seq-len", type=int, default=1024)
    parser.add_argument("--output-dir", type=str, default="figures")
    args = parser.parse_args()
    run_kaggle_suite(
        model_name=args.model,
        dtype_arg=args.dtype,
        seq_lens=args.seq_lens,
        decode_tokens=args.decode_tokens,
        quality_seq_len=args.quality_seq_len,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
