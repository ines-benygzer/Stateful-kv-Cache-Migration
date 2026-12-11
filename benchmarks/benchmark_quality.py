"""Quality vs. Compression Pareto Benchmark for ContinuumKV.

Evaluates real model output fidelity after mid-sequence KV-cache quantization across
multiple prompt domains and context lengths:
- `raw`: Unquantized reference baseline.
- `fp16`: Half-precision float cast.
- `int8`: Per-tensor affine INT8 (baseline).
- `int8_kivi`: Per-channel Key / per-token Value asymmetric INT8.
- `int4_group`: Group-wise packed 4-bit quantization (group_size=32).

Metrics per mode:
1. Payload size (MB) & compression ratio vs. FP16.
2. Serialization + deserialization latency (ms).
3. Teacher-forced continuation Perplexity (PPL) and Delta-PPL vs. `raw`.
4. Mean next-token KL divergence D_KL(P_raw || P_mode) across continuation tokens.
5. Free-run greedy token match rate (%) over 24 generated tokens.

Generates `figures/pareto_quality_compression.png`.
"""

import argparse
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.serializer import KVCacheSerializer, extract_cpu_kv_layers, build_kv_cache
from core.worker import InferenceWorker


DOMAIN_TEXTS: Dict[str, str] = {
    "systems_prose": (
        "Distributed large language model serving across heterogeneous edge-to-cloud continuums "
        "requires reconciling strict user latency budgets with energy and bandwidth constraints. "
        "When an edge device runs autoregressive decoding, the key-value attention cache grows "
        "linearly with context length. Migrating this state over a wireless uplink avoids cold "
        "prompt recomputation at the cloud, but naive full-precision transfers can saturate "
        "constrained links and violate interactive service-level objectives. "
    ),
    "python_code": (
        "def binary_search_crossover(values, target):\n"
        "    left, right = 0, len(values) - 1\n"
        "    best_idx = -1\n"
        "    while left <= right:\n"
        "        mid = (left + right) // 2\n"
        "        if values[mid] >= target:\n"
        "            best_idx = mid\n"
        "            right = mid - 1\n"
        "        else:\n"
        "            left = mid + 1\n"
        "    return best_idx\n\n"
        "def compute_moving_average(series, window=4):\n"
        "    prefix = [0.0]\n"
        "    for x in series:\n"
        "        prefix.append(prefix[-1] + x)\n"
        "    return [(prefix[i + window] - prefix[i]) / window for i in range(len(series) - window + 1)]\n"
    ),
    "math_reasoning": (
        "Problem: A datacenter server consumes 160 watts while decoding at 62.5 tokens per second, "
        "and an edge SoC consumes 12.5 watts at 12.5 tokens per second. If the edge grid emits "
        "412 grams of CO2 per kilowatt-hour and the cloud grid emits 85 grams per kilowatt-hour, "
        "how many tokens must remain in the sequence to amortize transferring 6 megabytes over a "
        "5G uplink? Step 1: Compute energy per token on edge: 12.5 W * 0.08 s = 1.0 Joule. "
        "Step 2: Compute energy per token on cloud: 160 W * 0.016 s = 2.56 Joules. "
    ),
    "technical_qa": (
        "Question: Why do key tensors in transformer attention caches behave differently from value "
        "tensors under quantization? Answer: Empirical studies show that key projections exhibit "
        "persistent outlier magnitudes concentrated along specific feature channels across all tokens, "
        "whereas value projections vary more strongly per token across channels. Consequently, "
        "quantizing keys per-channel and values per-token reduces quantization noise substantially "
        "compared to global per-tensor scaling, preserving attention score distributions.\n"
    ),
}


def build_prefix_and_continuation(
    tokenizer: Any,
    text: str,
    prefix_len: int,
    cont_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    needed = prefix_len + cont_len
    mult = (needed // max(1, len(tokens))) + 2
    seq = (tokens * mult)[:needed]
    prefix_ids = torch.tensor([seq[:prefix_len]], dtype=torch.long)
    cont_ids = torch.tensor([seq[prefix_len:needed]], dtype=torch.long)
    return prefix_ids, cont_ids


def evaluate_teacher_forced(
    model: Any,
    kv_cache: Any,
    cont_ids: torch.Tensor,
    device: str,
) -> Tuple[float, torch.Tensor]:
    """Runs teacher-forced forward pass on `cont_ids` given prefix `kv_cache`."""
    cont_ids = cont_ids.to(device)
    with torch.no_grad():
        outputs = model(input_ids=cont_ids, past_key_values=kv_cache, use_cache=False)
    # logits[:, :-1, :] predict cont_ids[:, 1:]
    logits = outputs.logits[:, :-1, :].to(torch.float32)
    targets = cont_ids[:, 1:]
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean")
    ppl = math.exp(float(nll.item()))
    log_probs = F.log_softmax(logits, dim=-1)
    return ppl, log_probs.detach().cpu()


def clone_kv_cache(kv_cache: Any, device: str) -> Any:
    cpu_kv = extract_cpu_kv_layers(kv_cache)
    return build_kv_cache([(k.clone().to(device), v.clone().to(device)) for k, v in cpu_kv])


def evaluate_greedy_match(
    worker: InferenceWorker,
    prefix_ids: torch.Tensor,
    prefix_kv: Any,
    first_token: torch.Tensor,
    ref_tokens: List[int],
    gen_steps: int,
) -> float:
    res = worker.generate(
        cached_token_ids=prefix_ids.clone().to(worker.device),
        past_key_values=clone_kv_cache(prefix_kv, worker.device),
        pending_token_id=first_token.clone().to(worker.device),
        max_new_tokens=gen_steps,
    )
    matches = sum(1 for a, b in zip(ref_tokens, res["generated_token_ids"]) if a == b)
    return (matches / len(ref_tokens)) * 100.0 if ref_tokens else 100.0


def run_quality_benchmark(
    seq_len: int = 256,
    cont_len: int = 48,
    gen_steps: int = 24,
    output_path: str = "figures/pareto_quality_compression.png",
) -> List[Dict[str, Any]]:
    import matplotlib.pyplot as plt

    modes = ["raw", "fp16", "int8", "int8_kivi", "int4_group"]
    worker = InferenceWorker(worker_id="QualityBench")
    worker.load_model()

    per_mode_records: Dict[str, List[Dict[str, float]]] = {m: [] for m in modes}

    print("=" * 110)
    print(f"CONTINUUM-KV: QUALITY vs. COMPRESSION PARETO BENCHMARK (prefix={seq_len}, cont={cont_len})")
    print("=" * 110)

    for domain, text in DOMAIN_TEXTS.items():
        prefix_ids, cont_ids = build_prefix_and_continuation(
            worker.tokenizer, text, prefix_len=seq_len, cont_len=cont_len
        )
        prefix_ids_dev = prefix_ids.to(worker.device)

        with torch.no_grad():
            prefill_out = worker.model(input_ids=prefix_ids_dev, use_cache=True)
            first_token = torch.argmax(prefill_out.logits[:, -1, :], dim=-1, keepdim=True)

        # Reference continuation (raw)
        ref_ppl, ref_log_probs = evaluate_teacher_forced(
            worker.model, clone_kv_cache(prefill_out.past_key_values, worker.device), cont_ids, worker.device
        )
        ref_gen = worker.generate(
            cached_token_ids=prefix_ids_dev.clone(),
            past_key_values=clone_kv_cache(prefill_out.past_key_values, worker.device),
            pending_token_id=first_token.clone(),
            max_new_tokens=gen_steps,
        )
        ref_tokens = ref_gen["generated_token_ids"]

        for mode in modes:
            payload, ser_metrics = KVCacheSerializer.serialize_cache(
                prefill_out.past_key_values, mode=mode, compute_error_metrics=True
            )
            restored_kv, deser_stats = KVCacheSerializer.deserialize_cache(
                payload, target_device=worker.device
            )

            # Evaluate teacher-forced PPL & KL divergence
            ppl, log_probs = evaluate_teacher_forced(
                worker.model, clone_kv_cache(restored_kv, worker.device), cont_ids, worker.device
            )
            # D_KL(P_ref || P_mode) = sum P_ref * (log P_ref - log P_mode)
            kl_div = float(
                F.kl_div(log_probs, ref_log_probs, log_target=True, reduction="batchmean").item()
                / max(1, log_probs.shape[1])
            )
            match_pct = evaluate_greedy_match(
                worker, prefix_ids_dev, restored_kv, first_token, ref_tokens, gen_steps
            )

            per_mode_records[mode].append({
                "payload_mb": ser_metrics["payload_mb"],
                "ser_ms": ser_metrics["serialization_time_ms"],
                "deser_ms": deser_stats["deserialization_time_ms"],
                "max_err": ser_metrics["max_abs_error"],
                "mean_err": ser_metrics["mean_abs_error"],
                "ppl": ppl,
                "delta_ppl": ppl - ref_ppl,
                "kl_div": max(0.0, kl_div),
                "match_pct": match_pct,
            })

        print(f"  Completed domain '{domain}' (ref PPL={ref_ppl:.2f})")

    summary: List[Dict[str, Any]] = []
    fp16_mb = float(np.mean([r["payload_mb"] for r in per_mode_records["fp16"]]))

    print("\n" + "=" * 120)
    print(
        f"{'Mode':<12} | {'Size (MB)':<10} | {'vs FP16':<8} | {'Ser+Deser':<11} | "
        f"{'Mean Err':<10} | {'PPL':<8} | {'Delta PPL':<10} | {'Mean KL':<10} | {'Match %':<8}"
    )
    print("-" * 120)
    for mode in modes:
        recs = per_mode_records[mode]
        row = {
            "mode": mode,
            "payload_mb": float(np.mean([r["payload_mb"] for r in recs])),
            "ser_deser_ms": float(np.mean([r["ser_ms"] + r["deser_ms"] for r in recs])),
            "mean_err": float(np.mean([r["mean_err"] for r in recs])),
            "ppl": float(np.mean([r["ppl"] for r in recs])),
            "delta_ppl": float(np.mean([r["delta_ppl"] for r in recs])),
            "kl_div": float(np.mean([r["kl_div"] for r in recs])),
            "match_pct": float(np.mean([r["match_pct"] for r in recs])),
        }
        row["ratio_vs_fp16"] = fp16_mb / row["payload_mb"]
        summary.append(row)
        print(
            f"{row['mode']:<12} | {row['payload_mb']:>7.3f} MB | {row['ratio_vs_fp16']:>6.2f}x | "
            f"{row['ser_deser_ms']:>8.2f} ms | {row['mean_err']:>10.5f} | {row['ppl']:>8.2f} | "
            f"{row['delta_ppl']:>+9.3f} | {row['kl_div']:>10.5f} | {row['match_pct']:>6.1f}%"
        )
    print("=" * 120)

    if not os.path.isabs(output_path):
        output_path = os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            output_path,
        )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    plot_rows = [r for r in summary if r["mode"] != "raw"]
    labels = [r["mode"] for r in plot_rows]
    sizes = [r["payload_mb"] for r in plot_rows]
    kls = [r["kl_div"] for r in plot_rows]
    matches = [r["match_pct"] for r in plot_rows]
    latencies = [r["ser_deser_ms"] for r in plot_rows]

    colors = ["#2980b9", "#e74c3c", "#27ae60", "#8e44ad"]
    for i, lbl in enumerate(labels):
        ax1.scatter(sizes[i], kls[i], s=140, color=colors[i], label=lbl, zorder=3)
        ax1.annotate(lbl, (sizes[i], kls[i]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax1.set_title("A. Size vs. Next-Token KL Divergence (Lower-Left is Better)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Serialized KV-Cache Size (MB)", fontsize=10)
    ax1.set_ylabel("Mean KL Divergence vs. Raw FP32", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9)

    x = np.arange(len(labels))
    ax2_twin = ax2.twinx()
    bars = ax2.bar(x - 0.18, matches, width=0.35, color="#2ecc71", alpha=0.85, label="Greedy Match (%)")
    bars2 = ax2_twin.bar(x + 0.18, latencies, width=0.35, color="#34495e", alpha=0.80, label="Ser+Deser (ms)")
    ax2.set_title("B. Generation Fidelity vs. Serialization Overhead", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("Greedy Token Match (%)", fontsize=10, color="#27ae60")
    ax2.set_ylim(0, 110)
    ax2_twin.set_ylabel("Ser + Deser Latency (ms)", fontsize=10, color="#34495e")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    lines = [bars, bars2]
    ax2.legend(lines, ["Greedy Match (%)", "Ser+Deser (ms)"], loc="lower right", fontsize=9)

    plt.suptitle(
        f"ContinuumKV: Compression vs. Quality Pareto Characterization (seq_len={seq_len}, 4 domains)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f">> Saved Pareto quality figure to {output_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KV-cache quality vs compression benchmark.")
    parser.add_argument("--seq-len", type=int, default=256, help="Prefix sequence length")
    parser.add_argument("--cont-len", type=int, default=48, help="Continuation tokens for PPL/KL")
    parser.add_argument("--gen-steps", type=int, default=24, help="Free-run greedy match steps")
    parser.add_argument("--output", type=str, default="figures/pareto_quality_compression.png")
    args = parser.parse_args()
    run_quality_benchmark(
        seq_len=args.seq_len,
        cont_len=args.cont_len,
        gen_steps=args.gen_steps,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
