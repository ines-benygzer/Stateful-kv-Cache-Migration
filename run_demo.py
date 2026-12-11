"""End-to-End ContinuumKV Interactive Handover Demo.

Demonstrates:
1. Carbon- and SLA-budgeted policy evaluation via `ContinuumController`.
2. Edge worker prefill and initial autoregressive generation.
3. Quantized/serialized KV-cache export (`raw`, `fp16`, or `int8`) via `InferenceWorker`.
4. Simulated continuum link transfer via `NetworkSimulator`.
5. Cloud worker state import and seamless resumed decoding without re-prefill,
   verified against an uninterrupted baseline.
"""

import argparse
import asyncio
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.controller import ContinuumController, ModelKVConfig, load_carbon_trace
from core.network_sim import NetworkSimulator
from core.worker import InferenceWorker


def resolve_transfer_mode(requested_mode: str, action_name: str) -> str:
    """Maps controller decision or explicit CLI choice to a serializer mode."""
    if requested_mode != "auto":
        return requested_mode
    if action_name == "MIGRATE_INT8":
        return "int8"
    if action_name == "MIGRATE_FP16":
        return "fp16"
    return "int8"


def run_demo(args: argparse.Namespace) -> None:
    print("=" * 85)
    print("CONTINUUM-KV: END-TO-END STATEFUL KV-CACHE HANDOVER DEMO")
    print("=" * 85)

    # 1. Load model and initialize continuum components
    edge_worker = InferenceWorker(worker_id="EdgeNode-M1")
    edge_worker.load_model()

    kv_cfg = ModelKVConfig.from_hf_config(edge_worker.model.config)
    net_sim = NetworkSimulator()
    controller = ContinuumController(network_sim=net_sim, model_kv_config=kv_cfg)

    trace = load_carbon_trace()
    peak_tick = max(trace, key=lambda t: t["carbon_intensity_gco2_kwh"])
    edge_carbon = args.edge_carbon if args.edge_carbon is not None else float(peak_tick["carbon_intensity_gco2_kwh"])

    # 2. Run uninterrupted baseline for verification
    total_tokens = args.edge_tokens + args.cloud_tokens
    print(f"\n[1/5] Running uninterrupted baseline ({total_tokens} tokens)...")
    baseline_res = edge_worker.generate(prompt=args.prompt, max_new_tokens=total_tokens)
    baseline_tokens = baseline_res["generated_token_ids"]

    # 3. Phase 1: Edge prefill + partial decode
    print(f"\n[2/5] Edge worker generating {args.edge_tokens} tokens before handover check...")
    edge_res = edge_worker.generate(prompt=args.prompt, max_new_tokens=args.edge_tokens)
    current_seq_len = int(edge_res["cached_token_ids"].shape[1])

    # 4. Evaluate policy decision at handover point
    print(
        f"\n[3/5] Evaluating ContinuumController "
        f"(seq_len={current_seq_len}, remaining={args.cloud_tokens}, "
        f"network={args.network}, SLA={args.sla_ms:.0f}ms, "
        f"edge_CO2={edge_carbon:.1f}, cloud_CO2={args.cloud_carbon:.1f})..."
    )
    all_actions = controller.evaluate_all_actions(
        current_seq_len=current_seq_len,
        remaining_tokens=args.cloud_tokens,
        sla_budget_ms=args.sla_ms,
        network_profile_name=args.network,
        edge_carbon_intensity=edge_carbon,
        cloud_carbon_intensity=args.cloud_carbon,
    )
    for name, act in all_actions.items():
        sla_tag = "SLA OK" if act.meets_sla else "SLA FAIL"
        print(
            f"  - {name:<14} | TTFRT={act.estimated_ttfrt_ms:>7.1f} ms ({sla_tag:<8}) "
            f"| Net CO2={act.net_carbon_savings_mg:>+6.2f} mg | Payload={act.payload_mb:.3f} MB"
        )

    decision = controller.decide(
        current_seq_len=current_seq_len,
        remaining_tokens=args.cloud_tokens,
        sla_budget_ms=args.sla_ms,
        network_profile_name=args.network,
        edge_carbon_intensity=edge_carbon,
        cloud_carbon_intensity=args.cloud_carbon,
    )
    print(f"  >> Controller Decision: {decision.action_name} -> {decision.rationale}")

    transfer_mode = resolve_transfer_mode(args.mode, decision.action_name)
    if decision.action_name == "STAY_LOCAL" and args.mode == "auto":
        print("  >> Demonstrating forced INT8 handover anyway for end-to-end verification.")

    # 5. Export state, simulate network transfer, and resume on cloud worker
    print(f"\n[4/5] Exporting KV state in '{transfer_mode}' mode & simulating '{args.network}' transfer...")
    payload, ser_metrics = edge_worker.export_state(
        cached_token_ids=edge_res["cached_token_ids"],
        past_key_values=edge_res["past_key_values"],
        pending_token_id=edge_res["pending_token_id"],
        generated_token_ids=edge_res["generated_token_ids"],
        mode=transfer_mode,
        compute_error_metrics=(transfer_mode != "raw"),
        return_metrics=True,
    )

    if args.no_sleep:
        net_metrics = net_sim.estimate_latency(payload, profile_name=args.network)
    else:
        _, net_metrics = asyncio.run(net_sim.transfer_async(payload, profile_name=args.network))

    print(
        f"  Network transfer: {net_metrics['payload_mb']:.3f} MB over {args.network} "
        f"-> {net_metrics['total_latency_ms']:.2f} ms"
    )

    print(f"\n[5/5] Cloud worker importing state and generating remaining {args.cloud_tokens} tokens...")
    # Free edge model weights before loading cloud worker to avoid MPS memory pressure on 8GB Macs
    del edge_worker
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    cloud_worker = InferenceWorker(worker_id="CloudNode")
    cloud_worker.load_model()
    c_tokens, c_kv, c_pending, _, import_ms = cloud_worker.import_state(payload)

    cloud_res = cloud_worker.generate(
        cached_token_ids=c_tokens,
        past_key_values=c_kv,
        pending_token_id=c_pending,
        max_new_tokens=args.cloud_tokens,
    )

    combined_tokens = edge_res["generated_token_ids"] + cloud_res["generated_token_ids"]
    matches = sum(1 for a, b in zip(baseline_tokens, combined_tokens) if a == b)
    match_pct = (matches / len(baseline_tokens)) * 100.0 if baseline_tokens else 100.0
    measured_ttfrt = (
        ser_metrics["total_serialization_time_ms"]
        + net_metrics["total_latency_ms"]
        + import_ms
        + (cloud_res["step_latencies_ms"][0] if cloud_res["step_latencies_ms"] else 0.0)
    )

    print("\n" + "=" * 85)
    print("HANDOVER SUMMARY")
    print("=" * 85)
    print(f"Transfer Mode:           {transfer_mode}")
    print(f"Payload Size:            {ser_metrics['total_state_mb']:.4f} MB ({ser_metrics['total_state_bytes']} bytes)")
    print(f"Max / Mean Quant Error:  {ser_metrics['max_abs_error']:.6f} / {ser_metrics['mean_abs_error']:.6f}")
    print(f"Measured TTFRT (w/ sim): {measured_ttfrt:.2f} ms")
    print(f"Token Match vs Baseline: {matches}/{len(baseline_tokens)} ({match_pct:.1f}%)")
    print(f"Resumed Output:\n\"{cloud_res['full_text']}\"")
    print("=" * 85)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ContinuumKV End-to-End Stateful Handover Demo")
    parser.add_argument(
        "--prompt",
        type=str,
        default="The edge-to-cloud computing continuum presents unique challenges for distributed AI workloads, such as",
    )
    parser.add_argument("--edge-tokens", type=int, default=12, help="Tokens generated on edge before handover")
    parser.add_argument("--cloud-tokens", type=int, default=20, help="Remaining tokens generated on cloud")
    parser.add_argument("--sla-ms", type=float, default=1200.0, help="SLA TTFRT budget in milliseconds")
    parser.add_argument("--network", type=str, default="5g_edge_uplink", help="Network profile name")
    parser.add_argument("--edge-carbon", type=float, default=None, help="Edge carbon intensity (gCO2/kWh)")
    parser.add_argument("--cloud-carbon", type=float, default=85.0, help="Cloud carbon intensity (gCO2/kWh)")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "raw", "fp16", "int8"],
        default="auto",
        help="KV state transfer mode",
    )
    parser.add_argument("--no-sleep", action="store_true", help="Estimate network latency without sleeping")
    return parser.parse_args()


if __name__ == "__main__":
    run_demo(parse_args())
