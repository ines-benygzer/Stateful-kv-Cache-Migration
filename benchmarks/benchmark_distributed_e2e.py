"""Distributed Two-Process TCP Handover Benchmark.

Spawns a real `CloudWorkerServer` OS subprocess (`python -m core.transport`),
connects from an `EdgeHandoverClient` over TCP sockets, and measures actual
end-to-end wall-clock TTFRT across:
- `COLD_REPREFILL` (real prompt re-prefill on cloud process)
- `fp16`, `int8`, `int8_kivi`, `int4_group` (stateful KV-cache handover)

Compares `ContinuumController` predicted TTFRT vs. real measured TCP TTFRT.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.controller import ContinuumController, ModelKVConfig
from core.network_sim import NetworkSimulator
from core.transport import EdgeHandoverClient
from core.worker import InferenceWorker

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_distributed_benchmark(
    seq_len: int = 256,
    gen_tokens: int = 8,
    network_profile_name: str = "5g_edge_uplink",
) -> List[Dict[str, float]]:
    net_sim = NetworkSimulator()
    profile = net_sim.get_profile(network_profile_name)

    with tempfile.TemporaryDirectory() as tmpdir:
        ready_file = os.path.join(tmpdir, "server.port")
        cmd = [
            sys.executable,
            "-m",
            "core.transport",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--ready-file",
            ready_file,
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        try:
            # Wait up to 60s for server subprocess to load model and bind port
            deadline = time.perf_counter() + 60.0
            while not os.path.exists(ready_file):
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"CloudWorkerServer exited early:\n{out}")
                if time.perf_counter() > deadline:
                    raise TimeoutError("Timed out waiting for CloudWorkerServer to start")
                time.sleep(0.2)

            with open(ready_file, "r") as f:
                port = int(f.read().strip())

            client = EdgeHandoverClient(host="127.0.0.1", port=port)
            pong = client.ping()
            print(f"Connected to CloudWorkerServer subprocess on port {port} ({pong})")

            edge_worker = InferenceWorker(worker_id="EdgeClient")
            edge_worker.load_model()
            kv_cfg = ModelKVConfig.from_hf_config(edge_worker.model.config)
            controller = ContinuumController(network_sim=net_sim, model_kv_config=kv_cfg)

            base_prompt = (
                "The edge-to-cloud computing continuum requires balancing latency, bandwidth, "
                "energy consumption, and numerical fidelity during live KV-cache handover. "
            )
            tokens = edge_worker.tokenizer.encode(base_prompt, add_special_tokens=False)
            mult = (seq_len // max(1, len(tokens))) + 2
            prompt_ids = edge_worker.tokenizer.encode(
                base_prompt * mult, return_tensors="pt"
            )[:, :seq_len]

            # Warmup edge worker and cloud server at target sequence length
            w_cached, w_kv, w_pend, _ = edge_worker.prefill_ids(prompt_ids)
            w_pay, w_met = edge_worker.export_state(
                w_cached, w_kv, w_pend, mode="fp16", return_metrics=True
            )
            _ = client.handover_stateful(w_pay, export_ms=w_met["total_serialization_time_ms"], max_new_tokens=2)
            _ = client.handover_cold_reprefill(prompt_ids, max_new_tokens=2)

            # Edge prefill on full sequence
            cached_ids, past_kv, pending_tok, edge_prefill_ms = edge_worker.prefill_ids(prompt_ids)
            print(f"\nEdge prefill ({seq_len} tokens): {edge_prefill_ms:.2f} ms")

            pred_actions = controller.evaluate_all_actions(
                current_seq_len=seq_len,
                remaining_tokens=gen_tokens,
                sla_budget_ms=1000.0,
                network_profile_name=network_profile_name,
                edge_carbon_intensity=400.0,
                cloud_carbon_intensity=85.0,
                include_advanced_modes=True,
            )

            rows: List[Dict[str, float]] = []

            # 1. Measure real COLD_REPREFILL over TCP
            cold_resp = client.handover_cold_reprefill(
                cached_ids,
                max_new_tokens=gen_tokens,
                network_profile=profile,
            )
            cold_pred = pred_actions["COLD_REPREFILL"].estimated_ttfrt_ms
            rows.append({
                "mode": "COLD_REPREFILL",
                "payload_kb": cold_resp["payload_bytes"] / 1000.0,
                "predicted_ttfrt_ms": cold_pred,
                "measured_ttfrt_ms": cold_resp["measured_ttfrt_ms"],
                "wire_ms": cold_resp["wire_ms"],
                "server_prep_ms": cold_resp["prefill_ms"],
                "first_tok_ms": cold_resp["first_token_ms"],
            })

            # 2. Measure stateful handovers
            action_map = {
                "fp16": "MIGRATE_FP16",
                "int8": "MIGRATE_INT8",
                "int8_kivi": "MIGRATE_INT8_KIVI",
                "int4_group": "MIGRATE_INT4",
            }
            for mode, act_key in action_map.items():
                payload, ser_metrics = edge_worker.export_state(
                    cached_token_ids=cached_ids,
                    past_key_values=past_kv,
                    pending_token_id=pending_tok,
                    mode=mode,
                    return_metrics=True,
                )
                resp = client.handover_stateful(
                    payload=payload,
                    export_ms=ser_metrics["total_serialization_time_ms"],
                    max_new_tokens=gen_tokens,
                    network_profile=profile,
                )
                rows.append({
                    "mode": mode,
                    "payload_kb": resp["payload_bytes"] / 1000.0,
                    "predicted_ttfrt_ms": pred_actions[act_key].estimated_ttfrt_ms,
                    "measured_ttfrt_ms": resp["measured_ttfrt_ms"],
                    "wire_ms": resp["wire_ms"],
                    "server_prep_ms": resp["import_ms"],
                    "first_tok_ms": resp["first_token_ms"],
                })

            print("\n" + "=" * 118)
            print(f"TWO-PROCESS TCP HANDOVER BENCHMARK (seq_len={seq_len}, profile={network_profile_name})")
            print("=" * 118)
            print(
                f"{'Mode':<15} | {'Payload':<11} | {'Pred TTFRT':<11} | {'Meas TTFRT':<11} | "
                f"{'Pred Err':<10} | {'Wire ms':<9} | {'Import/Pre':<11} | {'1st Tok':<9}"
            )
            print("-" * 118)
            for r in rows:
                err_ms = r["measured_ttfrt_ms"] - r["predicted_ttfrt_ms"]
                print(
                    f"{r['mode']:<15} | {r['payload_kb']:>7.1f} KB | {r['predicted_ttfrt_ms']:>8.1f} ms | "
                    f"{r['measured_ttfrt_ms']:>8.1f} ms | {err_ms:>+7.1f} ms | {r['wire_ms']:>6.1f} ms | "
                    f"{r['server_prep_ms']:>8.1f} ms | {r['first_tok_ms']:>6.1f} ms"
                )
            print("=" * 118)

            client.shutdown()
            return rows
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-process TCP handover benchmark.")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--gen-tokens", type=int, default=8)
    parser.add_argument("--network", type=str, default="5g_edge_uplink")
    args = parser.parse_args()
    run_distributed_benchmark(
        seq_len=args.seq_len,
        gen_tokens=args.gen_tokens,
        network_profile_name=args.network,
    )


if __name__ == "__main__":
    main()
