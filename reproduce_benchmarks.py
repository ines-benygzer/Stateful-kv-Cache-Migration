"""Unified Entrypoint to Reproduce All ContinuumKV Benchmarks and Figures."""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from benchmarks import (
    benchmark_budget_sla,
    benchmark_handover,
    benchmark_handover_jitter,
    benchmark_network,
    benchmark_serializer,
)


def main() -> None:
    os.chdir(os.path.abspath(os.path.dirname(__file__)))
    parser = argparse.ArgumentParser(description="Reproduce ContinuumKV benchmarks and figures.")
    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Trials per sequence length for crossover benchmarks (default: 10)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: runs crossover benchmarks with 3 trials and skips jitter sweep",
    )
    parser.add_argument(
        "--skip-jitter",
        action="store_true",
        help="Skip the jittered crossover benchmark",
    )
    args = parser.parse_args()

    trials = 3 if args.quick else args.trials

    print("\n>>> [1/5] Running Network Link Characterization Benchmark...")
    benchmark_network.main()

    print("\n>>> [2/5] Running SLA Budget & Carbon Trade-off Benchmark...")
    old_argv = sys.argv
    try:
        sys.argv = ["benchmark_budget_sla.py"]
        benchmark_budget_sla.main()
    finally:
        sys.argv = old_argv

    print("\n>>> [3/5] Running Real-Cache Serialization & INT8 Benchmark...")
    benchmark_serializer.run_benchmark()

    print(f"\n>>> [4/5] Running Crossover Handover Benchmark (trials={trials})...")
    benchmark_handover.run_crossover_benchmark(
        num_trials=trials,
        output_path="figures/handover_vs_reprefill.png",
    )

    if not args.quick and not args.skip_jitter:
        print(f"\n>>> [5/5] Running Jittered Crossover Handover Benchmark (trials={trials})...")
        benchmark_handover_jitter.run_crossover_benchmark(
            num_trials=trials,
            output_path="figures/handover_vs_reprefill_jitter.png",
        )
    else:
        print("\n>>> [5/5] Skipping jittered crossover benchmark.")

    print("\nAll requested benchmarks completed. Figures written to figures/.")


if __name__ == "__main__":
    main()
