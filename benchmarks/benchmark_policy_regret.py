"""Policy & Regret Evaluation Under Unknown Output Length and Network Jitter.

Compares 6 scheduling policies across a realistic 24-hour mixed-workload simulation
where BOTH the true remaining output length and the realized network RTT are stochastic:
1. AlwaysEdge: Execute everything locally.
2. AlwaysCloudReprefill: Stateless cold re-prefill on cloud.
3. SLABandwidthOnly: Fastest SLA-feasible remote migration (ignores carbon).
4. NaiveCarbon: Unconditional FP16 migration whenever cloud is cleaner.
5. ContinuumUncertain: Length-prior expected-carbon policy with jitter-safe SLA (z=1.645).
6. ClairvoyantOracle: Upper bound knowing exact realized remaining tokens and RTT.

Generates `figures/policy_regret_comparison.png`.
"""

import argparse
import os
import random
import sys
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.controller import (
    AlwaysCloudReprefillController,
    AlwaysEdgeController,
    ContinuumController,
    NaiveCarbonController,
    SLABandwidthOnlyController,
    WORKLOAD_PRIORS,
    load_carbon_trace,
)
from core.network_sim import NetworkSimulator

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _realize_action(
    cc: ContinuumController,
    action_name: str,
    seq_len: int,
    true_remaining: int,
    sla_budget_ms: float,
    profile_name: str,
    edge_carbon: float,
    cloud_carbon: float,
    realized_rtt_ms: float,
) -> Dict[str, Any]:
    """Evaluates the chosen action under the TRUE realized remaining tokens & RTT."""
    realized_acts = cc.evaluate_all_actions(
        current_seq_len=seq_len,
        remaining_tokens=true_remaining,
        sla_budget_ms=sla_budget_ms,
        network_profile_name=profile_name,
        edge_carbon_intensity=edge_carbon,
        cloud_carbon_intensity=cloud_carbon,
        include_advanced_modes=True,
        rtt_override_ms=realized_rtt_ms,
    )
    act = realized_acts[action_name]
    return {
        "action_name": action_name,
        "realized_ttfrt_ms": act.estimated_ttfrt_ms,
        "meets_sla": act.estimated_ttfrt_ms <= sla_budget_ms,
        "carbon_mg": act.total_carbon_mg,
        "net_savings_mg": act.net_carbon_savings_mg,
        "best_oracle_savings_mg": max(
            [a.net_carbon_savings_mg for a in realized_acts.values() if a.estimated_ttfrt_ms <= sla_budget_ms],
            default=0.0,
        ),
    }


def run_policy_regret_simulation(
    num_sessions: int = 120,
    network_profile: str = "5g_edge_uplink",
    sla_budget_ms: float = 650.0,
    seed: int = 2026,
    output_path: str = "figures/policy_regret_comparison.png",
) -> Dict[str, Dict[str, float]]:
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    net_sim = NetworkSimulator()
    profile = net_sim.get_profile(network_profile)
    cc = ContinuumController(network_sim=net_sim)
    trace = load_carbon_trace()
    cloud_carbon = 85.0

    baselines = {
        "AlwaysEdge": AlwaysEdgeController(cc),
        "AlwaysColdReprefill": AlwaysCloudReprefillController(cc),
        "SLABandwidthOnly": SLABandwidthOnlyController(cc, include_advanced_modes=True),
        "NaiveCarbon": NaiveCarbonController(cc),
    }

    workload_specs = [
        ("rag_short_qa", [1024, 1536, 2048]),
        ("interactive_chat", [256, 512, 1024]),
        ("code_generation", [512, 1024]),
        ("reasoning_cot", [256, 512]),
    ]

    policy_names = list(baselines.keys()) + ["ContinuumUncertain", "ClairvoyantOracle"]
    stats: Dict[str, Dict[str, float]] = {
        name: {
            "total_carbon_mg": 0.0,
            "net_savings_mg": 0.0,
            "sla_violations": 0.0,
            "regret_mg": 0.0,
            "migrations": 0.0,
            "bad_migrations": 0.0,
        }
        for name in policy_names
    }

    for i in range(num_sessions):
        tick = trace[i % len(trace)]
        edge_carbon = float(tick["carbon_intensity_gco2_kwh"])
        wl_name, seq_choices = workload_specs[i % len(workload_specs)]
        prior = WORKLOAD_PRIORS[wl_name]
        seq_len = rng.choice(seq_choices)

        true_remaining = max(2, int(round(rng.gauss(prior.mean_remaining_tokens, prior.std_remaining_tokens))))
        jitter = rng.gauss(0.0, profile.jitter_ms) if profile.jitter_ms > 0 else 0.0
        realized_rtt_ms = max(0.5, profile.rtt_ms + jitter)

        # Decisions WITHOUT knowing true_remaining or realized_rtt_ms (except Oracle)
        chosen_actions: Dict[str, str] = {}
        for b_name, ctrl in baselines.items():
            # Baselines that inspect remaining_tokens only get prior mean (realistic non-clairvoyance)
            dec = ctrl.decide(
                current_seq_len=seq_len,
                remaining_tokens=int(round(prior.mean_remaining_tokens)),
                sla_budget_ms=sla_budget_ms,
                network_profile_name=network_profile,
                edge_carbon_intensity=edge_carbon,
                cloud_carbon_intensity=cloud_carbon,
            )
            chosen_actions[b_name] = dec.action_name

        uncertain_dec = cc.decide_under_uncertainty(
            current_seq_len=seq_len,
            workload_prior=prior,
            sla_budget_ms=sla_budget_ms,
            network_profile_name=network_profile,
            edge_carbon_intensity=edge_carbon,
            cloud_carbon_intensity=cloud_carbon,
            sla_confidence_z=1.645,
            include_advanced_modes=True,
            seed=seed + i,
        )
        chosen_actions["ContinuumUncertain"] = uncertain_dec.action_name

        # Oracle knows exact realized RTT & true_remaining
        oracle_acts = cc.evaluate_all_actions(
            current_seq_len=seq_len,
            remaining_tokens=true_remaining,
            sla_budget_ms=sla_budget_ms,
            network_profile_name=network_profile,
            edge_carbon_intensity=edge_carbon,
            cloud_carbon_intensity=cloud_carbon,
            include_advanced_modes=True,
            rtt_override_ms=realized_rtt_ms,
        )
        oracle_feasible = [a for a in oracle_acts.values() if a.meets_sla]
        oracle_best = max(oracle_feasible, key=lambda a: a.net_carbon_savings_mg)
        chosen_actions["ClairvoyantOracle"] = oracle_best.action_name

        # Evaluate realized outcomes
        for p_name, act_name in chosen_actions.items():
            outcome = _realize_action(
                cc, act_name, seq_len, true_remaining, sla_budget_ms,
                network_profile, edge_carbon, cloud_carbon, realized_rtt_ms,
            )
            s = stats[p_name]
            s["total_carbon_mg"] += outcome["carbon_mg"]
            s["net_savings_mg"] += outcome["net_savings_mg"]
            if not outcome["meets_sla"]:
                s["sla_violations"] += 1
            s["regret_mg"] += max(0.0, outcome["best_oracle_savings_mg"] - outcome["net_savings_mg"])
            if act_name != "STAY_LOCAL":
                s["migrations"] += 1
                if outcome["net_savings_mg"] < 0:
                    s["bad_migrations"] += 1

    print("=" * 115)
    print(f"POLICY & REGRET EVALUATION ({num_sessions} sessions, {network_profile}, SLA={sla_budget_ms:.0f}ms, jitter=ON)")
    print("=" * 115)
    print(
        f"{'Policy':<22} | {'SLA Adherence':<14} | {'Net CO2 Saved':<15} | "
        f"{'Oracle Regret':<14} | {'Migrations':<11} | {'Net-Neg Mig':<11}"
    )
    print("-" * 115)
    for name in policy_names:
        s = stats[name]
        s["sla_adherence_pct"] = (1.0 - s["sla_violations"] / num_sessions) * 100.0
        bad_pct = (s["bad_migrations"] / s["migrations"] * 100.0) if s["migrations"] > 0 else 0.0
        print(
            f"{name:<22} | {s['sla_adherence_pct']:>11.1f}%  | {s['net_savings_mg']:>+11.1f} mg | "
            f"{s['regret_mg']:>11.1f} mg | {int(s['migrations']):>11d} | {bad_pct:>9.1f}%"
        )
    print("=" * 115)

    if not os.path.isabs(output_path):
        output_path = os.path.join(REPO_ROOT, output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=300)
    x = np.arange(len(policy_names))
    sla_rates = [stats[n]["sla_adherence_pct"] for n in policy_names]
    net_savings = [stats[n]["net_savings_mg"] for n in policy_names]
    regrets = [stats[n]["regret_mg"] for n in policy_names]

    bar_colors = ["#7f8c8d", "#95a5a6", "#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    ax1.bar(x, sla_rates, color=bar_colors, alpha=0.9)
    ax1.axhline(95.0, color="black", linestyle="--", linewidth=1.2, label="95% Target")
    ax1.set_title("A. Realized SLA Compliance Under Jitter", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(policy_names, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("SLA Compliance (%)", fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9)

    w = 0.36
    ax2.bar(x - w / 2, net_savings, width=w, color="#27ae60", alpha=0.88, label="Net CO2 Saved vs Edge (mg)")
    ax2.bar(x + w / 2, regrets, width=w, color="#c0392b", alpha=0.80, label="Carbon Regret vs Oracle (mg)")
    ax2.axhline(0.0, color="black", linewidth=1.0)
    ax2.set_title("B. Net Carbon Savings vs. Oracle Regret", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(policy_names, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("mg CO2", fontsize=10)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.suptitle(
        f"ContinuumKV Policy Evaluation Under Output-Length & RTT Uncertainty ({network_profile}, SLA={sla_budget_ms:.0f}ms)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f">> Saved policy regret figure to {output_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate scheduling policies under uncertainty.")
    parser.add_argument("--sessions", type=int, default=120)
    parser.add_argument("--network", type=str, default="5g_edge_uplink")
    parser.add_argument("--sla-ms", type=float, default=650.0)
    parser.add_argument("--output", type=str, default="figures/policy_regret_comparison.png")
    args = parser.parse_args()
    run_policy_regret_simulation(
        num_sessions=args.sessions,
        network_profile=args.network,
        sla_budget_ms=args.sla_ms,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
