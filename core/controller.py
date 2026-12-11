"""ContinuumKV: Policy Engine, Uncertainty-Aware SLA Controller, and Baselines.

Formulates and evaluates the decision boundary for stateful LLM session mobility
across heterogeneous edge-to-cloud continuums under:
1. Jitter-aware SLA budgets: TTFRT(L, B, RTT + z * jitter, mode) <= SLA_budget_ms.
2. Net-carbon amortization: Carbon(Stay Local) - Carbon(Migrate) > threshold.
3. Unknown remaining output length: Expected-value decision making over workload priors.
"""

from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import json
import math
import os
import random

from core.network_sim import NetworkSimulator


@dataclass
class ModelKVConfig:
    """KV-cache geometry for a causal LM (defaults to Qwen2.5-0.5B-Instruct)."""
    num_layers: int = 24
    num_kv_heads: int = 2
    head_dim: int = 64
    fp16_metadata_bytes: int = 1200
    int8_metadata_bytes: int = 3200
    int4_metadata_bytes: int = 4200

    @classmethod
    def from_hf_config(cls, config: Any) -> "ModelKVConfig":
        """Extracts KV-cache geometry from a HuggingFace PretrainedConfig."""
        num_layers = int(getattr(config, "num_hidden_layers", 24))
        num_kv_heads = int(
            getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", 2))
        )
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            hidden_size = int(getattr(config, "hidden_size", 896))
            num_attn_heads = int(getattr(config, "num_attention_heads", 14))
            head_dim = hidden_size // num_attn_heads
        return cls(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=int(head_dim),
        )

    def bytes_per_token(self, mode: str) -> float:
        elements_per_token = self.num_layers * 2 * self.num_kv_heads * self.head_dim
        if mode == "fp16":
            return float(elements_per_token * 2)
        if mode in ("int8", "int8_kivi"):
            return float(elements_per_token * 1)
        if mode == "int4_group":
            # 0.5 bytes/element packed + 4 bytes (fp16 scale + min) per 32 elements = 0.625 bytes/elem
            return float(elements_per_token * 0.625)
        raise ValueError(f"Unsupported cache mode for byte estimation: {mode}")


@dataclass
class DeviceEnergyProfile:
    """Power and compute performance characteristics of a continuum compute node."""
    name: str
    active_power_w: float
    idle_power_w: float
    decode_ms_per_token: float
    prefill_ms_per_token: float
    description: str = ""


@dataclass
class WorkloadPrior:
    """Empirical output-length prior when ground-truth `remaining_tokens` is unknown."""
    name: str
    mean_remaining_tokens: float
    std_remaining_tokens: float
    description: str = ""


WORKLOAD_PRIORS: Dict[str, WorkloadPrior] = {
    "rag_short_qa": WorkloadPrior(
        name="rag_short_qa",
        mean_remaining_tokens=24.0,
        std_remaining_tokens=12.0,
        description="Long-context RAG / Document Q&A with brief answers",
    ),
    "interactive_chat": WorkloadPrior(
        name="interactive_chat",
        mean_remaining_tokens=85.0,
        std_remaining_tokens=45.0,
        description="General multi-turn conversational assistant",
    ),
    "code_generation": WorkloadPrior(
        name="code_generation",
        mean_remaining_tokens=220.0,
        std_remaining_tokens=90.0,
        description="Multi-function code synthesis",
    ),
    "reasoning_cot": WorkloadPrior(
        name="reasoning_cot",
        mean_remaining_tokens=340.0,
        std_remaining_tokens=130.0,
        description="Step-by-step chain-of-thought reasoning",
    ),
}


DEFAULT_DEVICE_PROFILES: Dict[str, DeviceEnergyProfile] = {
    "edge_m1": DeviceEnergyProfile(
        name="edge_m1",
        active_power_w=12.5,
        idle_power_w=1.8,
        decode_ms_per_token=80.0,
        prefill_ms_per_token=2.2,
        description="Apple Silicon M1 Edge Node (Local Device / Private Edge)",
    ),
    "cloud_server": DeviceEnergyProfile(
        name="cloud_server",
        active_power_w=160.0,
        idle_power_w=40.0,
        decode_ms_per_token=16.0,
        prefill_ms_per_token=0.18,
        description="Datacenter Server Accelerator (Cloud Hyperscaler)",
    ),
}

DEFAULT_NETWORK_ENERGY_J_PER_MB: Dict[str, float] = {
    "5g_edge_uplink": 0.145,
    "constrained_edge_wan": 0.280,
    "datacenter_interconnect": 0.006,
}


@dataclass
class CandidateAction:
    """Evaluation result for a specific candidate execution action."""
    action_name: str
    meets_sla: bool
    estimated_ttfrt_ms: float
    remaining_decode_ms: float
    total_remaining_latency_ms: float
    total_energy_joules: float
    total_carbon_mg: float
    net_carbon_savings_mg: float
    net_energy_savings_joules: float
    payload_mb: float
    rationale: str


class ContinuumController:
    """Joint SLA-Budget and Net-Carbon Aware Transition Controller."""

    def __init__(
        self,
        edge_profile: Optional[DeviceEnergyProfile] = None,
        cloud_profile: Optional[DeviceEnergyProfile] = None,
        network_sim: Optional[NetworkSimulator] = None,
        network_energy_model: Optional[Dict[str, float]] = None,
        model_kv_config: Optional[ModelKVConfig] = None,
    ):
        self.edge_device = edge_profile or DEFAULT_DEVICE_PROFILES["edge_m1"]
        self.cloud_device = cloud_profile or DEFAULT_DEVICE_PROFILES["cloud_server"]
        self.net_sim = network_sim or NetworkSimulator()
        self.net_energy_map = network_energy_model or dict(DEFAULT_NETWORK_ENERGY_J_PER_MB)
        self.model_kv_config = model_kv_config or ModelKVConfig()

    def estimate_cache_payload_bytes(self, seq_len: int, mode: str = "fp16") -> int:
        """Estimates serialized KV-cache payload size in bytes for the configured model geometry."""
        if mode == "fp16":
            return int(
                seq_len * self.model_kv_config.bytes_per_token("fp16")
                + self.model_kv_config.fp16_metadata_bytes
            )
        if mode == "int8":
            return int(
                seq_len * self.model_kv_config.bytes_per_token("int8")
                + self.model_kv_config.int8_metadata_bytes
            )
        if mode == "int8_kivi":
            # Extra per-channel/per-token float16 scales + int8 zero points (~3 bytes/scale)
            scale_bytes = (
                self.model_kv_config.num_layers
                * self.model_kv_config.num_kv_heads
                * (self.model_kv_config.head_dim + seq_len)
                * 3
            )
            return int(
                seq_len * self.model_kv_config.bytes_per_token("int8_kivi")
                + scale_bytes
                + self.model_kv_config.int8_metadata_bytes
            )
        if mode == "int4_group":
            return int(
                seq_len * self.model_kv_config.bytes_per_token("int4_group")
                + self.model_kv_config.int4_metadata_bytes
            )
        if mode == "prompt_text":
            return int(seq_len * 4 + 128)
        raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def estimate_ser_deser_ms(seq_len: int, mode: str) -> Tuple[float, float]:
        """Estimates serialization and deserialization time (ms)."""
        if mode == "fp16":
            return max(1.5, seq_len * 0.016), max(2.5, seq_len * 0.015)
        if mode == "int8":
            return max(3.0, seq_len * 0.018), max(3.5, seq_len * 0.016)
        if mode == "int8_kivi":
            return max(4.0, seq_len * 0.022), max(4.0, seq_len * 0.019)
        if mode == "int4_group":
            return max(5.0, seq_len * 0.028), max(4.5, seq_len * 0.024)
        return 0.5, 0.5

    @staticmethod
    def joules_to_carbon_mg(energy_joules: float, carbon_intensity_g_per_kwh: float) -> float:
        """Converts energy in Joules to carbon emissions in milligrams of CO2 (mgCO2)."""
        return (energy_joules * carbon_intensity_g_per_kwh) / 3600.0

    def _evaluate_stateful_migration(
        self,
        action_name: str,
        mode: str,
        label: str,
        current_seq_len: int,
        remaining_tokens: int,
        sla_budget_ms: float,
        network_profile_name: str,
        net_j_per_mb: float,
        edge_carbon_intensity: float,
        cloud_carbon_intensity: float,
        net_carbon_intensity: float,
        stay_energy_j: float,
        stay_carbon_mg: float,
        sla_confidence_z: float = 0.0,
        rtt_override_ms: Optional[float] = None,
    ) -> CandidateAction:
        """Shared evaluation path for stateful KV-cache migration modes."""
        profile = self.net_sim.get_profile(network_profile_name)
        payload_bytes = self.estimate_cache_payload_bytes(current_seq_len, mode=mode)
        payload_mb = payload_bytes / 1_000_000.0
        ser_ms, deser_ms = self.estimate_ser_deser_ms(current_seq_len, mode=mode)

        if rtt_override_ms is not None:
            trans_ms = rtt_override_ms + profile.calculate_transmission_delay_ms(payload_bytes)
        else:
            net_est = self.net_sim.estimate_latency(payload_bytes, profile_name=network_profile_name)
            trans_ms = net_est["total_latency_ms"]

        jitter_margin_ms = sla_confidence_z * profile.jitter_ms if sla_confidence_z > 0 else 0.0

        cloud_1st_step_ms = self.cloud_device.decode_ms_per_token if remaining_tokens > 0 else 0.0
        cloud_rem_decode_ms = max(0, remaining_tokens - 1) * self.cloud_device.decode_ms_per_token
        cloud_decode_ms = cloud_1st_step_ms + cloud_rem_decode_ms

        ttfrt = ser_ms + trans_ms + deser_ms + cloud_1st_step_ms
        sla_check_ttfrt = ttfrt + jitter_margin_ms
        meets_sla = sla_check_ttfrt <= sla_budget_ms
        total_latency = ttfrt + cloud_rem_decode_ms

        ser_energy_j = (ser_ms / 1000.0) * self.edge_device.active_power_w
        deser_energy_j = (deser_ms / 1000.0) * self.cloud_device.active_power_w
        net_energy_j = payload_mb * net_j_per_mb
        cloud_decode_energy_j = (cloud_decode_ms / 1000.0) * self.cloud_device.active_power_w

        total_energy = ser_energy_j + deser_energy_j + net_energy_j + cloud_decode_energy_j
        carbon_mg = (
            self.joules_to_carbon_mg(ser_energy_j, edge_carbon_intensity)
            + self.joules_to_carbon_mg(net_energy_j, net_carbon_intensity)
            + self.joules_to_carbon_mg(deser_energy_j + cloud_decode_energy_j, cloud_carbon_intensity)
        )

        return CandidateAction(
            action_name=action_name,
            meets_sla=meets_sla,
            estimated_ttfrt_ms=ttfrt,
            remaining_decode_ms=cloud_decode_ms,
            total_remaining_latency_ms=total_latency,
            total_energy_joules=total_energy,
            total_carbon_mg=carbon_mg,
            net_carbon_savings_mg=stay_carbon_mg - carbon_mg,
            net_energy_savings_joules=stay_energy_j - total_energy,
            payload_mb=payload_mb,
            rationale=(
                f"{label} ({payload_mb:.2f} MB). TTFRT: {ttfrt:.1f}ms "
                f"({'Meets' if meets_sla else 'Exceeds'} SLA {sla_budget_ms:.0f}ms)."
            ),
        )

    def evaluate_all_actions(
        self,
        current_seq_len: int,
        remaining_tokens: int,
        sla_budget_ms: float,
        network_profile_name: str,
        edge_carbon_intensity: float,
        cloud_carbon_intensity: float,
        sla_confidence_z: float = 0.0,
        include_advanced_modes: bool = False,
        rtt_override_ms: Optional[float] = None,
    ) -> Dict[str, CandidateAction]:
        """Evaluates all candidate actions for given sequence length and environment."""
        profile = self.net_sim.get_profile(network_profile_name)
        net_j_per_mb = self.net_energy_map.get(network_profile_name, 0.15)
        net_carbon_intensity = (edge_carbon_intensity + cloud_carbon_intensity) / 2.0
        actions: Dict[str, CandidateAction] = {}

        # 1. STAY_LOCAL
        stay_decode_ms = max(0, remaining_tokens) * self.edge_device.decode_ms_per_token
        stay_energy_j = (stay_decode_ms / 1000.0) * self.edge_device.active_power_w
        stay_carbon_mg = self.joules_to_carbon_mg(stay_energy_j, edge_carbon_intensity)

        actions["STAY_LOCAL"] = CandidateAction(
            action_name="STAY_LOCAL",
            meets_sla=True,
            estimated_ttfrt_ms=0.0,
            remaining_decode_ms=stay_decode_ms,
            total_remaining_latency_ms=stay_decode_ms,
            total_energy_joules=stay_energy_j,
            total_carbon_mg=stay_carbon_mg,
            net_carbon_savings_mg=0.0,
            net_energy_savings_joules=0.0,
            payload_mb=0.0,
            rationale="Remain on edge device. Zero handover downtime.",
        )

        # 2+. Stateful Migrations
        stateful_specs = [
            ("MIGRATE_INT8", "int8", "Stateful INT8 migration"),
            ("MIGRATE_FP16", "fp16", "Stateful FP16 migration"),
        ]
        if include_advanced_modes:
            stateful_specs.extend([
                ("MIGRATE_INT8_KIVI", "int8_kivi", "Stateful KIVI-INT8 migration"),
                ("MIGRATE_INT4", "int4_group", "Stateful INT4-Group migration"),
            ])

        for action_name, mode, label in stateful_specs:
            actions[action_name] = self._evaluate_stateful_migration(
                action_name=action_name,
                mode=mode,
                label=label,
                current_seq_len=current_seq_len,
                remaining_tokens=remaining_tokens,
                sla_budget_ms=sla_budget_ms,
                network_profile_name=network_profile_name,
                net_j_per_mb=net_j_per_mb,
                edge_carbon_intensity=edge_carbon_intensity,
                cloud_carbon_intensity=cloud_carbon_intensity,
                net_carbon_intensity=net_carbon_intensity,
                stay_energy_j=stay_energy_j,
                stay_carbon_mg=stay_carbon_mg,
                sla_confidence_z=sla_confidence_z,
                rtt_override_ms=rtt_override_ms,
            )

        # 4. COLD_REPREFILL
        prompt_bytes = self.estimate_cache_payload_bytes(current_seq_len, mode="prompt_text")
        prompt_mb = prompt_bytes / 1_000_000.0
        if rtt_override_ms is not None:
            prompt_trans_ms = rtt_override_ms + profile.calculate_transmission_delay_ms(prompt_bytes)
        else:
            prompt_trans_ms = self.net_sim.estimate_latency(
                prompt_bytes, profile_name=network_profile_name
            )["total_latency_ms"]

        jitter_margin_ms = sla_confidence_z * profile.jitter_ms if sla_confidence_z > 0 else 0.0
        cloud_prefill_ms = current_seq_len * self.cloud_device.prefill_ms_per_token
        cloud_1st_step_ms = self.cloud_device.decode_ms_per_token if remaining_tokens > 0 else 0.0
        cloud_rem_decode_ms = max(0, remaining_tokens - 1) * self.cloud_device.decode_ms_per_token
        cloud_decode_ms = cloud_1st_step_ms + cloud_rem_decode_ms

        cold_ttfrt = prompt_trans_ms + cloud_prefill_ms + cloud_1st_step_ms
        cold_meets_sla = (cold_ttfrt + jitter_margin_ms) <= sla_budget_ms
        cold_total_latency = cold_ttfrt + cloud_rem_decode_ms

        cold_net_energy_j = prompt_mb * net_j_per_mb
        cold_compute_energy_j = ((cloud_prefill_ms + cloud_decode_ms) / 1000.0) * self.cloud_device.active_power_w
        cold_total_energy = cold_net_energy_j + cold_compute_energy_j
        cold_carbon_mg = (
            self.joules_to_carbon_mg(cold_net_energy_j, net_carbon_intensity)
            + self.joules_to_carbon_mg(cold_compute_energy_j, cloud_carbon_intensity)
        )

        actions["COLD_REPREFILL"] = CandidateAction(
            action_name="COLD_REPREFILL",
            meets_sla=cold_meets_sla,
            estimated_ttfrt_ms=cold_ttfrt,
            remaining_decode_ms=cloud_decode_ms,
            total_remaining_latency_ms=cold_total_latency,
            total_energy_joules=cold_total_energy,
            total_carbon_mg=cold_carbon_mg,
            net_carbon_savings_mg=stay_carbon_mg - cold_carbon_mg,
            net_energy_savings_joules=stay_energy_j - cold_total_energy,
            payload_mb=prompt_mb,
            rationale=(
                f"Cold prompt recomputation on cloud. TTFRT: {cold_ttfrt:.1f}ms "
                f"({'Meets' if cold_meets_sla else 'Exceeds'} SLA {sla_budget_ms:.0f}ms)."
            ),
        )

        return actions

    def decide(
        self,
        current_seq_len: int,
        remaining_tokens: int,
        sla_budget_ms: float,
        network_profile_name: str,
        edge_carbon_intensity: float,
        cloud_carbon_intensity: float,
        carbon_savings_threshold_mg: float = 0.5,
        sla_confidence_z: float = 0.0,
        include_advanced_modes: bool = False,
    ) -> CandidateAction:
        """Determines the optimal action balancing SLA time budget and net carbon emissions."""
        actions = self.evaluate_all_actions(
            current_seq_len=current_seq_len,
            remaining_tokens=remaining_tokens,
            sla_budget_ms=sla_budget_ms,
            network_profile_name=network_profile_name,
            edge_carbon_intensity=edge_carbon_intensity,
            cloud_carbon_intensity=cloud_carbon_intensity,
            sla_confidence_z=sla_confidence_z,
            include_advanced_modes=include_advanced_modes,
        )

        feasible_actions = {name: act for name, act in actions.items() if act.meets_sla}
        migration_candidates = [
            act for name, act in feasible_actions.items() if name != "STAY_LOCAL"
        ]

        if not migration_candidates:
            selected = actions["STAY_LOCAL"]
            selected.rationale = (
                f"MIGRATION REJECTED: All migration candidates exceed SLA budget ({sla_budget_ms:.0f} ms). "
                f"Remaining locally on edge to preserve user responsiveness."
            )
            return selected

        best_mig = max(migration_candidates, key=lambda a: a.net_carbon_savings_mg)

        if best_mig.net_carbon_savings_mg < carbon_savings_threshold_mg:
            selected = actions["STAY_LOCAL"]
            selected.rationale = (
                f"MIGRATION REJECTED: Net-carbon negative or marginal ({best_mig.net_carbon_savings_mg:.2f} mgCO2 saved vs "
                f"threshold {carbon_savings_threshold_mg:.2f} mgCO2). Transmission overhead outweighs compute savings."
            )
            return selected

        best_mig.rationale = (
            f"MIGRATION APPROVED ({best_mig.action_name}): Satisfies SLA budget ({best_mig.estimated_ttfrt_ms:.1f}ms <= {sla_budget_ms:.0f}ms) "
            f"and achieves {best_mig.net_carbon_savings_mg:.1f} mgCO2 net savings ({best_mig.net_energy_savings_joules:.1f} J saved)."
        )
        return best_mig

    def decide_under_uncertainty(
        self,
        current_seq_len: int,
        workload_prior: WorkloadPrior,
        sla_budget_ms: float,
        network_profile_name: str,
        edge_carbon_intensity: float,
        cloud_carbon_intensity: float,
        sla_confidence_z: float = 1.645,
        carbon_savings_threshold_mg: float = 0.5,
        include_advanced_modes: bool = True,
        num_samples: int = 32,
        seed: int = 42,
    ) -> CandidateAction:
        """Expected-value policy when true `remaining_tokens` is unknown.

        Integrates net-carbon savings across samples from the workload's remaining-token
        distribution while enforcing a jitter-safe SLA margin (`sla_confidence_z`).
        """
        rng = random.Random(seed)
        sampled_lengths = [
            max(1, int(round(rng.gauss(workload_prior.mean_remaining_tokens, workload_prior.std_remaining_tokens))))
            for _ in range(num_samples)
        ]

        expected_savings: Dict[str, float] = {}
        last_actions: Dict[str, CandidateAction] = {}
        sla_ok: Dict[str, bool] = {}

        for rem in sampled_lengths:
            acts = self.evaluate_all_actions(
                current_seq_len=current_seq_len,
                remaining_tokens=rem,
                sla_budget_ms=sla_budget_ms,
                network_profile_name=network_profile_name,
                edge_carbon_intensity=edge_carbon_intensity,
                cloud_carbon_intensity=cloud_carbon_intensity,
                sla_confidence_z=sla_confidence_z,
                include_advanced_modes=include_advanced_modes,
            )
            for name, act in acts.items():
                expected_savings[name] = expected_savings.get(name, 0.0) + act.net_carbon_savings_mg / num_samples
                sla_ok[name] = act.meets_sla
                last_actions[name] = act

        candidates = [
            name for name in expected_savings if name != "STAY_LOCAL" and sla_ok.get(name, False)
        ]
        if not candidates:
            chosen = last_actions["STAY_LOCAL"]
            chosen.rationale = f"UNCERTAIN-POLICY REJECTED: No SLA-safe migration (z={sla_confidence_z:.2f})."
            return chosen

        best_name = max(candidates, key=lambda n: expected_savings[n])
        best_exp_savings = expected_savings[best_name]
        if best_exp_savings < carbon_savings_threshold_mg:
            chosen = last_actions["STAY_LOCAL"]
            chosen.rationale = (
                f"UNCERTAIN-POLICY REJECTED: Expected carbon savings {best_exp_savings:.2f} mgCO2 "
                f"< threshold {carbon_savings_threshold_mg:.2f} mgCO2."
            )
            return chosen

        chosen = last_actions[best_name]
        chosen.rationale = (
            f"UNCERTAIN-POLICY APPROVED ({best_name}): E[CO2 saved]={best_exp_savings:.2f} mg "
            f"for prior '{workload_prior.name}'."
        )
        return chosen


class AlwaysEdgeController:
    """Baseline: execute every session completely on the local edge device."""

    def __init__(self, continuum_controller: ContinuumController):
        self.cc = continuum_controller

    def decide(self, current_seq_len: int, remaining_tokens: int, sla_budget_ms: float,
               network_profile_name: str, edge_carbon_intensity: float, cloud_carbon_intensity: float) -> CandidateAction:
        return self.cc.evaluate_all_actions(
            current_seq_len, remaining_tokens, sla_budget_ms,
            network_profile_name, edge_carbon_intensity, cloud_carbon_intensity,
        )["STAY_LOCAL"]


class AlwaysCloudReprefillController:
    """Baseline: stateless cloud offloading via cold prompt re-prefill."""

    def __init__(self, continuum_controller: ContinuumController):
        self.cc = continuum_controller

    def decide(self, current_seq_len: int, remaining_tokens: int, sla_budget_ms: float,
               network_profile_name: str, edge_carbon_intensity: float, cloud_carbon_intensity: float) -> CandidateAction:
        return self.cc.evaluate_all_actions(
            current_seq_len, remaining_tokens, sla_budget_ms,
            network_profile_name, edge_carbon_intensity, cloud_carbon_intensity,
        )["COLD_REPREFILL"]


class SLABandwidthOnlyController:
    """Baseline: migrate via fastest SLA-feasible remote action, ignoring carbon/energy."""

    def __init__(self, continuum_controller: ContinuumController, include_advanced_modes: bool = True):
        self.cc = continuum_controller
        self.include_advanced_modes = include_advanced_modes

    def decide(self, current_seq_len: int, remaining_tokens: int, sla_budget_ms: float,
               network_profile_name: str, edge_carbon_intensity: float, cloud_carbon_intensity: float) -> CandidateAction:
        acts = self.cc.evaluate_all_actions(
            current_seq_len, remaining_tokens, sla_budget_ms,
            network_profile_name, edge_carbon_intensity, cloud_carbon_intensity,
            include_advanced_modes=self.include_advanced_modes,
        )
        remote = [a for k, a in acts.items() if k != "STAY_LOCAL" and a.meets_sla]
        if not remote:
            return acts["STAY_LOCAL"]
        return min(remote, key=lambda a: a.total_remaining_latency_ms)


class NaiveCarbonController:
    """Baseline naive controller that migrates whenever cloud is greener, ignoring SLA & network."""

    def __init__(self, continuum_controller: ContinuumController):
        self.cc = continuum_controller

    def decide(
        self,
        current_seq_len: int,
        remaining_tokens: int,
        sla_budget_ms: float,
        network_profile_name: str,
        edge_carbon_intensity: float,
        cloud_carbon_intensity: float,
    ) -> CandidateAction:
        """Blindly migrates (using raw FP16) if cloud_carbon < edge_carbon, ignoring SLA."""
        actions = self.cc.evaluate_all_actions(
            current_seq_len=current_seq_len,
            remaining_tokens=remaining_tokens,
            sla_budget_ms=sla_budget_ms,
            network_profile_name=network_profile_name,
            edge_carbon_intensity=edge_carbon_intensity,
            cloud_carbon_intensity=cloud_carbon_intensity,
        )

        if cloud_carbon_intensity < edge_carbon_intensity:
            chosen = actions["MIGRATE_FP16"]
            chosen.rationale = (
                f"NAIVE MIGRATION: Cloud carbon ({cloud_carbon_intensity:.1f}) is cleaner than edge ({edge_carbon_intensity:.1f}). "
                f"Triggered raw FP16 migration unconditionally."
            )
            return chosen
        return actions["STAY_LOCAL"]


def load_carbon_trace(trace_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Loads dynamic carbon intensity trace data."""
    if not trace_path:
        trace_path = os.path.join(
            os.path.dirname(__file__), "..", "traces", "sample_carbon_trace.json"
        )
    with open(trace_path, "r") as f:
        return json.load(f)
