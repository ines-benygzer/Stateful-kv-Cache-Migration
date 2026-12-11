# ContinuumKV: Budget-Constrained Stateful KV-Cache Handover for Edge-to-Cloud LLM Serving

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Edge-Cloud Continuum](https://img.shields.io/badge/Platform-Edge--to--Cloud-green.svg)]()

**ContinuumKV** is an experimental systems prototype and benchmark suite investigating **stateful session mobility for Large Language Model (LLM) inference** across the edge-to-cloud computing continuum.

Existing distributed LLM serving frameworks (e.g., *Splitwise*, *DistServe*, *Mooncake*) assume high-bandwidth, low-latency datacenter fabrics (RDMA/InfiniBand) and typically restrict state migration to prompt boundaries. In contrast, running LLMs on resource-constrained edge devices (such as 5G private edge nodes, robotics, or on-device NPUs) requires **dynamic workload mobility during active autoregressive generation** to handle:
1. **Local memory and thermal saturation** during long token sequences.
2. **Volatile infrastructure and power grid conditions** (e.g., fluctuating renewable energy, local carbon intensity spikes, and strict device energy caps).
3. **Variable network uplinks** (5G RAN / constrained WAN) that penalize raw tensor transfer.

ContinuumKV tackles the fundamental trade-off between **state migration downtime** and **cold prompt recomputation (re-prefill)** under strict, user-defined SLA time budgets ($T_{\text{budget}}$).

---

## Architecture Overview

ContinuumKV implements a continuum middleware prototype:

```mermaid
graph TD
    subgraph Infrastructure Telemetry
        Grid[Grid Carbon Signals / Trace] --> Controller
        EdgeTelemetry[Edge Power & Sequence State] --> Controller
    end

    subgraph Continuum Orchestrator
        Controller[Continuum Controller & Policy Engine]
    end

    subgraph Transition Engine
        Controller -->|Handover Decision + T_budget| Profiler[Link Profiler & Estimator]
        Profiler --> Compactor[Adaptive KV Serializer: Raw / FP16 / INT8]
        Compactor --> Transporter[Simulated Continuum Transporter]
    end

    subgraph Runtimes
        EdgeWorker[Edge Runtime: Token Generator] -->|Extract State| Compactor
        Transporter -->|Simulated 5G / WAN / DC Link| CloudWorker[Cloud Runtime: Resumed Decoding]
    end
```

### Core Components
- **Inference Worker Runtime (`core/worker.py`):** Autoregressive token generator (`InferenceWorker`) supporting dynamic extraction and injection of PyTorch `past_key_values` attention tensors (`raw`, `fp16`, `int8`, `int8_kivi`, `int4_group`) using an explicit `(cached_token_ids, past_key_values, pending_token_id)` state invariant without restarting sequence prefill.
- **Serializer & Quantizer (`core/serializer.py`):** `KVCacheSerializer` supports `raw`, `fp16`, per-tensor `int8`, KIVI-style asymmetric `int8_kivi` (per-channel Key / per-token Value), packed 4-bit `int4_group`, and optional `zlib` compression.
- **Two-Process TCP Transport (`core/transport.py`):** `CloudWorkerServer` and `EdgeHandoverClient` execute real multi-process stateful resume and `COLD_REPREFILL` handovers over TCP sockets with optional `NetworkProfile` bandwidth pacing.
- **Network Simulator (`core/network_sim.py`):** Continuum link emulation modeling transmission delay, RTT, and optional Gaussian jitter across 5G edge uplinks, constrained WANs, and datacenter interconnects.
- **Continuum Controller (`core/controller.py`):** Policy engine (`ContinuumController`) with jitter-safe SLA margins (`sla_confidence_z`), workload length priors (`decide_under_uncertainty`), and baselines (`AlwaysEdge`, `AlwaysCloudReprefill`, `SLABandwidthOnly`, `NaiveCarbon`).

---

## Grounding & Related Literature

This project bridges two previously separated domains:

1. **LLM KV-Cache Disaggregation & Compression:**
   - *Liu et al., "KV Cache Streaming for LLMs with CacheGen"*, **ACM SIGCOMM 2024**.
   - *Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting"*, **ISCA 2024**.
   - *Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving"*, **OSDI 2024**.
   - *Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving"*, **FAST 2025 / arXiv 2024**.
2. **Carbon-Aware & Edge-Cloud Continuum Systems:**
   - *Radovanović et al., "Carbon-Aware Computing for Datacenters"*, **IEEE Micro 2022**.
   - *Schulte et al., "Fog and Edge Computing: Principles and Paradigms"*, **Distributed Systems Literature**.

---

## Repository Structure

```text
├── README.md                              # Project documentation and architecture guide
├── requirements.txt                       # Dependencies (runs on Apple Silicon / CPU)
├── .gitignore                             # Model weight and cache filters
├── core/                                  # Core middleware implementation
│   ├── worker.py                          # Token generation loop + KV extraction & injection
│   ├── serializer.py                      # Raw / FP16 / INT8 / KIVI-INT8 / packed INT4 serialization
│   ├── transport.py                       # Two-process TCP CloudWorkerServer & EdgeHandoverClient
│   ├── network_sim.py                     # Continuum network emulator (5G WAN / bandwidth / jitter)
│   └── controller.py                      # Uncertainty-aware SLA & carbon controller + baselines
├── traces/                                # Trace datasets
│   ├── sample_carbon_trace.json           # Carbon intensity time-series trace
│   └── network_profiles.json              # Preset network continuum profiles
├── benchmarks/                            # Evaluation suite
│   ├── benchmark_serializer.py            # Payload size & latency across FP16 / INT8
│   ├── benchmark_quality.py               # PPL, KL divergence, & token match vs compression Pareto
│   ├── benchmark_policy_regret.py         # Multi-policy regret under output-length & RTT uncertainty
│   ├── benchmark_distributed_e2e.py       # Two-process TCP handover vs predicted TTFRT benchmark
│   ├── benchmark_network.py               # Link delay characterization & async transfer check
│   ├── benchmark_handover.py              # Stateful migration vs. local recomputation crossover
│   ├── benchmark_handover_jitter.py       # Crossover benchmark with simulated RTT jitter
│   └── benchmark_budget_sla.py            # SLA adherence & 24h carbon trace simulation
├── figures/                               # Evaluation plots and figures
├── test_controller.py                     # Unit tests for SLA, uncertainty, and baseline policies
├── test_quantization_units.py             # Fast unit tests for KIVI INT8, INT4, and zlib framing
├── test_transport_units.py                # Fast unit tests for TCP transport RPC lifecycle
├── test_serializer.py                     # Quantizer error bounds & FP16/INT8 continuation tests
├── test_handover.py                       # End-to-end deterministic handover verification
├── check_quantizer.py                     # Standalone quantizer range sanity check
├── run_demo.py                            # End-to-end interactive CLI demo
└── reproduce_benchmarks.py                # Unified benchmark runner
```

---

## Quickstart

### 1. Installation
Clone the repository and install the requirements (compatible with Apple Silicon M1/M2/M3 and standard x86):

```bash
git clone https://github.com/ines-benygzer/Stateful-kv-Cache-Migration.git
cd Stateful-kv-Cache-Migration
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Verification Tests
```bash
python test_controller.py
python test_serializer.py
python test_handover.py
```

### 3. Run the End-to-End Handover Demo
Simulates carbon- and SLA-aware migration decisions followed by real KV-cache extraction, quantized transfer, and resumed decoding:

```bash
python run_demo.py
```

### 4. Reproduce Benchmarks & Figures
Run the evaluation suite (use `--quick` for fewer crossover trials):

```bash
python reproduce_benchmarks.py
```
Generated plots are saved to `figures/`.

---

## Research Vision & Roadmap

This prototype represents preliminary research toward a **Grid-Aware Workload Mobility Middleware for the Computing Continuum**:
- [x] Proof-of-concept KV-cache extraction and exact-invariant resume runtime.
- [x] Adaptive FP16 / per-tensor INT8 KV-cache serialization integrated into worker handover.
- [ ] Per-channel / per-head INT8 and INT4 KV quantization + token pruning with perplexity evaluation.
- [ ] Real multi-process Edge/Cloud HTTP/gRPC transport (via FastAPI/Uvicorn) measuring live end-to-end TTFRT.
- [ ] Unknown remaining-length estimation and stochastic sampling / EOS-aware handover.
- [ ] Formal optimization model for multi-node continuum placement and encrypted state transport.
