# ElasticQ: SLA- and Crosstalk-Adaptive Spatial Scheduler for Multi-User Quantum Processors

[![Python 3.10+](https://shields.io)](https://python.org)
[![Qiskit 2.x](https://shields.io)](https://ibm.com)


**ElasticQ** is a discrete-event quantum cloud scheduler and spatial resource allocator calibrated against IBM's 127-qubit `FakeSherbrooke` hardware profile and Qiskit `AerSimulator` noise models. It replaces the rigid, fixed-buffer spatial isolation used in existing quantum hypervisors with **runtime-adaptive buffer sizing (0-hop to 2-hop)**, **bidirectional SLA admission control**, and **bounded-window backfilling**.

---

**TL,DR** ElasticQ is a scheduler which helps to better utilise the space on quantum chips using various present day operating system principles and also taking references from the HyperQ paper(mentioned later). My qvm(quantum virtual machine) uses dynamic hop buffer walls which helps efficiently use space when the cloud traffic is very high(comes in bursts) . It also uses various scheduling algorithms (mentioned in detail below) which help reduce P95 wait times drastically(approx ~75%) , and my bidirectional SLA(service level agreement- basically if A is already using a part of the chip and B wants to use it to, I check both directions from A to B and from B to A if there is any violation which can reduce the accuracy of other tenant) and this logic effectively reduced SLA Violations to 0.0%. HRRN aging prevents a task from waiting too long and I use bounded lookahead to prevent scanning all jobs(which increases overhead by a lot). To understand the fine details read further.

## 1. Background: From Qubits to Multi-User Quantum Clouds

### Qubits, Heavy-Hex Topologies, and Hardware Noise
Unlike classical bits that hold deterministic `0` or `1` states, a **qubit** stores fragile quantum superpositions that degrade rapidly due to hardware noise:
* **Heavy-Hex Coupling Graph $G = (V, E)$:** On IBM's 127-qubit Eagle architecture (`FakeSherbrooke`), qubits are arranged in a sparse hexagonal lattice where each vertex connects to only 2 or 3 physical neighbors. Two-qubit entangling gates—IBM's native **Echoed Cross-Resonance (`ECR`)** gates—can only execute directly between adjacent vertices $(u, v) \in E$.
* **`SWAP` Routing Overhead:** When a quantum circuit requires an interaction between non-adjacent qubits, the compiler (`qiskit.transpile`) inserts `SWAP` gates (each decomposing into 3 native `ECR` gates), increasing circuit depth, execution duration ($\approx 533\text{ ns}$ per `ECR` gate), and cumulative gate error.
* **Cross-Resonance Microwave Crosstalk:** Most near-term workloads (such as QAOA, VQE, and GHZ state preparation) require only 4 to 12 qubits. Running one circuit at a time leaves over 93% of a 127-qubit processor idle. However, co-locating independent users onto the same chip introduces **crosstalk**: microwave control pulses driving an `ECR` gate on Tenant A's coupler leak onto adjacent couplers, corrupting Tenant B's quantum state and lowering **Hellinger Fidelity** (output accuracy relative to an ideal noiseless execution).

### The Baseline: HyperQ (OSDI '25) and Its Bottlenecks
To share superconducting QPUs safely across multiple cloud tenants, recent virtualization systems—most notably **[HyperQ: Quantum Virtual Machines for Multi-Tenant Cloud Quantum Computing (USENIX OSDI '25)]([https://columbia.edu](https://www.usenix.org/system/files/osdi25-tao.pdf))**, slice the physical processor into isolated **Quantum Virtual Machines (`qVMs`)** surrounded by a **static 1-hop buffer ring** of unused physical qubits.

While fixed 1-hop buffer walls reduce neighbor crosstalk, they introduce three major bottlenecks under changing cloud workloads:
1. **Qubits get stranded During Traffic Bursts:** Locking a 1-qubit boundary around every active tenant(user) leaves ~30–35% of the chip idle as dead buffer space even when jobs are backing up in the cloud queue, increasing **P95 tail latency**.
2. **Blindness to Circuit Sensitivity:** A shallow 4-qubit `QAOA` circuit ($\approx 0.5\%$ fidelity drop per active neighbor link) and a deep 12-qubit `GHZ` circuit ($\approx 4.3\%$ drop per link) have vastly different noise tolerances, yet static policies enforce the exact same isolation boundary for both.
3. **Lack of Per-Job SLA Admission Control:** Placing circuits onto regions without checking local coupler error rates or neighbor interference causes frequent violations of user-specified **Service Level Agreements (`SLAs`)**—the minimum Hellinger fidelity required for a job's output to be valid.

---

## 2. How ElasticQ Works: System Architecture & Algorithms

ElasticQ models multi-tenant quantum scheduling as a **hardware-calibrated graph partitioning and QoS admission-control problem**, combining Qiskit 2.x circuit profiling with a `SimPy` discrete-event cloud orchestrator.

### Step 1: Offline Hardware & Crosstalk Profiling
1. **Calibration Graph Extraction:** Extracts per-qubit $T_1/T_2$ coherence times, readout error rates, and native `ECR` coupler error rates from IBM's `FakeSherbrooke` target.
2. **Adjacency Set Precomputation ($O(1)$ Lookups):** Precomputes 1-hop (`hop1[v]`) and 2-hop (`hop2[v]`) neighborhood hash sets and sorts vertices by ascending mean coupler error (`sorted_nodes`), cutting runtime spatial collision checks from $O(V + E)$ graph traversals to $O(1)$ set operations. This saves a lot of time as we dont need to check everytime.
3. **Empirical Sensitivity Profiling:** Compiles a mixed suite of 4Q–12Q circuits (`GHZ`, `QAOA`, `VQE`, `Quantum Volume`) at `optimization_level=3` and runs noisy `AerSimulator` simulations both in isolation and with injected boundary depolarizing channels to measure deterministic runtimes and per-link crosstalk sensitivity ($\Delta F_{\text{xtalk}}$).

### Step 2: Queue Prioritization & Bounded-Window Backfilling
* **HRRN Aging:** Queued jobs are ordered using **Highest Response Ratio Next (HRRN)** priority, $\text{Priority}(j) = (W_j + D_j) / D_j$, preventing wider 10Q–12Q jobs from starving behind smaller 4Q arrivals. *This is similar to the system our present day operating systems use.*
* **Bounded Lookahead (`Q[0..15]`):** Rather than scanning the entire backlog on every event ($O(N_{\text{queue}}^2)$ overhead) or suffering from Head-of-Line (HoL) blocking on fragmented heavy-hex lattices, the scheduler scans a bounded window of the top 16 prioritized jobs, allowing smaller jobs to backfill fragmented gaps around waiting wide circuits.

### Step 3: Regime-Aware Elastic Buffer Sizing
Depending on real-time queue depth $|Q|$, ElasticQ dynamically adjusts spatial isolation:
* **Calm Regime ($|Q| \le 2$):** Maximizes output accuracy by assigning **2-hop isolation walls** to fragile circuits ($\Delta F_{\text{xtalk}} > 2.5\%$) and **1-hop isolation walls** to standard circuits.
* **Congested Regime ($|Q| > 2$):** Reclaims stranded buffer qubits by attempting **0-hop co-location** directly adjacent to active tenants across low-crosstalk couplers, falling back to **1-hop isolation** if accuracy constraints fail (with a $150\ \mu\text{s}$ starvation escape hatch).
* In short, basically it just adjusts the amount of buffer qubits according to the density of incoming requests which makes this system regime-aware. This is different from HyperQ as in that, the buffer was fixed irrespective of the request density.

### Step 4: Best-First Subgraph Growth & Bidirectional SLA Admission Control
1. **Best-First Subgraph Expansion:** `find_placement()` seeds from the lowest-error unblocked qubit and greedily expands along minimum-error edges (`sorted_neighbors`) while enforcing symmetric buffer isolation.
2. **Bidirectional QoS Check (`check_bidirectional_sla`):** Before committing a placement $R$, ElasticQ constructs the hypothetical occupied set $O_{\text{hyp}} = O \cup R$ and predicts Hellinger fidelity using regional error scaling and boundary crosstalk counts:

```math
\(\hat{F}(j, R, O_{\text{hyp}}) = \text{clip}\left(1 - (1 - F_{\text{base}}(j))\frac{\bar{\epsilon}_{R}}{\bar{\epsilon}_{\text{chip}}} - \left(L_{1\text{-hop}}\Delta F_{\text{xtalk}}(j) + 0.10 \cdot L_{2\text{-hop}}\Delta F_{\text{xtalk}}(j)\right),\ 0.0,\ 1.0\right) \%\%\)MAGIT_PARSER_PROTECT%%```

   It then verifies **two-way SLA compliance**:
   * **Forward Check:** $\hat{F}(j, R, O_{\text{hyp}}) \ge \text{SLA}_j$ for the incoming job $j$.
   * **Reverse Neighbor Check:** Using an $O(1)$ reverse-ownership map (`qubit_owner`), every active neighbor tenant $t$ within 2 hops of $R$ is re-evaluated under $O_{\text{hyp}}$ to guarantee $\hat{F}(t, R_t, O_{\text{hyp}}) \ge \text{SLA}_t$.


 ---

## 3. Experimental Benchmarks (127-Qubit IBM `FakeSherbrooke`)  Experimental results: 

We evaluated **500-job Poisson arrival traces** across mixed 4Q–12Q workloads (`GHZ_4Q/8Q/12Q`, `QAOA_4Q/6Q/10Q`, `VQE_8Q`, `QV_6Q`) under arrival rates $\lambda \in \{0.5, 1.0, 1.5, 2.0\}\text{ jobs/}\mu\text{s}$, comparing four policies:
1. **`fifo_isolated`**: Standard single-tenant sequential execution.
2. **`hyperq_static`**: Static 1-hop buffer wall isolation (OSDI '25 baseline).
3. **`elasticq_unidir`** *(Ablation)*: Dynamic buffer sizing with one-way (incoming-only) SLA checks.
4. **`elasticq_full`** *(Ours)*: Dynamic buffer sizing + Bidirectional SLA admission + Bounded HRRN dispatch.

![ElasticQ Benchmark Results](elasticq_research_plots.png)

### Quantitative Results Summary

| Arrival Rate ($\lambda$) | Scheduling Policy | P95 Wait Time ($\mu\text{s}$) | Active QPU Utilization | Mean Hellinger Fidelity | Fidelity SLA Violations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **0.5 jobs/ $\mu\text{s}$** | Single-Tenant FIFO | 9969.1 | 6.7% | 98.05% | 0.0% |
| **0.5 jobs/ $\mu\text{s}$** | HyperQ-Static (1-hop) | 102.5 | 68.5% | 90.70% | 14.8% |
| **0.5 jobs/ $\mu\text{s}$** | **ElasticQ-Full (Ours)** | **25.2** | **72.6%** | **94.84%** | **0.0%** |
| **1.0 jobs/ $\mu\text{s}$** | Single-Tenant FIFO | 10321.3 | 6.7% | 98.05% | 0.0% |
| **1.0 jobs/ $\mu\text{s}$** | HyperQ-Static (1-hop) | 533.3 | 72.6% | 88.70% | 14.8% |
| **1.0 jobs/ $\mu\text{s}$** | ElasticQ-Unidirectional | 410.7 | 81.6% | 93.60% | 0.2% |
| **1.0 jobs/ $\mu\text{s}$** | **ElasticQ-Full (Ours)** | **400.2** | **81.9%** | **93.62%** | **0.0%** |
| **1.5 jobs/ $\mu\text{s}$** | Single-Tenant FIFO | 10438.8 | 6.7% | 98.05% | 0.0% |
| **1.5 jobs/ $\mu\text{s}$** | HyperQ-Static (1-hop) | 742.9 | 67.2% | 90.74% | 10.8% |
| **1.5 jobs/ $\mu\text{s}$** | **ElasticQ-Full (Ours)** | **578.4** | **80.6%** | **93.89%** | **0.0%** |
| **2.0 jobs/ $\mu\text{s}$** | Single-Tenant FIFO | 10497.5 | 6.7% | 98.05% | 0.0% |
| **2.0 jobs/ $\mu\text{s}$** | HyperQ-Static (1-hop) | 831.6 | 66.1% | 92.05% | 10.0% |
| **2.0 jobs/ $\mu\text{s}$** | ElasticQ-Unidirectional | 655.1 | 79.8% | 93.63% | 0.2% |
| **2.0 jobs/ $\mu\text{s}$** | **ElasticQ-Full (Ours)** | **633.0** | **81.0%** | **93.49%** | **0.0%** |

### Key Engineering Takeaways
* **Zero SLA Violations (`0.0%`):** Unlike static isolation (`10.0%–14.8%` violations) and unidirectional checks (`0.2%` residual neighbor violations), bidirectional admission control guarantees every admitted tenant meets its fidelity target across all traffic loads.
* **Higher Throughput & Lower Tail Latency:** At $\lambda = 2.0\text{ jobs/}\mu\text{s}$, ElasticQ-Full cuts **P95 tail wait time by 23.9%** ($831.6\ \mu\text{s} \rightarrow 633.0\ \mu\text{s}$) and increases **active qubit utilization by +14.9%** ($66.1\% \rightarrow 81.0\%$) while achieving higher mean fidelity ($93.49\%$ vs. $92.05\%$).
* **Fairness vs. Latency Trade-Off (HRRN Ablation):** Disabling HRRN aging lowers P95 wait time slightly ($591.6\ \mu\text{s}$ vs. $633.0\ \mu\text{s}$) via greedy small-job backfilling, whereas enabling HRRN caps worst-case starvation for wider 10Q–12Q circuits.

---

## 4. Quickstart & Reproduction

```bash
# 1. Clone the repository
git clone https://github.com
cd ElasticQ

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# 3. Install dependencies and run the full benchmark suite
pip install -r requirements.txt
python elasticq_research.py
```

Running `elasticq_research.py` profiles all 8 Qiskit circuits on `FakeSherbrooke`, prints the full load-sweep and ablation tables to stdout, and exports `elasticq_research_plots.png`.

---

## References
1. J. Nieh et al., *"HyperQ: Quantum Virtual Machines for Multi-Tenant Cloud Quantum Computing,"* in Proc. USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2025. [[PDF]](https://columbia.edu)
2. P. Das, S. S. Tannu, P. J. Nair, and M. K. Qureshi, *"A Case for Multi-Programming Quantum Computers,"* in Proc. IEEE/ACM International Symposium on Microarchitecture (MICRO), 2019, pp. 291–303.
3. P. Murali, D. C. McKay, M. Martonosi, and A. Javadi-Abhari, *"Software Mitigation of Crosstalk on Noisy Intermediate-Scale Quantum Computers,"* in Proc. ACM ASPLOS, 2020, pp. 1001–1016.
