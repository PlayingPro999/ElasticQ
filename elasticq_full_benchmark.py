import time
import random
import simpy
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from dataclasses import dataclass

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QAOAAnsatz, efficient_su2, quantum_volume
from qiskit.quantum_info import SparsePauliOp, hellinger_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke



#Load Real 127-Qubit IBM FakeSherbrooke Hardware Graph
def load_real_sherbrooke_graph():
    backend = FakeSherbrooke()
    target = backend.target
    qpu = nx.Graph()

    for q in range(backend.num_qubits):
        props = target.qubit_properties[q]
        qpu.add_node(
            q,
            t1=props.t1 if props and props.t1 else 100e-6,
            t2=props.t2 if props and props.t2 else 80e-6,
            readout_err=target["measure"][(q,)].error if (q,) in target["measure"] else 0.015,
        )

    ecr_props = target["ecr"]
    for (u, v), prop in ecr_props.items():
        err = prop.error if prop and prop.error else 0.01
        dur = prop.duration if prop and prop.duration else 533e-9
        if qpu.has_edge(u, v):
            qpu[u][v]["error_rate"] = (qpu[u][v]["error_rate"] + err) / 2.0
            qpu[u][v]["duration"] = (qpu[u][v]["duration"] + dur) / 2.0
        else:
            qpu.add_edge(u, v, error_rate=err, duration=dur)

    return backend, qpu


#Expanded Real Quantum Circuit Suite(4Q to 12Q)

def build_circuit_suite():
    suite = {}

    for width in (4, 8, 12):
        ghz = QuantumCircuit(width)
        ghz.h(0)
        for i in range(width - 1):
            ghz.cx(i, i + 1)
        ghz.measure_all()
        suite[f"GHZ_{width}Q"] = (ghz, width)

    for width in (4, 6, 10):
        terms = [("I" * i + "ZZ" + "I" * (width - i - 2), 1.0) for i in range(width - 1)]
        ham = SparsePauliOp.from_list(terms)
        qaoa = QAOAAnsatz(ham, reps=2)
        qaoa = qaoa.assign_parameters(np.linspace(0.2, 1.4, qaoa.num_parameters))
        qaoa.measure_all()
        suite[f"QAOA_{width}Q"] = (qaoa, width)

    vqe8 = efficient_su2(8, reps=2, entanglement="linear")
    vqe8 = vqe8.assign_parameters(np.linspace(0.1, 1.8, vqe8.num_parameters))
    vqe8.measure_all()
    suite["VQE_8Q"] = (vqe8, 8)

    qv6 = quantum_volume(6, depth=3, seed=42)
    qv6.measure_all()
    suite["QV_6Q"] = (qv6, 6)

    return suite



def profile_circuits_on_qiskit(backend, qpu):
    print("[1/4] Profiling real 4Q-12Q Qiskit circuits on IBM FakeSherbrooke (127Q)...")
    suite = build_circuit_suite()
    ideal_sim = AerSimulator()
    base_nm = NoiseModel.from_backend(backend)
    base_noisy_sim = AerSimulator(noise_model=base_nm)

    chain = list(nx.bfs_tree(qpu, 0).nodes())[:16]
    profiles = {}

    for name, (qc, width) in suite.items():
        phys_qubits = chain[:width]
        neighbor_qubit = chain[width]

        ideal_qc = transpile(qc, backend=ideal_sim, optimization_level=1)
        ideal_counts = ideal_sim.run(ideal_qc, shots=2048).result().get_counts()

        transpiled = transpile(qc, backend=backend, initial_layout=phys_qubits, optimization_level=3, seed_transpiler=42)
        ecr_gates = transpiled.count_ops().get("ecr", 0)
        duration_us = round((ecr_gates * 0.533) + 1.2, 2)

        iso_counts = base_noisy_sim.run(transpiled, shots=2048).result().get_counts()
        iso_fid = float(hellinger_fidelity(ideal_counts, iso_counts))

        xtalk_nm = NoiseModel.from_backend(backend)
        xtalk_err = depolarizing_error(0.03, 2)
        for u in phys_qubits:
            if qpu.has_edge(u, neighbor_qubit):
                xtalk_nm.add_quantum_error(xtalk_err, ["ecr"], [u, neighbor_qubit])
                xtalk_nm.add_quantum_error(xtalk_err, ["ecr"], [neighbor_qubit, u])
        xtalk_sim = AerSimulator(noise_model=xtalk_nm)
        xtalk_counts = xtalk_sim.run(transpiled, shots=2048).result().get_counts()
        xtalk_fid = float(hellinger_fidelity(ideal_counts, xtalk_counts))

        xtalk_drop_per_link = max(0.005, iso_fid - xtalk_fid)

        profiles[name] = {
            "width": width,
            "ecr_gates": ecr_gates,
            "duration_us": duration_us,
            "base_fidelity": iso_fid,
            "xtalk_drop_per_link": xtalk_drop_per_link,
        }
        print(
            f"   -> {name:<8} | Width: {width:>2}Q | ECR: {ecr_gates:>2} | "
            f"Dur: {duration_us:>5.2f}us | Base Fid: {iso_fid*100:>5.1f}% | "
            f"Xtalk Drop/Link: {xtalk_drop_per_link*100:>4.1f}%"
        )

    return profiles

#Cloud Workload & Fast Precomputed Bidirectional Allocator

@dataclass
class QuantumJob:
    job_id: int
    arrival_time: float
    circuit_name: str
    num_qubits: int
    duration_us: float
    base_fidelity: float
    xtalk_drop_per_link: float
    fidelity_sla: float


def generate_cloud_workload(profiles: dict, num_jobs: int = 500, arrival_rate: float = 1.5, seed: int = 42):
    rng = random.Random(seed)
    names = list(profiles.keys())
    jobs = []
    t = 0.0
    for i in range(num_jobs):
        t += rng.expovariate(arrival_rate)
        cname = rng.choice(names)
        p = profiles[cname]
        sla_margin = rng.choice([0.02, 0.04, 0.06])
        sla = round(max(0.45, p["base_fidelity"] - sla_margin), 4)
        jobs.append(
            QuantumJob(
                job_id=i,
                arrival_time=t,
                circuit_name=cname,
                num_qubits=p["width"],
                duration_us=p["duration_us"],
                base_fidelity=p["base_fidelity"],
                xtalk_drop_per_link=p["xtalk_drop_per_link"],
                fidelity_sla=sla,
            )
        )
    return jobs


class BidirectionalQPUAllocator:
    def __init__(self, qpu: nx.Graph):
        self.qpu = qpu
        self.occupied_qubits = set()
        self.buffer_qubits = set()
        self.qubit_owner = {}
        self.chip_avg_err = np.mean([d["error_rate"] for _, _, d in qpu.edges(data=True)])

        # Precompute 1-hop, 2-hop neighbor sets and sorted edge lists for O(1) runtime lookups
        self.hop1 = {n: set(qpu.neighbors(n)) for n in qpu.nodes()}
        self.hop2 = {}
        for n in qpu.nodes():
            two = set()
            for nbr in self.hop1[n]:
                two.update(self.hop1[nbr])
            self.hop2[n] = two - self.hop1[n] - {n}

        self.sorted_nodes = sorted(
            qpu.nodes(),
            key=lambda n: np.mean([qpu[n][nbr]["error_rate"] for nbr in self.hop1[n]])
        )
        self.sorted_neighbors = {
            n: sorted([(qpu[n][nbr]["error_rate"], nbr) for nbr in self.hop1[n]], key=lambda x: x[0])
            for n in qpu.nodes()
        }

    def get_k_hop_neighbors(self, nodes: set, k: int) -> set:
        if k <= 0:
            return set()
        out = set()
        if k == 1:
            for n in nodes:
                out.update(self.hop1[n])
        elif k == 2:
            for n in nodes:
                out.update(self.hop1[n])
                out.update(self.hop2[n])
        return out - nodes

    def evaluate_fidelity_with_occupied(self, job: QuantumJob, region: set, active_set: set) -> float:
        sub = self.qpu.subgraph(region)
        reg_err = np.mean([d["error_rate"] for _, _, d in sub.edges(data=True)]) if sub.edges else self.chip_avg_err
        err_ratio = reg_err / max(1e-6, self.chip_avg_err)
        scaled_base_fid = 1.0 - ((1.0 - job.base_fidelity) * err_ratio)

        other_occupied = active_set - region
        boundary_links = sum(1 for u in region for nbr in self.hop1[u] if nbr in other_occupied)
        two_hop_links = len(self.get_k_hop_neighbors(region, 2) & other_occupied)
        xtalk_loss = (boundary_links * job.xtalk_drop_per_link) + (two_hop_links * job.xtalk_drop_per_link * 0.10)

        fidelity = np.clip(scaled_base_fid - xtalk_loss, 0.0, 0.999)
        return round(float(fidelity), 4)

    def check_bidirectional_sla(self, new_job: QuantumJob, new_region: set) -> bool:
        hypothetical_occupied = self.occupied_qubits | new_region

        if self.evaluate_fidelity_with_occupied(new_job, new_region, hypothetical_occupied) < new_job.fidelity_sla:
            return False

        checked_ids = set()
        for nbr in self.get_k_hop_neighbors(new_region, 2):
            tenant = self.qubit_owner.get(nbr)
            if tenant and tenant["id"] not in checked_ids:
                checked_ids.add(tenant["id"])
                updated_fid = self.evaluate_fidelity_with_occupied(
                    tenant["job"], tenant["region"], hypothetical_occupied
                )
                if updated_fid < tenant["job"].fidelity_sla:
                    return False
        return True

    def find_placement(self, job: QuantumJob, buffer_hops: int, sla_mode: str = "none"):
        blocked = self.occupied_qubits | self.buffer_qubits
        if len(self.qpu) - len(blocked) < job.num_qubits:
            return None, None

        for start in self.sorted_nodes:
            if start in blocked:
                continue
            region = {start}
            while len(region) < job.num_qubits:
                best_v = None
                best_err = 999.0
                for u in region:
                    for err, v in self.sorted_neighbors[u]:
                        if v not in blocked and v not in region:
                            if err < best_err:
                                best_err = err
                                best_v = v
                            break
                if best_v is None:
                    break
                region.add(best_v)

            if len(region) == job.num_qubits:
                buf = self.get_k_hop_neighbors(region, buffer_hops)
                if not (buf & self.occupied_qubits) and not (region & self.buffer_qubits):
                    if sla_mode == "unidirectional":
                        if self.evaluate_fidelity_with_occupied(job, region, self.occupied_qubits | region) >= job.fidelity_sla:
                            return region, buf
                    elif sla_mode == "bidirectional":
                        if self.check_bidirectional_sla(job, region):
                            return region, buf
                    else:
                        return region, buf
        return None, None

    def allocate(self, job: QuantumJob, region: set, buf: set, hops: int):
        self.occupied_qubits.update(region)
        self.buffer_qubits.update(buf)
        record = {"id": job.job_id, "job": job, "region": region, "hops": hops}
        for q in region:
            self.qubit_owner[q] = record

    def release(self, region: set, active_tenants: list):
        self.occupied_qubits -= region
        for q in region:
            self.qubit_owner.pop(q, None)
        self.buffer_qubits.clear()
        for reg, hops in active_tenants:
            self.buffer_qubits.update(self.get_k_hop_neighbors(reg, hops))


# 4. Run Cloud Benchmark + Bounded Backfill Ablation Suite

def run_benchmark(qpu, profiles, policy: str, arrival_rate: float):
    allocator = BidirectionalQPUAllocator(qpu)
    jobs = generate_cloud_workload(profiles, num_jobs=500, arrival_rate=arrival_rate, seed=42)

    env = simpy.Environment()
    queue = []
    active_tenants = []
    metrics = {
        "wait_times": [],
        "fidelities": [],
        "sla_violations": 0,
        "util": [],
        "sched_overhead_us": [],
    }

    def schedule_decision(job: QuantumJob):
        if policy == "fifo_isolated":
            if active_tenants:
                return None, None, 0
            reg, buf = allocator.find_placement(job, buffer_hops=0, sla_mode="none")
            return reg, buf, 0

        elif policy == "hyperq_static":
            reg, buf = allocator.find_placement(job, buffer_hops=1, sla_mode="none")
            return reg, buf, 1

        elif policy in ("elasticq_unidir", "elasticq_no_aging", "elasticq_full"):
            sla_check = "unidirectional" if policy == "elasticq_unidir" else "bidirectional"
            q_len = len(queue)

            # Calm traffic: enforce bidirectional SLA even on 2-hop / 1-hop placements
            if q_len <= 2:
                if job.xtalk_drop_per_link > 0.025:
                    reg, buf = allocator.find_placement(job, buffer_hops=2, sla_mode=sla_check)
                    if reg is not None:
                        return reg, buf, 2
                reg, buf = allocator.find_placement(job, buffer_hops=1, sla_mode=sla_check)
                if reg is not None:
                    return reg, buf, 1

            # Congested traffic: try 0-hop packing across quiet couplers with bidirectional SLA
            reg, buf = allocator.find_placement(job, buffer_hops=0, sla_mode=sla_check)
            if reg is not None:
                return reg, buf, 0

            # Fallback to 1-hop SLA-verified placement
            reg, buf = allocator.find_placement(job, buffer_hops=1, sla_mode=sla_check)
            if reg is not None:
                return reg, buf, 1

            # Emergency starvation release if a job has waited > 150us
            if (env.now - job.arrival_time) > 150.0:
                reg, buf = allocator.find_placement(job, buffer_hops=1, sla_mode="none")
                return reg, buf, 1

            return None, None, 1

        raise ValueError(f"Unknown policy: {policy}")

    def run_job(job: QuantumJob, region: set, hops: int):
        yield env.timeout(job.duration_us)
        realized_fid = allocator.evaluate_fidelity_with_occupied(job, region, allocator.occupied_qubits)
        metrics["fidelities"].append(realized_fid)
        if realized_fid < job.fidelity_sla:
            metrics["sla_violations"] += 1

        active_tenants.remove((region, hops))
        allocator.release(region, active_tenants)
        dispatch()

    def dispatch():
        t0 = time.perf_counter()
        if policy != "elasticq_no_aging":
            queue.sort(key=lambda j: (env.now - j.arrival_time + j.duration_us) / j.duration_us, reverse=True)

        # Bounded 16-job lookahead window prevents O(N^2) queue scan 
        started = []
        for job in queue[:16]:
            reg, buf, hops = schedule_decision(job)
            if reg is not None:
                allocator.allocate(job, reg, buf, hops)
                active_tenants.append((reg, hops))
                metrics["wait_times"].append(env.now - job.arrival_time)
                started.append(job)
                env.process(run_job(job, reg, hops))
        for j in started:
            queue.remove(j)

        if started:
            elapsed_us = (time.perf_counter() - t0) * 1e6
            metrics["sched_overhead_us"].append(elapsed_us / len(started))

    def arrivals():
        for job in jobs:
            yield env.timeout(max(0.0, job.arrival_time - env.now))
            queue.append(job)
            dispatch()

    def monitor():
        while True:
            metrics["util"].append(len(allocator.occupied_qubits) / 127.0)
            yield env.timeout(5.0)
            if env.now > 200 and not queue and not active_tenants:
                break

    env.process(arrivals())
    env.process(monitor())
    env.run()

    return {
        "p95_wait": np.percentile(metrics["wait_times"], 95),
        "avg_wait": np.mean(metrics["wait_times"]),
        "util": np.mean(metrics["util"]) * 100,
        "fidelity": np.mean(metrics["fidelities"]) * 100,
        "sla_viol": (metrics["sla_violations"] / len(jobs)) * 100,
        "overhead_us": np.mean(metrics["sched_overhead_us"]) if metrics["sched_overhead_us"] else 0.0,
    }


# Generate Publication Figure

def plot_research_results(results: dict, rates: list):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    styles = {
        "fifo_isolated": ("Single-Tenant FIFO", "#7f8c8d", "--", "o"),
        "hyperq_static": ("HyperQ-Static (1-hop)", "#e74c3c", "-", "s"),
        "elasticq_unidir": ("Ablation: Unidirectional SLA", "#f39c12", ":", "d"),
        "elasticq_full": ("ElasticQ-Full (Bidirectional + HRRN)", "#2ecc71", "-", "^"),
    }

    for pol, (label, color, ls, marker) in styles.items():
        axes[0, 0].plot(rates, [results[pol][r]["p95_wait"] for r in rates], label=label, color=color, linestyle=ls, marker=marker, linewidth=2)
    axes[0, 0].set_title("A. P95 Tail Queue Wait Time (Lower is Better)")
    axes[0, 0].set_xlabel("Cloud Arrival Rate (jobs / µs)")
    axes[0, 0].set_ylabel("P95 Wait Time (µs)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    for pol, (label, color, ls, marker) in styles.items():
        axes[0, 1].plot(rates, [results[pol][r]["util"] for r in rates], label=label, color=color, linestyle=ls, marker=marker, linewidth=2)
    axes[0, 1].set_title("B. 127Q Sherbrooke Active Utilization (Higher is Better)")
    axes[0, 1].set_xlabel("Cloud Arrival Rate (jobs / µs)")
    axes[0, 1].set_ylabel("Active QPU Utilization (%)")
    axes[0, 1].grid(True, alpha=0.3)

    for pol, (label, color, ls, marker) in styles.items():
        axes[1, 0].plot(rates, [results[pol][r]["sla_viol"] for r in rates], label=label, color=color, linestyle=ls, marker=marker, linewidth=2)
    axes[1, 0].set_title("C. Fidelity SLA Violation Rate (Bidirectional Fix)")
    axes[1, 0].set_xlabel("Cloud Arrival Rate (jobs / µs)")
    axes[1, 0].set_ylabel("SLA Violations (%)")
    axes[1, 0].grid(True, alpha=0.3)

    for pol, (label, color, ls, marker) in styles.items():
        axes[1, 1].plot(rates, [results[pol][r]["fidelity"] for r in rates], label=label, color=color, linestyle=ls, marker=marker, linewidth=2)
    axes[1, 1].set_title("D. Mean Realized Circuit Fidelity (%)")
    axes[1, 1].set_xlabel("Cloud Arrival Rate (jobs / µs)")
    axes[1, 1].set_ylabel("Hellinger Fidelity (%)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("elasticq_research_plots.png", dpi=300)
    print("\n[4/4] Saved 4-panel research figure to 'elasticq_research_plots.png'")


if __name__ == "__main__":
    backend, qpu = load_real_sherbrooke_graph()
    profiles = profile_circuits_on_qiskit(backend, qpu)

    print("\n[2/4] Running 500-Job Multi-Tenant Load Sweep (4Q-12Q Workloads)...")
    arrival_rates = [0.5, 1.0, 1.5, 2.0]
    policies = ["fifo_isolated", "hyperq_static", "elasticq_unidir", "elasticq_full"]
    all_results = {p: {} for p in policies}

    print(f"{'Rate':<6} | {'Policy':<16} | {'P95 Wait':<10} | {'QPU Util':<9} | {'Avg Fid':<8} | {'SLA Viol':<9} | {'Sched Time'}")
    print("-" * 88)
    for r in arrival_rates:
        for p in policies:
            res = run_benchmark(qpu, profiles, p, arrival_rate=r)
            all_results[p][r] = res
            print(
                f"{r:<6.1f} | {p:<16} | {res['p95_wait']:>8.1f}us | "
                f"{res['util']:>7.1f}% | {res['fidelity']:>6.2f}% | "
                f"{res['sla_viol']:>7.1f}% | {res['overhead_us']:>7.1f}us"
            )
        print("-" * 88)

    print("\n[3/4] Running Aging Ablation Check (Rate = 2.0 jobs/us)...")
    no_aging = run_benchmark(qpu, profiles, "elasticq_no_aging", arrival_rate=2.0)
    full_res = all_results["elasticq_full"][2.0]
    print(f"   -> Without HRRN Aging : P95 Wait = {no_aging['p95_wait']:.1f}us | SLA Viol = {no_aging['sla_viol']:.1f}%")
    print(f"   -> With HRRN Aging    : P95 Wait = {full_res['p95_wait']:.1f}us | SLA Viol = {full_res['sla_viol']:.1f}%")

    plot_research_results(all_results, arrival_rates)
