# QBSA-DQAS reproduction · Python

**[中文](README.md)** · English

This project independently reimplements Liu et al., *Quantum-Based Self-Attention Mechanism for Hardware-Aware Differentiable Quantum Architecture Search*, appendix version arXiv:2512.02476v1 (2025-12-02). It covers trainable quantum self-attention, gate-sequence search, VQE, noisy validation, circuit compression, and wireless sensor network routing. The authors' original implementation, search configuration, per-run data, and WSN input files were not provided with the appendix, and a public search found no verifiable author repository. Every number carries a provenance tag. The repository ships only code, the inputs needed to run it, and the values transcribed from the paper — about 0.2 MB in total; per-trial run records are not distributed.

To check one concrete result, run `python QBSA_H2_Replay.py --refit` from the repository root. It uses only NumPy and, with independent dense matrices and parameter-shift gradients, retrains the 20-gate H₂ circuit of high-budget search seed 15 from the recorded random initialization; that seed is the best of 100. The repository keeps the matching training record, and the script first checks the hard-coded gates and angles against it.

## Where to start on Windows

Clone the repository and enter the repository root that contains `run.py` (downloading the GitHub ZIP archive also works). Create an isolated environment with PowerShell or Anaconda Prompt. This run used Python 3.12 on CPU. Hamiltonians for three molecules and five device calibrations are included, so everyday use needs neither an IBM account nor PySCF.

```powershell
conda create -n qbsa python=3.12 -y
conda activate qbsa
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py vqe --molecule H2 --method qbsa --device ideal --preset pilot --seed 42 --out outputs/h2
```

Open `outputs/h2/vqe.json`. Read `before.energy`, `before.fci`, `before.delta_E`, and `before.sector_probability` first, then `after.gates` / `after.depth` and the energies before and after optimization. One seed yields one hit flag. Multi-seed success rates are written to `outputs/study/main/summary.csv` after a run; the repository ships no per-trial results, so generate them with the commands below.

| Goal | Command |
|---|---|
| Verify the mathematics | `python -m unittest discover -s tests -v` |
| Small-budget run of both tasks plus figures | `python scripts/reproduce_all.py --quick --workers 2` |
| Reproduce the main, sensitivity and WSN-repeat experiments | `python scripts/reproduce_all.py --workers 4` |
| Single BeH₂ run on Torino noise | `python run.py vqe --molecule BeH2 --device torino --seed 7 --out outputs/beh2` |
| Switch to the Hartree–Fock initial state | `python run.py vqe --initial hf --out outputs/hf` |
| Try a more thorough architecture search | `python run.py vqe --preset extended --molecule H2 --out outputs/extended` |
| Run the 109-node wireless network | `python run.py wsn --seed 42 --preset pilot --iterations 80 --out outputs/wsn` |
| Redraw figures from generated runs | `python run.py plot --out outputs/study/main` or `python run.py plot --out outputs/study/wsn` |
| Recheck with native gates and thermal relaxation | `python -m pip install -r requirements-aer.txt`, then `python scripts/aer_replay.py --suite outputs/study/main --seed 42 --out outputs/aer` |

`--quick` checks that the installation and the full data flow work. A normal `reproduce_all.py` run executes the 100-seed main experiment, two 10-seed sensitivity experiments, the 100-seed high-budget validation of the three search methods, and the WSN multi-seed repeats, writing to `outputs/study`. Add `--aer` to include the native-gate replay. More workers use more memory; `--workers 1` runs sequentially. If a suite run is interrupted, rerunning with the same output path and settings skips trials whose seed and configuration are already recorded. Two identical suites must not target the same directory at once. Results always go to `outputs/` and never enter the repository.

## Repository layout

```text
run.py                 CLI entry point: vqe / suite / wsn / plot
QBSA_H2_Replay.py      single-file NumPy replay; --refit retrains the circuit
qbsa/                  implementation: search, circuit, noise, vqe, bench, plots, routing
scripts/               suite orchestration, result audits, WSN repeats, data rebuilds
tests/                 19 mathematical and physical consistency checks
configs/               configuration overrides for the sensitivity experiments
data/                  Hamiltonians, five device calibrations, Figure 9 node coordinates
reference/             values transcribed from the paper (never read during training)
results/               the single seed-15 record used by the replay self-check (about 37 KB)
outputs/               generated results and figures, not committed
```

On push, GitHub Actions installs the CPU dependencies and runs the 19 tests, `QBSA_H2_Replay.py`, and a small-budget CLI smoke test; see `.github/workflows/tests.yml`.

## Reading order

| File | Paper content | What to inspect |
|---|---|---|
| `qbsa/search.py` | Equations 5–19, appendices A/B, Algorithm 1 | `Encoder.forward`, `qfeatures`, `metrics`, `search` |
| `qbsa/circuit.py` | Gate pool, execution, swap, fusion, elimination | `pool`, `evolve`, `simplify`, `depth` |
| `qbsa/noise.py`, `scripts/build_profiles.py` | Topology and device calibration | physical qubits, per-gate error, asymmetric readout |
| `qbsa/vqe.py`, `scripts/build_molecules.py` | Physics of Figures 5–7 and Table I | active space, Adam, exact density matrix, particle-number/spin sector, baselines |
| `qbsa/bench.py`, `qbsa/plots.py` | Experiment scheduling, statistics, figures | raw traces, per-group Wilson 95% intervals, reference overlays |
| `qbsa/routing.py` | Equations 20–23, Figures 8 and 9 | spectral clustering, full-cluster sparse QUBO, staged solving, connectivity and energy validation |
| `scripts/aer_replay.py` | Extra physical validation | decompose learned circuits into native gates, add durations and T1/T2, recheck |
| `tests/test_reproduction.py` | 19 checks | gradients, invertibility, phases, compression, noise, FCI, routing constraints |

## Paper settings and the choices made here

| Item | What the appendix states | Concrete implementation here |
|---|---|---|
| Architecture parameters | independent P and Q per depth, FIT and sinusoidal positional encoding | per-layer `(D,1,K)@(D,K,C)`, `(ααᵀ)α + PE`; this parameterization does not constrain the rank of the whole D×C matrix and may increase the parameter count |
| Two-stage QBSA | queries and keys measured in Z through a quantum feature map, then similarity, cosine phase interference and multi-head aggregation; position-wise quantum feedforward | queries and keys share this head's PQC, heads are independent; values are normalized over depth positions D inside a head. The figure and text write C in the denominator of Equation 11; normalizing along D is what weights each position's value |
| PQC order | Figures 2 and 3 differ from Equations 7 and 12 when matrix multiplication acts right first | default left-to-right as drawn. Figure 2: RX → RZ → CNOT chain → RY → CNOT chain. Figure 3: starts with Hadamard, each layer RY → RZ → CNOT chain. `{"order":"equation"}` swaps the corresponding rotations while CNOT chains keep the drawn wire order. In Figure 3 the two free parameter sets are named after their rotation axes |
| Quantum circuit and training | the paper uses PyTorch and PennyLane | the encoder is a real PennyLane QNode with exact backpropagation of Pauli-Z expectations; batched candidates and VQE use NumPy vectorized execution, cross-checked against independent PennyLane gate sequences. Attention scores/softmax and gradient updates run on the classical CPU |
| Differentiable gate sampling | Gumbel-Softmax, with straight-through mentioned in the text; Algorithm 1 line 19 gives cost × log-probability of the discrete sample | by default the log-probability of the selected gates is differentiated per Algorithm 1 and the cost is stop-gradient; `{"estimator":"straight"}` adds a straight-through gradient to gate selection. The two are different gradient estimators. For a fixed Gumbel sample, positive temperature does not change the argmax, so under the default score mode the discrete sample distribution does not change with temperature |
| Output stability | the text says L∞; Equation 18 is typeset without the absolute value | the maximum absolute difference between adjacent-step logit matrices; the previous output is detached; zero on the first step |
| Search budget | the original gives no recoverable hyperparameter table | main `pilot` run: D=5n, 5 steps, 3 candidates per step, 2 heads, 3 qubits per head, rank=3, 2 feedforward layers, lr=.012, dropout=.05, w₁=w₂=1, stability .02, attention temperature 1, sampling temperature 1.6→.4 |
| Architecture selection | the algorithm returns C* without an explicit early-stopping or final-candidate rule | keep the two distinct sequences with the lowest training cost, plus the per-row mode of the final dropout-free forward pass; rescore them with independent extra sampling, doubling the sample count. Downstream energy plays no role in selection |
| Expressibility and PST | Equation 15 is log₂ KL; Equation 16 is the frequency with which U†U returns to the initial state | 12 uniform fidelity bins with analytic integration over the Haar density; 20 independent angle pairs sampled per candidate. Exact pure-state inner products when noiseless. With noise, the return probability of U(b)†U(a) is used as a noisy-overlap proxy, with 4 random Pauli trajectories per pair including readout. PST independently simulates U(a)†U(a) with 96 shots per candidate. Neither the mixed-state overlap definition nor the binning is specified in the paper |
| VQE molecules and gate pool | H₂ / LiH / BeH₂ at 4/6/8 qubits, X, RX, RZ, CZ, Adam 0.1, at most 300 steps, threshold 0.1 Hartree | bond lengths .740, 1.600, 1.326 Å, with BeH₂ linear and symmetric. STO-3G, RHF, Jordan–Wigner; active electrons and spatial orbitals are (2,2), (2,3), (4,4). LiH and BeH₂ freeze one core orbital. FCI is the total CASCI energy of that active space, including nuclear repulsion and the frozen-core contribution |
| Initial state and success rate | the general VQA background starts from the zero state; the specific initial state, sample counts and accuracy denominator of the chemistry experiments are missing | vacuum by default; QAOA and RT-QAOA then prepare a uniform superposition. Each search seed independently produces and trains one final circuit; a hit means absolute energy error <0.1. Fixed ansätze are retrained from independent initial angles. Correct-particle-number and spin-projection sector probabilities are reported so particle-number leakage is visible |
| Five devices | Fez, Kingston, Marrakesh, Pittsburgh, Torino; original calibration dates and qubit mapping unknown | a connected path is extracted under the same selection rule from five publicly sourced snapshots in qiskit-ibm-runtime 0.49.0; the selected qubits are 0…n−1. The Fez, Marrakesh and Torino snapshots are dated 2025-02-26; Kingston 2026-04-15 and Pittsburgh 2026-04-17, both later than the preprint. No real quantum processor was used |
| Noise channels | no complete calibration channel is given | the main experiment converts per-gate average infidelity into a local Pauli depolarizing probability and adds per-qubit asymmetric readout. Noisy VQE training uses analytic adjoint gradients over 8 fixed random trajectories; the final energy is evaluated with the exact density matrix of that channel. The Aer replay decomposes learned circuits into RZ, SX, X and CZ, adds gate durations, T1/T2 and residual gate errors, and applies readout error analytically to observables. Both models idealize measurement-basis rotations and do not simulate idle-window scheduling, non-Markovian drift, or crosstalk |
| Six baselines | DQAS, SA-DQAS, Random, QAOA, RT-QAOA, HEA | search baselines share the gate pool, cost and evaluation budget; SA is classical multi-head attention with a GELU FFN. Random circuits have the same number of gate slots as the search methods; HEA uses RY/RZ + CZ; the fixed ansatz is compared across 1–5 layers. QAOA builds its phase layer from the diagonal part of the chemistry Hamiltonian by default and always evaluates with the full Hamiltonian; `--qaoa-cost full` applies a first-order product formula to every Pauli term. RT uses a provably equivalent first-layer CX omission with constrained angles; the paper gives no complete gate list for transfer to molecular tasks |
| Compression and Table I | swap, fuse, eliminate; conservative and aggressive variants | conservative by default, with trained angles frozen and rules repeated until the gate count stabilizes. Aggressive mode converts X/S/S† into rotations, allowing a global phase. Ratios divide the optimized total by the pre-optimization total within the same group; accuracy ratios are left blank when the hit count is zero. Depth is the earliest time at which disjoint gates can run in parallel |
| Figure 6 | compares noiseless search/noiseless evaluation, noiseless search/noisy evaluation, noisy search/noisy evaluation | Fez is designated as the noisy device of Figure 6, whose three numbers agree with the last column of Figure 7. The middle column freezes the structure and angles trained ideally; the last column searches on Fez and fits angles on Fez. Because all three columns involve training conditions, not all of the difference can be attributed to PST |

## Boundaries of the WSN reproduction

`data/wsn_fig9.csv` is a manual digitization of the 109 nodes in Figure 9(a). ID 0 is the base station, the eight green nodes are CHs, and the rest are sensors. The origin is the top-left corner of the cropped canvas, preserving pixel coordinates. Several overlapping labels (for example 4/10/13/14, 74/76/79, 84/90) introduce localization error. The original figure has no axis ticks, so positions use isotropic scaling calibrated by "radius 25 yields 1,750 directed edges" and are translated to the center of a 140×70 region. The resulting bounding box is about 140.37×71.69. The 1,750 figure is a calibration condition; the adjacency matrix may still differ from the original network. Author coordinates can be imported with `--network my_nodes.csv`, formatted as `id,role,x,y` with roles `BS`, `CH`, `sensor`.

The network uses a symmetric radius graph, the first five eigenvectors of the normalized graph Laplacian, and k-means spectral clustering. Energy budgets of 100/200/infinite follow the roles, and ε=.1 substitutes for the unpublished energy constant, shared by all methods. A directed shortest-path backbone connects the clusters using edge cost εd². Each selected link is charged for one transmission, which assumes data aggregation. The output retains per-node energy, every selected edge, and every infeasible-sample repair.

1. `full_cluster_qubos.json`, written by `run.py wsn`, gives each cluster's complete edge variables, offset, upper-triangular Q, and energy slack bits. Flow assumes every non-gateway node produces one unit and the gateway absorbs everything. Slack is integer, so energy is quantized upward in units of 0.1 while capacity is quantized downward. Under this supply and demand, the gateway receives at most its "in-degree" units, which is less than the required flow in all five clusters of seed 42, so the full model has no feasible solution. This conclusion holds only for this project's choice of the unspecified bᵢ.
2. The runnable quantum task treats each newly added source node as a single data packet routed to the connected tree, contracting already connected endpoints. Up to 96 shortest simple path candidates form at most 4 alternatives, by default no more than 7 **actual directed edge variables**. The QUBO uses squared in/out flow balance and pairwise outgoing-edge penalties, after filtering edges that alone exceed the budget. Every node ends with at most one outgoing edge, and radius, capacity, out-degree and reachability to the BS are checked at the end.
3. QBSA searches gate sequences over H, RX, RZ and RZZ, sharing one structure per edge-variable count while fitting angles separately for each subproblem. QAOA uses a true phase separator for the diagonal objective and X mixing, with 2 layers by default. Edges are selected from the feasible sample with the lowest energy out of 128 measurements; if none satisfies the constraints, the solution is repaired by minimum Hamming distance and cost. Both quantum methods share this rule. Greedy picks the first hop by remaining geometric distance to the gateway. A separate `local_oracle` exactly selects the lowest-cost path of the current subproblem; greedy construction changes later subproblems, so it is not a network-wide lower bound.
4. Coordinates, seeds, clustering, candidate generation and evaluation rules are shared. Because the tree is built step by step, different choices can lead different methods to different subproblems. The paper omits ε, the original coordinates, per-cluster bᵢ, the compilation to a simulable qubit count, fallback/patch-up strategies and the exact baseline definition, so absolute energies and percentages must be read together with those assumptions.

## Run outputs

The repository ships code, inputs and transcribed paper values only; per-trial run records are not included. `scripts/reproduce_all.py` writes everything under `outputs/`, which git ignores:

- `outputs/study/main/`: the single-run JSON, sampled traces, final structure and angles, energies before and after optimization, confidence intervals and Figures 5–7 for 3,600 main-experiment runs. Each condition has 100 independent seeds, and different methods share seed numbers. Every trial retains its random seed and training curve so anomalies can be traced individually.
- `outputs/study/larger_search/`: the 10-seed sensitivity experiment of Figure 5 with more candidates and search steps. `outputs/study/full_pauli/`: the molecular QAOA phase layer built from all Pauli terms, repeated over 10 seeds.
- `outputs/study/budget100/`: the three search methods rerun with 100 seeds each at the same H₂, 20-slot, 12-bin setting: 60 steps × 12 training candidates per run, 192 fidelity pairs, plus candidate re-evaluation. See `scripts/search_budget.py`.
- `outputs/study/wsn/`: a single full network, search and routing record (including `full_cluster_qubos.json` and Figure 9); `outputs/study/wsn_repeats/`: 10 different clusterings and optimization seeds on the same coordinates. `outputs/aer/`: the native-gate replay of seed 42, which replays only and re-searches or refits nothing.
- `outputs/study/diagnostics/`: paired-seed two-sided McNemar exact tests (descriptive, uncorrected for multiple comparisons), a standalone HF reference state, last-layer sensitivity of the quantum circuit, the lowest energy of noisy observables, and full-cluster inflow bounds.
- `reference/` holds only transcribed values for Figures 5, 6, 7, 9 and Table I, overlaid when plotting; the training modules never read them. Figure 5 uses 0.95 in the figure and text, while the abstract says 0.90.
- `results/` keeps just the seed-15 training record used by the `QBSA_H2_Replay.py` self-check (about 37 KB); the remaining records are not distributed.
- Snapshot filenames, dates and SHA-256 hashes are in `data/profiles.json`. To rebuild molecules or snapshots, install `requirements-build-data.txt` in a PySCF-capable environment and run `python scripts/build_molecules.py` and `python scripts/build_profiles.py` in that order. The existing JSON is sufficient for everything else.

## License

The code is released under the [MIT](LICENSE) license. Device parameters in `data/` come from public Qiskit calibration snapshots, and paper values transcribed into `reference/` belong to the paper's authors; this repository reproduces the method of arXiv:2512.02476v1, and the paper and preprint themselves are not covered by this license.

**Sources** [Full preprint](https://arxiv.org/html/2512.02476v1) · [Published version](https://doi.org/10.1103/qnld-73pk) · [IBM snapshot documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/0.49/fake-provider) · [IBM noise model documentation](https://quantum.cloud.ibm.com/docs/en/qiskit/build-noise-models)
