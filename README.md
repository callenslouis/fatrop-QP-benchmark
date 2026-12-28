# fatrop-QP-benchmark

Benchmarks of quadratic programming (QP) solvers on optimal control problems (OCPs), built
around the QP mode of [Fatrop](https://github.com/meco-group/fatrop). It contains:

- **Random OCP-QPs** (`benchmark_suite/`): QPs with random dimensions and data, solved from a
  cold start and from a perturbed reference solution.
- **MPC problems** (`daocp_ocps/`): sequences of QPs from model predictive control of a
  humanoid, a quadruped with an arm, quadrotors and a Go2 quadruped, mostly ported from
  [DAOCP](https://github.com/AlbertoZaupa/daocp) and its paper's benchmarks.
- **Hanging chain** (`hanging_chain_mpc.py`): closed-loop NMPC of a chain of masses
  (Wirsching et al. 2006, as used in the HPIPM paper).

## Solvers

| Solver | Interface |
|---|---|
| Fatrop (`fatrop`, `fatrop-qp`, `fatrop-qp-fast`, `*-fastlu` variants) | CasADi |
| HPIPM (`hpipm-{speed,balance,robust}-{none,partial,full}`: mode and condensing) | acados |
| DAOCP, PIQP, ProxQP, OSQP, qpOASES | CasADi |
| Ipopt (`ipopt`, and `ipopt-accurate` as the reference) | CasADi |

Solver options, tolerances and warm-start settings are in
[`solver_meta.yaml`](benchmark_suite/problem_solving/solver_meta.yaml), together with notes on
which timer is reported for each solver and what each solver does with a warm start.

## Installation

Everything runs in Docker. The image builds the solvers from source, most of them at pinned
commits, and applies the patches in `patches/`.

```bash
docker compose build fatrop        # compiles CasADi, acados and all solvers
xhost +local:docker                # only needed to show figures
docker compose run --rm fatrop     # shell in the container, repo mounted
```

The CasADi build uses `make -j40`; lower this in the `Dockerfile` on a small machine.
The container runs privileged and on the host network (see `docker-compose.yml`).

## Usage

Run these from the repository root (`/fatrop-QP-benchmark` in the container).

```bash
# Random OCP-QPs
python3 test_workflow.py                    # small test run
python3 run_parallel_benchmark.py           # full run: 5000 problems, 50 workers (set in the script)
python3 -m benchmark_suite.generate_figures # figures from the latest log
streamlit run benchmark_suite/dashboard/app.py

# MPC problems
python3 daocp_ocps/run_daocp_benchmark.py --problems atlas --steps 20 --runs 2   # quick test
python3 daocp_ocps/run_daocp_benchmark.py                                        # default problems, 10 runs

# Other
python3 hanging_chain_mpc.py
python3 check_warm_start.py                 # does every solver use the warm start?
```

Problem dimensions of the random QPs are set in
[`dimension_config.yaml`](benchmark_suite/problem_generation/dimension_config.yaml). Logs go to
`benchmark_suite/logs/` and `daocp_ocps/logs/`, figures to the `output/` folder next to them.

The MPC benchmark runs several tasks in parallel, each pinned to its own core. Use `--jobs 1`
for timings on a quiet machine.

## MPC problems

| Name | Problem | Origin |
|---|---|---|
| `atlas` | Atlas humanoid balancing | DAOCP example, model data from ReLUQP.jl |
| `quadruped_arm` | Unitree Go1 with a WidowX 250s arm | DAOCP example, model data from ReLUQP.jl |
| `quadrotor` | Figure-8 tracking | DAOCP example |
| `quadrotor_challenging`, `quadrotor_daocp_worst` | Agile quadrotor tracking | DAOCP paper, [icra2027_quadbench](https://github.com/AlbertoZaupa/icra2027_quadbench) |
| `go2` | Go2 convex MPC, **synthetic** gait, reference and plant | QP structure from [dfki-quad-daocp](https://github.com/AlbertoZaupa/dfki-quad-daocp) |

Deviations from the originals are documented at the top of each file in `daocp_ocps/problems/`.

## Repository layout

| Path | Content |
|---|---|
| `benchmark_suite/` | Problem generation, solver wrappers, logging, figures, dashboard |
| `daocp_ocps/` | MPC problems, benchmark runner, figures and animations |
| `patches/` | Changes to Fatrop, CasADi, acados and DAOCP |
| `analysis/fqp_gap/` | Profiling of Fatrop against HPIPM |

## Origin of the robot models and data

**The robot models are not our work.**

- The Atlas and Go1 + WidowX models (URDFs, meshes, reference state) come from
  [ReLUQP.jl](https://github.com/RoboticExplorationLab/ReLUQP.jl) (Bishop et al., Robotic
  Exploration Lab, [arXiv:2311.18056](https://arxiv.org/abs/2311.18056)). They are only used to
  draw animations and are not included here: `python3 daocp_ocps/fetch_robot_models.py`
  downloads them to `daocp_ocps/data/robots/`.
- The model data in `daocp_ocps/data/*.npz` and `daocp_ocps/data/reference/` come from
  [DAOCP](https://github.com/AlbertoZaupa/daocp), MIT License, Copyright (c) 2026 Alberto Zaupa.
  The Atlas and quadruped data originally stem from ReLUQP.jl.

ReLUQP.jl has no license file. See [`daocp_ocps/data/README.md`](daocp_ocps/data/README.md)
for the source of every file.

## License

The original code in this repository is released under the [BSD 2-Clause License](LICENSE).
Copyright (c) 2026, KU Leuven. It was written by Louis Callens during a PhD at KU Leuven.

This license does not cover third-party material, which keeps its own terms: see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), which includes the DAOCP license.

## References

- Zaupa, Erickson, Johansson, *DAOCP: a dual active set solver for optimal control problems*,
  [arXiv:2609.33451](https://arxiv.org/abs/2609.33451).
- Bishop, Zhang, Gurumurthy, Tracy, Manchester, *ReLU-QP: A GPU-Accelerated Quadratic
  Programming Solver for Model-Predictive Control*, [arXiv:2311.18056](https://arxiv.org/abs/2311.18056).
- Wirsching, Bock, Diehl, *Fast NMPC of a chain of masses connected by springs*, 2006.
- Frison, Diehl, *HPIPM: a high-performance quadratic programming framework for model
  predictive control*, 2020.
