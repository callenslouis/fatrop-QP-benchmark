# Origin of the data and robot models

None of the data or robot models in this folder are original work of this repository.

## `robots/`: robot models from ReLUQP.jl (not included)

These files are not part of this repository. Download them with (from the repository root):

    python3 daocp_ocps/fetch_robot_models.py

Source: <https://github.com/RoboticExplorationLab/ReLUQP.jl>, commit
`2b174a02ae188f8e4a4b56a9f8f3e6b25e8e6232`, by Bishop, Zhang, Gurumurthy, Tracy and Manchester
([arXiv:2311.18056](https://arxiv.org/abs/2311.18056)). The script
[`fetch_robot_models.py`](../fetch_robot_models.py) downloads and converts them.

| File | Robot | Source (under `examples/` in ReLUQP.jl) | Changes |
|---|---|---|---|
| `atlas.urdf` | Boston Dynamics Atlas | `atlas/urdf/atlas_all.urdf` | none |
| `atlas_meshes.npz` | Boston Dynamics Atlas | OBJ meshes in `atlas/urdf/mesh/` | simplified, converted to NumPy |
| `widowGo1.urdf` | Unitree Go1 with Trossen WidowX 250s arm | `quadruped_with_arm/widowGo1/urdf/widowGo1.urdf` | none |
| `widowGo1_meshes.npz` | Unitree Go1 with Trossen WidowX 250s arm | meshes in `quadruped_with_arm/widowGo1/meshes/` | simplified, converted to NumPy; trunk mesh left out |
| `widowGo1_ref.npz` | reference state of the above | `quadruped_with_arm/quadruped_ref.jld2` | selected fields, converted to NumPy |

**License:** ReLUQP.jl contains no license file at this commit, and the URDFs carry no license
notice. The terms for reusing these files are therefore unclear, and no license for them is
granted here. The robot designs and names belong to their manufacturers.

The files are only needed for the robot views of `animate_solutions.py`, not for the benchmark.

## `*.npz` and `reference/*.npz`: problem data from DAOCP

Source: <https://github.com/AlbertoZaupa/daocp>, **MIT License, Copyright (c) 2026 Alberto Zaupa**
(full text in [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)).

| File | Source in DAOCP |
|---|---|
| `atlas.npz`, `quadruped.npz` | `examples/data/` |
| `reference/atlas.npz`, `reference/quadruped.npz` | `tests/reference/` |

The Atlas and quadruped model data originally stem from ReLUQP.jl (see above). Missing files are
downloaded from DAOCP when a problem is loaded.
