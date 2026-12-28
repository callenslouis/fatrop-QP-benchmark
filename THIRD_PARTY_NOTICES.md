# Third-party notices

This repository contains material from the projects below. It stays under its own license and
is not covered by the [license of this repository](LICENSE).

| Project | Used in | License |
|---|---|---|
| [DAOCP](https://github.com/AlbertoZaupa/daocp) | `daocp_ocps/problems/` (`atlas.py`, `quadruped_arm.py`, `quadrotor.py`, helpers in `common.py`), `daocp_ocps/data/*.npz`, `daocp_ocps/data/reference/`, `patches/daocp_warm_start.patch` | MIT |
| [ReLUQP.jl](https://github.com/RoboticExplorationLab/ReLUQP.jl) | robot models downloaded by `daocp_ocps/fetch_robot_models.py` (not included); origin of the Atlas and quadruped data in DAOCP | **no license file** |
| [icra2027_quadbench](https://github.com/AlbertoZaupa/icra2027_quadbench) | `daocp_ocps/problems/quadrotor_agile.py` (Python port) | **no license file** |
| [dfki-quad-daocp](https://github.com/AlbertoZaupa/dfki-quad-daocp) | `daocp_ocps/problems/go2.py` (QP formulation and parameters) | BSD 3-Clause |
| [Fatrop](https://github.com/meco-group/fatrop) | `analysis/fqp_gap/fatrop_patch/`, `patches/fatrop*.patch` | BSD 2-Clause; files derived from Ipopt in the `ip_algorithm` module: EPL 2.0 |
| [CasADi](https://github.com/casadi/casadi) | `patches/casadi*.patch` | [LGPL 3.0](https://github.com/casadi/casadi/blob/main/LICENSE.txt) |
| [acados](https://github.com/acados/acados) | `patches/acados_warm_start.patch` | BSD 2-Clause |

The solvers that the `Dockerfile` downloads and builds are not part of this repository and have
their own licenses.

## DAOCP (MIT)

```
MIT License

Copyright (c) 2026 Alberto Zaupa

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## dfki-quad (BSD 3-Clause)

```
BSD 3-Clause License

Copyright (c) 2024 Shubham Vyas, Rohit Kumar, Franek Stark, Hannah Isermann,
and Jakob Middelberg (DFKI GmbH, Robotics Innovation Center), and Mihaela Popescu,
and Jonas Haack (Robotics Research Group, University of Bremen) and DFKI Quadruped contributors.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

## Fatrop (BSD 2-Clause, with EPL 2.0 parts)

EPL 2.0 text: <https://www.eclipse.org/legal/epl-2.0/>

```
Copyright (c) Lander Vanroye, KU Leuven.

This file is part of fatrop.

fatrop is distributed under two licenses:

1. Most of the codebase is licensed under the 2-Clause BSD License (below).

2. Some files in the ip_algorithm module (include/fatrop/ip_algorithm/ and
   src/ip_algorithm/) contain work derived from
   Ipopt (https://github.com/coin-or/Ipopt), Copyright (C) 2004, 2010
   International Business Machines and others. These files are licensed under the
   Eclipse Public License 2.0 (EPL-2.0). See LICENSE-EPL-2.0.txt for the full
   EPL-2.0 license text. Each such file is individually marked with an
   appropriate header.

================================================================================

The 2-Clause BSD License

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## acados (BSD 2-Clause)

```
Copyright (c) The acados authors.

This file is part of acados.

The 2-Clause BSD License

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
