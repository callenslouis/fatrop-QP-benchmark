FROM ubuntu:22.04
# FROM python:3.10-slim

# System dependencies
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    cmake \
    gfortran \
    python3-dev \
    libblas-dev \
    liblapack-dev \
    pkg-config \
    libeigen3-dev \
    ffmpeg \
    python3-tk \
    libsimde-dev \
    libgtest-dev \
    python3-pip \
    nano \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install "swig>=4.3" && swig -version


# Build and install BLASFEO
RUN git clone https://github.com/giaf/blasfeo.git
# pin: BLASFEO PR #220 (2026-10-12) changed {row,col}pe(i) to (kmax, ipiv, n, sA, ai, aj),
# which breaks Fatrop's blasfeo_wrapper.hpp. fb5fcde6 is the last master commit with the old API.
RUN cd blasfeo && git checkout fb5fcde6d16e4ccb1d9ff984ef3678eba67812b9
RUN mkdir blasfeo/build && cd blasfeo/build && \
    cmake .. \
    -DTARGET=X64_AUTOMATIC \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc) && make install
WORKDIR /blasfeo
RUN make shared_library -j$(nproc)
RUN make install_shared

# Make directory for solvers (keep container clean)
RUN mkdir /solvers
WORKDIR /solvers

### Get FATROP ###
RUN git clone https://github.com/callenslouis/fatrop.git
WORKDIR /solvers/fatrop
# branch fatrop-qp-interfacing-fast-lu, pinned: fatrop-qp-interfacing @ 67289864 + the vectorized
# complete-pivoting LU kernel, selected at run time with the bool option linsol_lu_fact_fast
# (default false = reference kernel, same results). The kernel file is compiled with -mavx2 -mfma
# (cmake -DFATROP_LU_KERNEL_ARCH_FLAGS=... to change). Same code as patches/fatrop_fast_lu.patch +
# patches/fatrop_fast_lu_option.patch, see patches/fatrop_fast_lu.md
RUN git checkout 6b44a72500bccb13c6b479736283d06b5e532acc
RUN mkdir /build
WORKDIR /solvers/fatrop/build
RUN cmake ..
RUN make -j$(nproc)
RUN make install -j$(nproc)

### Get DAOCP ###
# Dual active-set solver for OCP-structured QPs (C, Makefile only). Build it as a shared
# library against the BLASFEO installed above instead of its own blasfeo submodule, keeping
# the statically linked BLASFEO symbols local. CasADi finds it via cmake/FindDAOCP.cmake
WORKDIR /solvers
RUN git clone https://github.com/AlbertoZaupa/daocp.git
WORKDIR /solvers/daocp
RUN git checkout c92d4c12af32ec3e11cf87131ecb6c5747e3c5f5
# daocp_set_working_set(): warm start by seeding the working set (used by the casadi plugin,
# see patches/casadi_warm_start.patch)
COPY patches/daocp_warm_start.patch /tmp/patches/
RUN git apply /tmp/patches/daocp_warm_start.patch
RUN mkdir -p build && \
    gcc -O3 -fPIC -shared -Iinclude -I/usr/local/include src/*.c \
    -o build/libdaocp.so -Wl,-soname,libdaocp.so -Wl,--exclude-libs,ALL \
    -L/usr/local/lib -l:libblasfeo.a -lm
RUN install -m 755 build/libdaocp.so /usr/local/lib/ && \
    mkdir -p /usr/local/include/daocp && \
    install -m 644 include/daocp.h include/defs.h /usr/local/include/daocp/ && \
    ldconfig

### Get CasADi ###
WORKDIR /
RUN git clone https://github.com/casadi/casadi.git
WORKDIR /casadi
# RUN git checkout nightly-fatropv1 || true
# pin casadi to the commit patches/casadi.patch was generated against
RUN git checkout e1bac07bf

# add casadi printing patch
COPY patches/ /tmp/patches/
RUN git apply /tmp/patches/casadi.patch
# warm start for the qpoases, proxqp and daocp conic plugins (applies on top of casadi.patch)
RUN git apply /tmp/patches/casadi_warm_start.patch

# PIQP, built from source by casadi. Default: the unreleased 'warm_start' branch, pinned
# (it adds Solver::set_warm_start, and also changes PIQP's cold-start initialization), with
# the plugin's warm start from patches/casadi_piqp_warm_start.patch. To go back to a release
# (the previous build was v0.6.3; the patch needs the branch, so switch it off too):
#   docker compose build --build-arg PIQP_VERSION=v0.6.3 --build-arg PIQP_WARM_START=0
ARG PIQP_VERSION=991a02565a261c1f6b0f2db739629c0bd019a8e7
ARG PIQP_WARM_START=1
RUN if [ "$PIQP_WARM_START" = "1" ]; then git apply /tmp/patches/casadi_piqp_warm_start.patch; fi

# Create build directory
RUN mkdir build
WORKDIR /casadi/build

# Configure build
RUN cmake ..  \
    -DWITH_PYTHON=ON \
    -DWITH_PYTHON3=ON \
    -DWITH_FATROP=ON \
    -DWITH_BUILD_FATROP=OFF \
    -DWITH_BUILD_REQUIRED=OFF \
    -DWITH_QPOASES=ON \
    -DWITH_BUILD_QPOASES=ON \
    -DWITH_LAPACK=ON \
    -DWITH_BUILD_EIGEN3=OFF \
    -DWITH_BUILD_SIMDE=ON \
    -DWITH_HPIPM=OFF \
    -DWITH_BUILD_HPIPM=OFF \
    -DWITH_BUILD_BLASFEO=ON \
    -DWITH_OSQP=ON \
    -DWITH_BUILD_OSQP=ON \
    -DWITH_CLARABEL=OFF \
    -DWITH_PROXQP=ON \
    -DWITH_BUILD_PROXQP=ON \
    -DWITH_BUILD_EIGEN3=ON \
    -DWITH_PIQP=ON \
    -DWITH_BUILD_PIQP=ON \
    -DBUILD_PIQP_VERSION=${PIQP_VERSION} \
    -DBUILD_PIQP_GIT_SHALLOW=OFF \
    -DWITH_SLEQP=OFF \
    -DWITH_DAQP=ON \
    -DWITH_BUILD_DAQP=ON \
    -DWITH_DAOCP=ON \
    -DWITH_IPOPT=ON \
    -DWITH_BUILD_IPOPT=ON \
    -DWITH_BUILD_MUMPS=ON \
    -DWITH_BUILD_METIS=ON \
    -DCMAKE_PREFIX_PATH=/usr/local/cmake \
    -DCMAKE_BUILD_TYPE=Release

# Install
RUN make -j40
RUN make install -j$(nproc)

# Set LD_LIBRARY_PATH so CasADi plugins can be found at runtime
ENV LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH



### Get ACADOS ###
WORKDIR /solvers
RUN git clone https://github.com/acados/acados.git
WORKDIR /solvers/acados
# pin acados (with its hpipm/blasfeo submodules) to the commit patches/acados_warm_start.patch
# was generated against
RUN git checkout a69b33e645dfd40553039a1f3086598fcf9172af
RUN git submodule update --init --recursive
# keep_primal_guess option: HPIPM primal warm start (acados zeroes the primal otherwise)
RUN git apply /tmp/patches/acados_warm_start.patch

RUN mkdir build
WORKDIR /solvers/acados/build

RUN cmake .. \
    -DACADOS_WITH_HPIPM=ON \
    -DACADOS_WITH_QPOASES=OFF \
    -DACADOS_PYTHON=ON \
    -DCMAKE_BUILD_TYPE=Release

RUN make -j$(nproc)
RUN make install

WORKDIR /solvers/acados/interfaces/acados_template
RUN pip install -e .
RUN pip uninstall casadi -y

ENV PYTHONPATH=/solvers/acados/interfaces/acados_template:$PYTHONPATH
ENV ACADOS_SOURCE_DIR=/solvers/acados
ENV LD_LIBRARY_PATH=/solvers/acados/lib:$LD_LIBRARY_PATH

# Some useful python packages
WORKDIR /
RUN pip install matplotlib numpy scipy pyyaml pandas zstandard tqdm streamlit

# latex - only for nice figures
# RUN apt-get update && apt-get install -y texlive-latex-base texlive-latex-extra texlive-fonts-recommended texlive-fonts-extra dvipng cm-super
