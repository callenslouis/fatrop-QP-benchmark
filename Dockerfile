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
    swig \
    libeigen3-dev \
    ffmpeg \
    python3-tk \
    libsimde-dev \
    libgtest-dev \
    python3-pip \
    nano \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl https://sh.rustup.rs -sSf | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

# Build and install BLASFEO
RUN git clone https://github.com/giaf/blasfeo.git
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
RUN git checkout fatrop-qp-interfacing
RUN mkdir /build
WORKDIR /solvers/fatrop/build
RUN cmake ..
RUN make -j$(nproc)
RUN make install -j$(nproc)

### Get DAQP ### --> letting casadi build this
# WORKDIR /solvers
# RUN git clone https://github.com/darnstrom/daqp.git
# WORKDIR /solvers/daqp
# # RUN mkdir /build
# WORKDIR /solvers/daqp/build
# RUN cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
# RUN make -j$(nproc)
# RUN make install -j$(nproc)

# ### Get OSQP ###  --> let casadi build it
# WORKDIR /solvers
# RUN git clone https://github.com/osqp/osqp.git
# # RUN mkdir /osqp/build
# WORKDIR /solvers/osqp/build
# RUN cmake ..
# RUN make -j$(nproc)
# RUN make install -j$(nproc)

### Get HPIPM ### --> let casadi build it
# WORKDIR /solvers
# # RUN git clone https://github.com/giaf/hpipm.git
# RUN git clone https://github.com/jgillis/hpipm.git
# # WORKDIR /solvers/hpipm/build
# WORKDIR /solvers/hpipm
# RUN git checkout 5aac723660da0e1c9c47a9b98a0a80c5789aaed4
# WORKDIR /solvers/hpipm/build
# RUN cmake .. -DHPIPM_FIND_BLASFEO=ON -DCMAKE_INSTALL_PREFIX=/usr/local
# RUN make -j$(nproc)
# RUN make install -j$(nproc)
# RUN ln -s /usr/local/cmake/hpipmConfig.cmake /usr/local/cmake/HPIPMConfig.cmake && \
#     ln -s /usr/local/cmake/hpipmConfig.cmake /usr/local/cmake/hpipm-config.cmake

### Get qpOASES ### --> let casadi build it
# WORKDIR /solvers
# RUN git clone https://github.com/coin-or/qpOASES.git
# # RUN mkdir /qpOASES/build
# WORKDIR /solvers/qpOASES/build
# RUN cmake ..
# RUN make -j$(nproc)
# RUN make install

### Get ProxQP ###
# WORKDIR /solvers
# RUN git clone https://github.com/Simple-Robotics/proxsuite.git --recursive
# WORKDIR /solvers/proxsuite/build
# RUN cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
# RUN make -j$(nproc)
# RUN make install

### Get CasADi ###
WORKDIR /
RUN git clone https://github.com/casadi/casadi.git
WORKDIR /casadi
RUN git checkout nightly-fatropv1 || true

# add hpipm printing patch
COPY patches/ /tmp/patches/
RUN git apply /tmp/patches/casadi_hpipm_printing.patch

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
    -DWITH_HPIPM=ON \
    -DWITH_BUILD_HPIPM=ON \
    -DWITH_BUILD_BLASFEO=ON \
    -DWITH_OSQP=ON \
    -DWITH_BUILD_OSQP=ON \
    -DWITH_CLARABEL=ON \
    -DWITH_BUILD_CLARABEL=ON \
    -DWITH_PROXQP=ON \
    -DWITH_BUILD_PROXQP=ON \
    -DWITH_BUILD_EIGEN3=ON \
    -DWITH_PIQP=ON \
    -DWITH_SLEQP=OFF \
    -DWITH_DAQP=ON \
    -DWITH_BUILD_DAQP=ON \
    -DWITH_IPOPT=OFF \
    -DWITH_BUILD_IPOPT=OFF \
    -DWITH_BUILD_MUMPS=OFF \
    -DWITH_BUILD_METIS=OFF \
    -DCMAKE_PREFIX_PATH=/usr/local/cmake \
    -DCMAKE_BUILD_TYPE=Release

# Install
RUN make -j$(nproc)
RUN make install -j$(nproc)

# Set LD_LIBRARY_PATH so CasADi plugins can be found at runtime
ENV LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

# Install Clarabel C library that CasADi build created but didn't install
RUN cp /casadi/build/external_projects/lib/libclarabel_c.so* /usr/local/lib/ 2>/dev/null || true

# Fix NEEDED references in CasADi plugin using patchelf
RUN apt-get update && apt-get install -y patchelf && rm -rf /var/lib/apt/lists/*
RUN patchelf --replace-needed ../../../external_projects/lib/libclarabel_c.so libclarabel_c.so /usr/local/lib/libcasadi_conic_clarabel.so.3.7


### Get ACADOS ###
# WORKDIR /solvers
# RUN git clone https://github.com/acados/acados.git
# WORKDIR /solvers/acados
# RUN git submodule update --init --recursive

# RUN mkdir build
# WORKDIR /solvers/acados/build

# RUN cmake .. \
#     -DACADOS_WITH_HPIPM=ON \
#     -DACADOS_WITH_QPOASES=OFF \
#     -DACADOS_PYTHON=ON \
#     -DCMAKE_BUILD_TYPE=Release

# RUN make -j$(nproc)
# RUN make install

# WORKDIR /solvers/acados/interfaces/acados_template
# RUN pip install -e .
# RUN pip uninstall casadi -y

# ENV PYTHONPATH=/solvers/acados/interfaces/acados_template:$PYTHONPATH
# ENV ACADOS_SOURCE_DIR=/solvers/acados
# ENV LD_LIBRARY_PATH=/solvers/acados/lib:$LD_LIBRARY_PATH

# Some useful python packages
WORKDIR /
RUN pip install matplotlib numpy scipy pyyaml pandas zstandard

