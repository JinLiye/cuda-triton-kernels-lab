FROM nvcr.io/nvidia/tensorrt:24.10-py3

ARG DEV_USER=trt-starter
ARG DEV_UID=1000
ARG DEV_GID=1000

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai
ENV PIP_NO_CACHE_DIR=1
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV CUDA_VER=12.6
ENV CUDA_DIR=/usr/local/cuda
ENV OPENCV_INSTALL_DIR=/usr/include/opencv4
ENV TENSORRT_INSTALL_DIR=/usr

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
  && echo "${TZ}" > /etc/timezone

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    bash-completion \
    bear \
    build-essential \
    ca-certificates \
    clang-format \
    cmake \
    curl \
    fish \
    gdb \
    git \
    htop \
    libboost-all-dev \
    libgflags-dev \
    libglib2.0-0 \
    libgl1 \
    libgtk-3-dev \
    libopencv-dev \
    libsqlite3-dev \
    libyaml-cpp-dev \
    lsb-release \
    nano \
    ninja-build \
    openssh-server \
    peco \
    pkg-config \
    python3-dev \
    python3-opencv \
    python3-pip \
    python3-venv \
    rsync \
    sqlite3 \
    sudo \
    tmux \
    unzip \
    vim \
    wget \
    zlib1g-dev \
  && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/rogersce/cnpy.git /tmp/cnpy \
  && cmake -S /tmp/cnpy -B /tmp/cnpy/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
  && cmake --build /tmp/cnpy/build -j"$(nproc)" \
  && cmake --install /tmp/cnpy/build \
  && ldconfig \
  && rm -rf /tmp/cnpy

RUN python3 -m pip install --upgrade pip \
  && python3 -m pip install \
    matplotlib \
    numpy \
    pandas \
  && python3 -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    torch \
    torchvision \
  && python3 -m pip install \
    triton

RUN if ! getent group ${DEV_GID} >/dev/null; then groupadd --gid ${DEV_GID} ${DEV_USER}; fi \
  && DEV_GROUP="$(getent group ${DEV_GID} | cut -d: -f1)" \
  && useradd --uid ${DEV_UID} --gid "${DEV_GROUP}" --create-home --shell /usr/bin/fish ${DEV_USER} \
  && usermod -aG sudo ${DEV_USER} \
  && echo "${DEV_USER} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${DEV_USER} \
  && chmod 0440 /etc/sudoers.d/${DEV_USER}

RUN mkdir -p /var/run/sshd /home/${DEV_USER}/workspace \
  && chown -R ${DEV_UID}:${DEV_GID} /home/${DEV_USER}

WORKDIR /home/${DEV_USER}/workspace/cuda-triton-kernels-lab
USER ${DEV_USER}

CMD ["fish"]
