#!/bin/bash
# Ubuntu 24.04: build tools, Python and the CUDA 13.2 toolkit (13.2.2, nvcc 13.2.86). The NVIDIA driver comes
# from the host (595.58 here). NInfer-all refuses 13.2.0 and 13.2.1 for sm_120a; 13.2.2 and newer are fine.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q build-essential gcc-13 g++-13 cmake ninja-build git curl wget jq ccache \
  python3-venv python3-dev python3-pip pkg-config meson nasm zlib1g-dev libcurl4-openssl-dev libssl-dev
cd /tmp
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt-get update -q
apt-get install -y -q --no-install-recommends cuda-toolkit-13-2
/usr/local/cuda-13.2/bin/nvcc --version | tail -2
python3 -m venv /opt/venv-hf
/opt/venv-hf/bin/pip install -q -U pip huggingface_hub hf_transfer
echo SYSTEM_DONE
