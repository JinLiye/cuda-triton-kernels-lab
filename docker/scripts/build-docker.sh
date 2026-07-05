#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_TAG="${1:-trt24.10}"
IMAGE_NAME="cuda-triton-kernels-lab:${IMAGE_TAG}"
BASE_IMAGE="nvcr.io/nvidia/tensorrt:24.10-py3"

echo "Pulling ${BASE_IMAGE}"
docker pull "${BASE_IMAGE}"

echo "Building ${IMAGE_NAME}"
docker build \
  -f "${DOCKER_DIR}/Dockerfile" \
  -t "${IMAGE_NAME}" \
  "${DOCKER_DIR}"

echo "Built ${IMAGE_NAME}"
