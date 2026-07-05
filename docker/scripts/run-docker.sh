#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

IMAGE_TAG="${1:-trt24.10}"
IMAGE_NAME="cuda-triton-kernels-lab:${IMAGE_TAG}"
CONTAINER_NAME="${2:-cuda-triton-kernels-lab-${IMAGE_TAG}}"
WORKDIR_IN_CONTAINER="/home/trt-starter/workspace/cuda-triton-kernels-lab"

if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  if [ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")" = "true" ]; then
    echo "Container ${CONTAINER_NAME} is already running."
  else
    echo "Starting existing container ${CONTAINER_NAME}."
    docker start "${CONTAINER_NAME}" >/dev/null
  fi
else
  echo "Creating persistent container ${CONTAINER_NAME} from ${IMAGE_NAME}."
  docker run -dit \
    --name "${CONTAINER_NAME}" \
    --gpus all \
    --restart unless-stopped \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "${REPO_ROOT}:${WORKDIR_IN_CONTAINER}" \
    -w "${WORKDIR_IN_CONTAINER}" \
    "${IMAGE_NAME}" \
    tail -f /dev/null >/dev/null
fi

cat <<EOF

Enter the container with:
  docker exec -it ${CONTAINER_NAME} fish

Or with bash:
  docker exec -it ${CONTAINER_NAME} bash

Mounted workspace:
  ${WORKDIR_IN_CONTAINER}
EOF
