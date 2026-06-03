#!/usr/bin/env bash
# Launch vLLM server with CPU KV-cache offloading on MI355/MI300X (ROCm).
#
# Requires vLLM with PR #40549 merged (SimpleCPUOffloadConnector on ROCm).
# See: https://github.com/vllm-project/vllm/pull/40549
#
# Usage:
#   bash examples/09_MultiTurn/scripts/launch_server_cpuoffload.sh [--kv-offload-size 600]
#
# The script:
#   1. Creates (or reuses) the kimi-bench-cpuoffload container
#   2. Applies the inductor fallback patch
#   3. Launches vLLM with CPU offloading enabled and max-num-seqs=128
set -euo pipefail

KV_OFFLOAD_SIZE="${1:-600}"
CONTAINER_NAME="kimi-bench-cpuoffload"
MODEL_PATH="/data/workloads-inference/models/Kimi-K2.6-MXFP4"
PORT=8001
PATCH_PATH="/home/rbrugaro/code/vllm/inductor_fallback_allow_list.patch"

echo "=== vLLM Server Launch (CPU Offload) ==="
echo "  Container:       $CONTAINER_NAME"
echo "  KV offload size: $KV_OFFLOAD_SIZE"
echo "  Port:            $PORT"
echo ""

# --- Step 1: Create container if not running ---
if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "[1/3] Container '$CONTAINER_NAME' already running — reusing."
else
    echo "[1/3] Creating container '$CONTAINER_NAME' ..."
    docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
    docker run -d \
      --name "$CONTAINER_NAME" \
      --ipc=host --shm-size=16g --network=host --privileged \
      --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE \
      --device=/dev/kfd --device=/dev/dri --device=/dev/mem \
      --security-opt seccomp=unconfined \
      -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      -e ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      -v /data:/data \
      -v "$PATCH_PATH":/tmp/inductor_patch.patch \
      --entrypoint /bin/bash \
      vllm/vllm-openai-rocm:nightly -c "sleep infinity"
fi
echo ""

# --- Step 2: Apply inductor patch ---
echo "[2/3] Applying inductor fallback allow-list patch ..."
docker exec "$CONTAINER_NAME" bash -c '
  SITE_DIR=$(python3 -c "import site; print(site.getsitepackages()[0])")
  cd "$SITE_DIR" &&
  patch -p1 --forward < /tmp/inductor_patch.patch || true
'
echo ""

# --- Step 3: Launch vLLM with CPU offloading ---
echo "[3/3] Launching vLLM server (CPU offloading enabled) ..."
docker exec -d "$CONTAINER_NAME" bash -c "
export VLLM_ROCM_USE_AITER=1
export AMDGCN_USE_BUFFER_OPS=1
export VLLM_ROCM_USE_AITER_MLA_PS=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1
export VLLM_ROCM_USE_AITER_TUNED_UNQUANTISED_GEMM=1
export VLLM_ROCM_DISABLE_ATTENTION_LINEAR_LAYER_DYNAMIC_MXFP4_QUANT=1
export VLLM_LOGGING_LEVEL=INFO

# CPU KV-cache offloading (PR #40549)
export VLLM_USE_SIMPLE_KV_OFFLOAD=1

python -m vllm.entrypoints.openai.api_server \
  --model $MODEL_PATH \
  --served-model-name Kimi-K2.6-MXFP4 \
  --port $PORT \
  --tensor-parallel-size 8 \
  --trust-remote-code \
  --max-model-len 262144 \
  --attention-backend ROCM_AITER_MLA \
  --block-size 1 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8 \
  --max-num-seqs 128 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k2 \
  --reasoning-parser kimi_k2 \
  --kv_offloading_backend native \
  --kv_offloading_size $KV_OFFLOAD_SIZE \
  --no-disable-hybrid-kv-cache-manager \
  --compilation-config '{\"pass_config\": {\"fuse_allreduce_rms\": true, \"eliminate_noops\": true}, \"custom_ops\": [\"none\", \"+rms_norm\"], \"compile_ranges_endpoints\": [64], \"cudagraph_mode\": \"full_and_piecewise\", \"use_inductor_graph_partition\": true}' \
  2>&1 | tee /tmp/vllm_server.log
"

echo ""
echo "Server is starting in the background. Monitor with:"
echo "  docker exec $CONTAINER_NAME tail -f /tmp/vllm_server.log"
echo ""
echo "Wait for 'Application startup complete', then run:"
echo "  bash examples/09_MultiTurn/scripts/run_full_benchmark.sh \\"
echo "    examples/09_MultiTurn/kimi_workflow_v3_bs128_cpuoffload.yaml \\"
echo "    http://localhost:$PORT"
