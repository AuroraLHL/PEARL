#!/bin/bash
#SBATCH --job-name=8b_sft_qa_1.8k
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=12G
#SBATCH --time=120:00:00
#SBATCH --output=/path/to/PEARL/logs/sft-qwen3-8b.%j.out
#SBATCH --error=/path/to/PEARL/logs/sft-qwen3-8b.%j.err

set -euo pipefail

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXPERIMENT_NAME="${EXPERIMENT_NAME:-sft_qwen3-8b_qa_1.8k/${TIMESTAMP}_${SLURM_JOB_ID:-local}}"
RUN_DIR=/path/to/PEARL/experiments/"$EXPERIMENT_NAME"
mkdir -p "$RUN_DIR"/{logs,tensorboard}

source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate /path/to/conda/env

SLIME_ENV=/path/to/conda/env
RAY_BIN="$SLIME_ENV/bin/ray"
PY_BIN="$SLIME_ENV/bin/python3.12"

module load compiler/cuda/cuda-12.8.1
export CUDA_HOME=/path/to/cuda-12.8.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/cuda-12.8.1/lib64:/path/to/cuda-12.8.1/lib:/path/to/cuda-12.8.1/targets/x86_64-linux/lib:/path/to/cuda-12.8.1/extras/CUPTI/lib64:/path/to/cuda-12.8.1/nvvm/lib64:$LD_LIBRARY_PATH"

export USE_TORCH=YES
export USE_TF=NO
export USE_FLAX=NO

export NVTE_FRAMEWORK=pytorch
export NVTE_DEBUG=1
export NVTE_DEBUG_LEVEL=2

PEARL_ROOT=/path/to/PEARL
SLIME_ROOT="$PEARL_ROOT"/slime
MEGATRON_ROOT=/path/to/Megatron-LM
HF_MODEL=${HF_MODEL:-/path/to/Qwen3-8B}
TORCH_DIST=${TORCH_DIST:-/path/to/Qwen3-8B_torch_dist}
SLIME_CKPT="$RUN_DIR"/qwen3-8B_sft_slime
PROMPT_DATA=${PROMPT_DATA:-$PEARL_ROOT/data/optrl-data/aug_1.8k_qa_sft.parquet}
EVAL_MAMO_COMPLEX=${EVAL_MAMO_COMPLEX:-$PEARL_ROOT/data/optrl-data/benchmark/mamo_complex.slime.jsonl}
EVAL_NL4LP=${EVAL_NL4LP:-$PEARL_ROOT/data/optrl-data/benchmark/nl4lp.slime.jsonl}
EVAL_INDUSTRYOR=${EVAL_INDUSTRYOR:-$PEARL_ROOT/data/optrl-data/benchmark/IndustryOR.slime.jsonl}
SOLVER=${SOLVER:-pyomo}
GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-/path/to/gurobi.lic}
export TENSORBOARD_DIR="$RUN_DIR"/tensorboard

cd "$SLIME_ROOT"

pkill -9 sglang || true
sleep 2
"$RAY_BIN" stop --force || true
pkill -9 ray || true
pkill -9 python || true
sleep 2

set -x

source "$SLIME_ROOT/scripts/models/qwen3-8B.sh"

CKPT_ARGS=(
  --hf-checkpoint "$HF_MODEL"
  --ref-load "$TORCH_DIST"
  --load "$SLIME_CKPT"
  --save "$SLIME_CKPT"
  --save-interval 1000
  --rotary-base 1000000
)

export QWEN3_THINKING_MODE=${QWEN3_THINKING_MODE:-non_thinking}

SFT_ARGS=(
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data "$PROMPT_DATA"
  --input-key messages
  --rollout-shuffle
  --qwen3-thinking-mode "${QWEN3_THINKING_MODE:-auto}"
  --rollout-max-context-len 8192
  --rollout-max-prompt-len 8191
  --rollout-max-response-len 8192
  --num-epoch 3
  --rollout-batch-size 64
  --global-batch-size 64
  --loss-type sft_loss
  --calculate-per-token-loss
  --disable-compute-advantages-and-returns
  --loss-mask-type qwen3
)

EVAL_ARGS=(
  --eval-interval 20
  --eval-function-path core.generate_with_code.eval_generate_rollout
  --eval-prompt-data mamo_complex "$EVAL_MAMO_COMPLEX" nl4lp "$EVAL_NL4LP" IndustryOR "$EVAL_INDUSTRYOR"
  --eval-input-key prompt
  --eval-label-key label
  --eval-reward-key score
  --n-samples-per-eval-prompt 1
  --eval-max-response-len 8192
  --eval-top-p 0.7
  --qwen3-thinking-mode "${QWEN3_THINKING_MODE:-auto}"
)

PERF_ARGS=(
  --tensor-model-parallel-size 4
  --sequence-parallel
  --pipeline-model-parallel-size 1
  --context-parallel-size 2
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu 9216
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-5
  --lr-decay-style cosine
  --min-lr 1e-6
  --lr-warmup-fraction 0.1
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)

TB_ARGS=(
  --use-tensorboard
)

CUSTOM_ARGS=(
  --solver "$SOLVER"
)

export MASTER_ADDR=${MASTER_ADDR:-"$(hostname -I | awk '{print $1}')"}
"$RAY_BIN" start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{\"env_vars\":{\"PYTHONPATH\":\"$MEGATRON_ROOT/:$PEARL_ROOT/core\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\",\"GRB_LICENSE_FILE\":\"$GRB_LICENSE_FILE\"}}"

SUBMIT_OUT=$("$RAY_BIN" job submit --address="http://${MASTER_ADDR}:8265" \
  --runtime-env-json="$RUNTIME_ENV_JSON" \
  -- "$PY_BIN" train.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 8 \
  --colocate \
  ${MODEL_ARGS[@]} \
  ${CKPT_ARGS[@]} \
  ${SFT_ARGS[@]} \
  ${OPTIMIZER_ARGS[@]} \
  ${PERF_ARGS[@]} \
  ${EVAL_ARGS[@]} \
  ${TB_ARGS[@]} \
  ${CUSTOM_ARGS[@]} \
  ${MISC_ARGS[@]} | tee "$RUN_DIR"/logs/ray_submit.out)

JOB_ID=$(echo "$SUBMIT_OUT" | sed -n "s/.*Job '\([^']*\)'.*/\1/p")
if [ -n "$JOB_ID" ]; then
  "$RAY_BIN" job logs "$JOB_ID" --address="http://${MASTER_ADDR}:8265" --follow
else
  "$RAY_BIN" job list --address="http://${MASTER_ADDR}:8265" || true
fi
