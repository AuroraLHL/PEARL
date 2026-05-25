#!/bin/bash
#SBATCH --job-name=8b_optrl-slime-train-qwen3-8b
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=12G
#SBATCH --time=120:00:00
#SBATCH --output=/path/to/PEARL/logs/optrl-qwen3-8b.%j.out # TODO: set your log path
#SBATCH --error=/path/to/PEARL/logs/optrl-qwen3-8b.%j.err # TODO: set your log path

set -euo pipefail

PEARL_ROOT=/path/to/PEARL # TODO: set your PEARL root
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXPERIMENT_NAME="${EXPERIMENT_NAME:-optrl_qwen3-8b-aug-3-8k-opt-3-6k/${TIMESTAMP}_${SLURM_JOB_ID:-local}}"
RUN_DIR="$PEARL_ROOT"/experiments/"$EXPERIMENT_NAME"
mkdir -p "$RUN_DIR"/{logs,tensorboard}

source /path/to/anaconda3/etc/profile.d/conda.sh # TODO: set your conda.sh path
conda activate /path/to/conda/env # TODO: set your conda env path

SLIME_ENV=/path/to/conda/env # TODO: set your conda env path
RAY_BIN="$SLIME_ENV/bin/ray"
PY_BIN="$SLIME_ENV/bin/python3.12"

module load compiler/cuda/cuda-12.8.1
export CUDA_HOME=/path/to/cuda-12.8.1 # TODO: set your CUDA path
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/cuda-12.8.1/lib64:/path/to/cuda-12.8.1/lib:/path/to/cuda-12.8.1/targets/x86_64-linux/lib:/path/to/cuda-12.8.1/extras/CUPTI/lib64:/path/to/cuda-12.8.1/nvvm/lib64:$LD_LIBRARY_PATH" # TODO: set your CUDA path

export USE_TORCH=YES
export USE_TF=NO
export USE_FLAX=NO

export NVTE_FRAMEWORK=pytorch
export NVTE_DEBUG=1
export NVTE_DEBUG_LEVEL=2

SLIME_ROOT="$PEARL_ROOT"/slime
MEGATRON_ROOT=/path/to/Megatron-LM # TODO: set your Megatron-LM path
HF_MODEL=${HF_MODEL:-/path/to/Qwen3-8B} # TODO: set your HF model path
TORCH_DIST=${TORCH_DIST:-/path/to/Qwen3-8B_torch_dist} # TODO: set your torch dist path
SLIME_CKPT="$RUN_DIR"/qwen3-8B_optrl_slime
PROMPT_DATA=${PROMPT_DATA:-/path/to/pearl_cleaned_3.6k.slime.jsonl} # TODO: set your prompt data
PROMPT_DATA_NORMALIZED="${PROMPT_DATA//,/ }"
read -r -a PROMPT_DATA_LIST <<< "$PROMPT_DATA_NORMALIZED"
EVAL_MAMO_COMPLEX=${EVAL_MAMO_COMPLEX:-/path/to/mamo_complex.slime.jsonl} # TODO: set eval data path
EVAL_NL4LP=${EVAL_NL4LP:-/path/to/nl4lp.slime.jsonl} # TODO: set eval data path
SOLVER=${SOLVER:-pyomo}
EVAL_INDUSTRYOR=${EVAL_INDUSTRYOR:-/path/to/IndustryOR.slime.jsonl} # TODO: set eval data path
EVAL_OPTMATH=${EVAL_OPTMATH:-/path/to/OptMATH_Bench.slime.jsonl} # TODO: set eval data path
GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-/path/to/gurobi.lic} # TODO: set your Gurobi license path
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
  --save-interval 20
)

export QWEN3_THINKING_MODE=non_thinking

ROLLOUT_ARGS=(
  --prompt-data "${PROMPT_DATA_LIST[@]}"
  --input-key prompt
  --label-key label
  --apply-chat-template
  --qwen3-thinking-mode "${QWEN3_THINKING_MODE:-auto}"
  --rollout-shuffle
  --reward-key score
  --num-rollout 3000
  --rollout-batch-size 16
  --n-samples-per-prompt 8
  --rollout-max-response-len 16384
  --rollout-temperature 0.8
  --rollout-stop-token-ids 151645
  --rollout-skip-special-tokens
  --global-batch-size 128
  --balance-data
)

EVAL_ARGS=(
  --eval-interval 20
  --eval-function-path core.generate_with_code.eval_generate_rollout
  --eval-prompt-data mamo_complex "$EVAL_MAMO_COMPLEX" nl4lp "$EVAL_NL4LP" IndustryOR "$EVAL_INDUSTRYOR"
  --eval-input-key prompt
  --eval-label-key label
  --n-samples-per-eval-prompt 1
  --eval-max-response-len 16384
  --eval-top-p 0.7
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

GRPO_ARGS=(
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef 0.00
  --kl-loss-type low_var_kl
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 4
  --sglang-mem-fraction-static 0.6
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
  --custom-generate-function-path core.generate_with_code.generate
  --custom-rm-path core.generate_with_code.reward_func
  --solver "$SOLVER"
)

export PYTHONPATH="$PEARL_ROOT:$MEGATRON_ROOT:$PEARL_ROOT/slime:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MASTER_ADDR=${MASTER_ADDR:-"$(hostname -I | awk '{print $1}')"}
"$RAY_BIN" start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{\"env_vars\":{\"PYTHONPATH\":\"$PEARL_ROOT:$MEGATRON_ROOT:$PEARL_ROOT/slime\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\",\"GRB_LICENSE_FILE\":\"$GRB_LICENSE_FILE\"}}"

# Create a temporary run script to avoid quoting issues
RUN_SCRIPT="$RUN_DIR"/logs/run_train.sh
cat > "$RUN_SCRIPT" << EOFSCRIPT
#!/bin/bash
export PYTHONPATH="$PEARL_ROOT:$MEGATRON_ROOT:$PEARL_ROOT/slime"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export GRB_LICENSE_FILE="$GRB_LICENSE_FILE"
cd "$SLIME_ROOT"
exec "$PY_BIN" train.py "\$@"
EOFSCRIPT
chmod +x "$RUN_SCRIPT"

SUBMIT_OUT=$("$RAY_BIN" job submit --address="http://${MASTER_ADDR}:8265" \
  --runtime-env-json="$RUNTIME_ENV_JSON" \
  -- bash "$RUN_SCRIPT" \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 8 \
  --colocate \
  ${MODEL_ARGS[@]} \
  ${CKPT_ARGS[@]} \
  ${ROLLOUT_ARGS[@]} \
  ${OPTIMIZER_ARGS[@]} \
  ${GRPO_ARGS[@]} \
  ${PERF_ARGS[@]} \
  ${EVAL_ARGS[@]} \
  ${SGLANG_ARGS[@]} \
  ${TB_ARGS[@]} \
  ${CUSTOM_ARGS[@]} \
  ${MISC_ARGS[@]} | tee "$RUN_DIR"/logs/ray_submit.out)

JOB_ID=$(echo "$SUBMIT_OUT" | sed -n "s/.*Job '\([^']*\)'.*/\1/p")
if [ -n "$JOB_ID" ]; then
  "$RAY_BIN" job logs "$JOB_ID" --address="http://${MASTER_ADDR}:8265" --follow
else
  "$RAY_BIN" job list --address="http://${MASTER_ADDR}:8265" || true
fi
