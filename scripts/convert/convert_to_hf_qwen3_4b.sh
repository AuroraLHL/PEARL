#!/bin/bash
#SBATCH --job-name=convert-qwen3-4b      # 任务名
#SBATCH --partition=NV_H100            # GPU 分区
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                   # 1 张 H100
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --output=convert-qwen3-4b.%j.out
#SBATCH --error=convert-qwen3-4b.%j.err

set -e

# 设置路径
HF_MODEL_PATH="/path/to/Qwen3-4B-Instruct-2507"
SLIME_PATH="/path/to/PEARL/slime"

echo "====== 开始转换 Qwen3-4B 模型 ======"

# 1. 激活conda环境（优先）
echo "1. 激活conda环境..."
source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate /path/to/conda/env
export USE_TORCH=YES
export USE_TF=NO
export USE_FLAX=NO

# 2. 加载CUDA模块并设置环境（在conda之后）
echo "2. 加载CUDA模块并设置环境..."
module load compiler/cuda/cuda-12.8.1
export CUDA_HOME=/path/to/cuda-12.8.1
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=/path/to/cuda-12.8.1/lib64:/path/to/cuda-12.8.1/lib:/path/to/cuda-12.8.1/targets/x86_64-linux/lib:/path/to/cuda-12.8.1/extras/CUPTI/lib64:/path/to/cuda-12.8.1/nvvm/lib64:$LD_LIBRARY_PATH
export NVTE_FRAMEWORK=pytorch


DEFAULT_TORCH_DIST_INPUT_DIR="/path/to/Qwen3-4B-Instruct-2507_torch_dist_checkpoint"
TORCH_DIST_INPUT_DIR="${1:-$DEFAULT_TORCH_DIST_INPUT_DIR}"
TORCH_DIST_INPUT_DIR="${TORCH_DIST_INPUT_DIR%/}"
TORCH_DIST_PARENT_DIR="$(dirname "$TORCH_DIST_INPUT_DIR")"
TORCH_DIST_GRANDPARENT_DIR="$(dirname "$TORCH_DIST_PARENT_DIR")"
OUTPUT_HF_DIR="${2:-${TORCH_DIST_GRANDPARENT_DIR}/$(basename "$TORCH_DIST_PARENT_DIR")_$(basename "$TORCH_DIST_INPUT_DIR")}"
VOCAB_SIZE="${VOCAB_SIZE:-}"
FORCE="${FORCE:-0}"

echo "正在从 Megatron TorchDist checkpoint 转回 Hugging Face..."
echo "TorchDist checkpoint: $TORCH_DIST_INPUT_DIR"
echo "Origin HF dir:        $HF_MODEL_PATH"
echo "Output HF dir:        $OUTPUT_HF_DIR"

export PYTHONPATH="/path/to/Megatron-LM:${SLIME_PATH}:${PYTHONPATH}"

args=(
  "--input-dir" "$TORCH_DIST_INPUT_DIR"
  "--output-dir" "$OUTPUT_HF_DIR"
  "--origin-hf-dir" "$HF_MODEL_PATH"
)

if [[ -n "$VOCAB_SIZE" ]]; then
  args+=( "--vocab-size" "$VOCAB_SIZE" )
fi

if [[ "$FORCE" == "1" ]]; then
  args+=( "-f" )
fi

python "$SLIME_PATH/tools/convert_torch_dist_to_hf.py" "${args[@]}"

echo "Qwen3-4B 模型转换完成!"
echo "Origin Hugging Face 模型路径: $HF_MODEL_PATH"
echo "TorchDist checkpoint 路径: $TORCH_DIST_INPUT_DIR"
echo "输出 Hugging Face 模型路径: $OUTPUT_HF_DIR"
echo ""
echo "现在您可以使用输出的 Hugging Face 模型进行推理/继续训练了。"
