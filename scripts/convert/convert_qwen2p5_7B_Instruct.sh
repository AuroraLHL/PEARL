#!/bin/bash
#SBATCH --job-name=convert-qwen2p5-7b-instruct
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --output=convert-qwen2p5-7b-instruct.%j.out
#SBATCH --error=convert-qwen2p5-7b-instruct.%j.err

set -euo pipefail

# 设置路径
HF_MODEL_PATH="${HF_MODEL_PATH:-/path/to/Qwen2.5-7B-Instruct}"
MEGATRON_MODEL_PATH="${MEGATRON_MODEL_PATH:-${HF_MODEL_PATH}_torch_dist}"
SLIME_PATH="${SLIME_PATH:-/path/to/PEARL/slime}"
MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-/path/to/Megatron-LM}"
CONDA_ENV_PATH="${CONDA_ENV_PATH:-/path/to/conda/env}"

echo "====== 开始转换 Qwen2.5-7B-Instruct 模型 ======"

# 1. 激活 conda 环境
echo "1. 激活 conda 环境..."
source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV_PATH"
export USE_TORCH=YES
export USE_TF=NO
export USE_FLAX=NO

# 2. 加载 CUDA 模块并设置环境
echo "2. 加载 CUDA 模块并设置环境..."
module load compiler/cuda/cuda-12.8.1
export CUDA_HOME=/path/to/cuda-12.8.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/cuda-12.8.1/lib64:/path/to/cuda-12.8.1/lib:/path/to/cuda-12.8.1/targets/x86_64-linux/lib:/path/to/cuda-12.8.1/extras/CUPTI/lib64:/path/to/cuda-12.8.1/nvvm/lib64:$LD_LIBRARY_PATH"
export NVTE_FRAMEWORK=pytorch

# 加载 Qwen2.5-7B 模型配置
cd "$SLIME_PATH"
source scripts/models/qwen2.5-7B.sh

# 创建输出目录
mkdir -p "$MEGATRON_MODEL_PATH"

# 执行模型转换
echo "正在转换 Qwen2.5-7B-Instruct 模型权重..."
python - <<'PY'
import sys
try:
    import transformer_engine.pytorch as te
    print('✓ TE PyTorch 扩展可用:', te.Linear)
except Exception as e:
    print('✗ 无法加载 TE PyTorch 扩展:', e)
    sys.exit(1)
PY

PYTHONPATH="$MEGATRON_LM_PATH" python "$SLIME_PATH/tools/convert_hf_to_torch_dist.py" \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$HF_MODEL_PATH" \
    --save "$MEGATRON_MODEL_PATH"

echo "Qwen2.5-7B-Instruct 模型转换完成!"
echo "Hugging Face 模型路径: $HF_MODEL_PATH"
echo "转换后 Megatron 模型路径: $MEGATRON_MODEL_PATH"
echo ""
echo "现在您可以使用转换后的 Qwen2.5-7B-Instruct 模型进行 SLIME 训练了。"
