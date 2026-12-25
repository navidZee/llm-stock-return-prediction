#!/usr/bin/env bash
# Run once on the GPU machine after unpacking cloud_bundle.tgz into ~/newsret:
#   mkdir -p ~/newsret && tar xzf cloud_bundle.tgz -C ~/newsret && cd ~/newsret && bash scripts/cloud_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
# transformers needs torch >= 2.6 to load .bin checkpoints (DeBERTa-v3 ships no safetensors);
# torchvision/torchaudio from the image would then mismatch, and they are not used.
if ! python -c "import torch, sys; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(v < (2, 6))"; then
  pip install -q "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
  pip uninstall -y -q torchvision torchaudio || true
fi
pip install -q -r requirements-gpu.txt hf_transfer vastai   # vastai: used by remote_selfstop.sh
pip install -q -e . --no-deps
python - <<'EOF'
import torch, transformers, peft, bitsandbytes
print("transformers", transformers.__version__, "peft", peft.__version__, "bnb", bitsandbytes.__version__)
assert torch.cuda.is_available(), "CUDA not available"
EOF
echo "Setup OK. Example (budget plan):"
echo '  export HF_HUB_ENABLE_HF_TRANSFER=1'
echo '  CONFIG_DIR=configs/budget RUNS="deberta_bottleneck deberta_aggregated mistral_bottleneck mistral_aggregated" \'
echo '    PREDICT_ARGS="--split test --rebalance-only" FINBERT=0 nohup bash scripts/run_all_gpu.sh > run.log 2>&1 &'
