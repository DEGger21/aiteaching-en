#!/usr/bin/env bash
# Run from the ModelArts MindSpore environment. Never upgrade the shared Ascend build.
set -e
env_dir=/home/ma-user/work/envs/exp6
py="$env_dir/bin/python"
if [[ ! -e "$env_dir" ]]; then
    python -m venv --system-site-packages "$env_dir"
elif [[ ! -x "$py" ]]; then
    echo "Check $env_dir. This folder already exists but has no Python interpreter." >&2
    exit 1
fi
if [[ "$(readlink -f "$py")" == "$(readlink -f "$(command -v python)")" && ! -f "$env_dir/pyvenv.cfg" ]]; then
    echo "Please launch setup from the default MindSpore environment." >&2
    exit 1
fi

check_env() {
    "$py" - <<'PY'
from importlib.metadata import version
for package, required in [("mindnlp", "0.4.1"), ("datasets", "3.5.0"), ("tokenizers", "0.19.1")]:
    if version(package) != required:
        raise SystemExit(f"Expected {package} {required}")
from mindnlp.engine import Trainer
from mindnlp.peft import PeftModel
from mindnlp.transformers import AutoModelForCausalLM, AutoTokenizer
print(f"Ready    MindSpore {version('mindspore')}    MindNLP {version('mindnlp')}")
PY
}
if check_env 2>/dev/null; then
    exit 0
fi
export PIP_INDEX_URL=https://mirrors.nju.edu.cn/pypi/web/simple
export PIP_TIMEOUT=30 PIP_DISABLE_PIP_VERSION_CHECK=1
"$py" -m pip install --no-deps "mindnlp==0.4.1"
"$py" -m pip install "datasets==3.5.0" "tokenizers==0.19.1" "evaluate==0.4.6" \
    "pytest==7.2.0" "pyctcdecode==0.5.0" "numpy==1.23.0" "pyarrow==15.0.2"
check_env
