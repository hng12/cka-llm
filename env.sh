# Source this before running anything:  source env.sh
# Keeps every cache, interpreter, and venv inside the project directory so they
# survive across Slurm sessions (the container's $HOME is ephemeral).

export CKA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

module load uv >/dev/null 2>&1 || true   # cluster default version; absent on some GPU nodes, only needed to build envs

# uv: interpreter + venv live in the project; the package cache is disposable
# node-local scratch, so copy (not hardlink) out of it.
export UV_PYTHON_INSTALL_DIR="$CKA_ROOT/.uv-python"
export UV_PROJECT_ENVIRONMENT="$CKA_ROOT/.venv"
export UV_CACHE_DIR="/tmp/$USER/uv-cache"
export UV_LINK_MODE=copy

# Hugging Face: model weights + eval datasets cached once, shared by all runs.
export HF_HOME="$CKA_ROOT/.hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

if [ -f "$UV_PROJECT_ENVIRONMENT/bin/activate" ]; then
    source "$UV_PROJECT_ENVIRONMENT/bin/activate"
fi
