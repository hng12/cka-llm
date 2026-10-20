# Source to use the OLMES eval env:  source envs/olmes/activate.sh
# Unpacks envs/olmes/venv-olmes.tar onto node-local disk once per node and
# build, then puts it first on PATH (OLMES shells out to a bare `python`).

_olmes_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_olmes_here/../../env.sh"
deactivate 2>/dev/null || true   # env.sh activates the training venv

_olmes_tar="$_olmes_here/venv-olmes.tar"
if [ ! -f "$_olmes_tar" ]; then
    echo "missing $_olmes_tar; run: bash envs/olmes/build.sh" >&2
    return 1
fi
_olmes_dest="/tmp/$USER/venv-olmes-$(stat -c %Y-%s "$_olmes_tar")"
if [ ! -x "$_olmes_dest/bin/python" ]; then
    mkdir -p "/tmp/$USER"
    _olmes_tmp="$(mktemp -d "/tmp/$USER/venv-olmes-unpack.XXXXXX")"
    tar -xf "$_olmes_tar" -C "$_olmes_tmp"
    # Another job on this node may have unpacked it first; either copy is fine.
    mv -T "$_olmes_tmp/venv-olmes" "$_olmes_dest" 2>/dev/null || true
    rm -rf "$_olmes_tmp"
fi
export VIRTUAL_ENV="$_olmes_dest"
export PATH="$_olmes_dest/bin:$PATH"
# Model weights and raw dataset files: the shared project hub cache. Prepared
# eval data: its own cache (see scripts/prepare_olmes_data.py).
export HF_HUB_CACHE="$CKA_ROOT/.hf_cache/hub"
export HF_DATASETS_CACHE="$CKA_ROOT/data/eval/hf_datasets"
export HF_MODULES_CACHE="$CKA_ROOT/data/eval/hf_modules"
# IFEval tokenizes with NLTK and would otherwise download data mid-job.
export NLTK_DATA="$CKA_ROOT/data/eval/nltk_data"
unset _olmes_here _olmes_tar _olmes_dest _olmes_tmp
