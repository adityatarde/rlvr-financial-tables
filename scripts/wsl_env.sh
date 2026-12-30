# Source this inside WSL before working on the project:
#   source scripts/wsl_env.sh
#
# Why: the repository lives on the Windows drive (/mnt/c) so it can be edited
# from Windows, but reading many small files or multi-gigabyte model weights
# across that boundary is slow. So the virtual environment, the model cache and
# training outputs live on WSL's own Linux disk instead.

export PATH="$HOME/.local/bin:$PATH"

# uv puts the project's virtual environment here instead of ./.venv
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/rlvr-financial-tables"
# uv cannot hard-link from its cache across filesystems; copy without warning
export UV_LINK_MODE=copy

# Hugging Face model and dataset downloads
export HF_HOME="$HOME/.cache/huggingface"

# Checkpoints and run logs (large, regenerable, never committed)
export RLVR_OUTPUT_DIR="$HOME/rlvr-outputs"
mkdir -p "$RLVR_OUTPUT_DIR"
