# Activation of the Python environment "rd_upsampling". This file is sourced by all scripts.
# Adapt it if your environment has another name or location. The following are tried in this order:
#   1. a pyenv virtualenv named rd_upsampling (e.g. on a cluster)
#   2. a virtual environment $HOME/rd_upsampling or .venv in the repository
#   3. a conda environment named rd_upsampling

ENV_NAME=rd_upsampling
ACTIVATED=0

# 1. pyenv: activate the virtualenv through its activate script, which also works in SLURM jobs and
# other non-interactive shells where "pyenv activate" is not available.
PYENV_ENV="${PYENV_ROOT:-$HOME/.pyenv}/versions/$ENV_NAME"
if command -v pyenv >/dev/null 2>&1; then
    PYENV_ENV="$(pyenv root 2>/dev/null)/versions/$ENV_NAME"
fi
if [ -f "$PYENV_ENV/bin/activate" ]; then
    source "$PYENV_ENV/bin/activate"
    ACTIVATED=1
elif command -v pyenv >/dev/null 2>&1 && pyenv versions --bare 2>/dev/null | grep -qx "$ENV_NAME"; then
    export PYENV_VERSION="$ENV_NAME"
    ACTIVATED=1
fi

# 2. virtual environments
if [ "$ACTIVATED" -eq 0 ]; then
    for VENV in "$HOME/$ENV_NAME" ".venv"; do
        if [ -f "$VENV/bin/activate" ]; then
            source "$VENV/bin/activate"
            ACTIVATED=1
            break
        fi
    done
fi

# 3. conda
if [ "$ACTIVATED" -eq 0 ]; then
    for CONDA_SH in "${CONDA_EXE:+$(dirname "$CONDA_EXE")/../etc/profile.d/conda.sh}" \
                    "$HOME/anaconda3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh" \
                    "$HOME/miniforge3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh"; do
        if [ -n "$CONDA_SH" ] && [ -f "$CONDA_SH" ]; then
            source "$CONDA_SH"
            if conda activate "$ENV_NAME" 2>/dev/null; then
                ACTIVATED=1
                break
            fi
        fi
    done
fi

if [ "$ACTIVATED" -eq 0 ]; then
    echo "Warning: Python environment '$ENV_NAME' not found, see scripts/env.sh." >&2
    echo "Using: $(command -v python)" >&2
fi
