#!/bin/bash
set -ex
export DEBIAN_FRONTEND=noninteractive
sudo apt-get install -y -q python3.12 python3.12-venv python3.12-dev
V=/mnt/work/venv312-sgl
[ -d $V ] || python3.12 -m venv $V
$V/bin/pip install -q -U pip
cat > /mnt/work/sgl-setup/constraints.txt <<'C'
jax==0.10.2
jaxlib==0.10.2
flax==0.12.4
C
$V/bin/pip install -c /mnt/work/sgl-setup/constraints.txt 'sglang-jax[tpu] @ git+https://github.com/sgl-project/sglang-jax@v0.1.0rc0#subdirectory=python' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
$V/bin/pip install -c /mnt/work/sgl-setup/constraints.txt google-tunix==0.1.7 qwix==0.1.8 optax orbax-checkpoint pyyaml math-verify
$V/bin/pip list 2>/dev/null | grep -iE '^(jax|jaxlib|flax|google-tunix|qwix|transformers|tokenizers|sglang-jax|libtpu|numpy|datasets|huggingface.hub) '
$V/bin/python -c 'from tunix.generate import sglang_jax_sampler; print("TUNIX_SGLANG_IMPORT_OK")'
echo SETUP_DONE
