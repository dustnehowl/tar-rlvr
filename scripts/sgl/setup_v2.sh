#!/bin/bash
# Separate env for tunix main (vanilla_v2 rollout engine). Does not touch venv311 or venv312-sgl.
set -ex
# tunix main builds a small C++ extension (nanobind), so it needs a compiler
export DEBIAN_FRONTEND=noninteractive
sudo apt-get install -y -q g++
V=/mnt/work/venv312-v2
D=/mnt/work/sgl-setup
[ -d $V ] || python3.12 -m venv $V
$V/bin/pip install -q -U pip
# vanilla_v2's TPU kernel (tokamax.ops.ragged_paged_attention) first ships in tokamax 0.0.17, which needs jax>=0.11.1.
# The HF stack is pinned to match venv312-sgl so both benchmarks tokenize identically.
cat > $D/constraints_v2.txt <<'C'
jax==0.11.2
jaxlib==0.11.2
tokamax==0.0.17
transformers==4.57.6
tokenizers==0.22.2
huggingface-hub==0.34.6
datasets==4.0.0
numpy==2.2.6
flax==0.12.12
C
$V/bin/pip install -q -c $D/constraints_v2.txt 'jax[tpu]==0.11.2' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
$V/bin/pip install -q -c $D/constraints_v2.txt 'google-tunix @ git+https://github.com/google/tunix@b73daf8' tokamax transformers tokenizers huggingface-hub datasets numpy flax qwix==0.1.8 optax orbax-checkpoint pyyaml math-verify
$V/bin/pip list 2>/dev/null | grep -iE '^(jax|jaxlib|flax|google-tunix|qwix|transformers|tokenizers|tokamax|libtpu|numpy|datasets|huggingface.hub) '
JAX_PLATFORMS=cpu $V/bin/python -c 'from tunix.experimental.rollout import vanilla_rollout; from tunix.models import paged_attention; from tokamax import ops; print("V2_IMPORT_OK", hasattr(ops, "ragged_paged_attention"))'
echo SETUP_DONE
