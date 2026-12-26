#!/bin/zsh
# Kernels that run at the same time must not use each other's results. Check that every score is
# identical, bit for bit, with overlap on and off: a 700-token prompt, then 24 tokens, three times.
here=${0:A:h}; engine=${ENGINE:-$here/gemma}
M=(~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-qat-GGUF/snapshots/*/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf)
tmp=$(mktemp -d); trap 'rm -rf $tmp' EXIT
ids=($(llama-tokenize -m $M[1] --ids --log-disable -p "$(cat $here/../TENSOR_MAP.md)" 2>/dev/null | tr -d '[],')); ids=($ids[1,700])
SERIAL=1 SCORES=$tmp/serial $engine $M[1] ids 24 $ids >/dev/null 2>&1
[[ $(stat -f %z $tmp/serial) == $(( 24 * 262144 * 4 )) ]] || { echo "FAIL the engine did not finish"; exit 1; }
for i in 1 2 3; do
  SCORES=$tmp/overlap $engine $M[1] ids 24 $ids >/dev/null 2>&1
  cmp -s $tmp/serial $tmp/overlap || { echo "FAIL scores differ in run $i"; exit 1; }
done
echo "OK   6.3 million scores identical in 3 runs"
