#!/bin/zsh
# Check gemma.py against llama.cpp: every step on 6 tokens, then every layer on 600 tokens,
# which is longer than the 512-token sliding window.   ./test_gemma.sh [folder with gemma.py]
set -e
here=${0:A:h}; code=${1:-$here}; L=$here/llama.cpp-patched; py=~/mlx-env/bin/python
M=(~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-qat-GGUF/snapshots/*/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf)
tmp=$(mktemp -d); trap 'rm -rf $tmp' EXIT
mkdir $tmp/short $tmp/long
clang++ -w -O2 -std=c++17 $here/dump_reference.cpp -I$L/include -I$L/ggml/include -L$L/build/bin \
  -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o $tmp/dump
short=(2 818 5279 529 7001 563)       # <bos>The capital of France is
long=($(llama-tokenize -m $M[1] --ids --log-disable -p "$(cat $here/TENSOR_MAP.md)" 2>/dev/null | tr -d '[],'))
long=($long[1,600]); (( $#long == 600 ))
$tmp/dump $M[1] $tmp/short $short 2>/dev/null >&2
DUMP_ONLY=l_out DUMP_BATCH=8 $tmp/dump $M[1] $tmp/long $long 2>/dev/null >&2
fail=0
$py -B $code/test_gemma.py $M[1] $tmp/short all $short || fail=1
$py -B $code/test_gemma.py $M[1] $tmp/long 35 $long || fail=1
exit $fail
