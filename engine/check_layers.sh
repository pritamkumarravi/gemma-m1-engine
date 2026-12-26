#!/bin/zsh
# Check the GPU layers against ../gemma.py:   ./check_layers.sh LAYERS
# Every step on 6 tokens at once, then 600 tokens in pieces of 7, which goes past the 512-token window.
# Both with a 32-bit cache, to a strict limit that shows real bugs, and with the 16-bit cache we use,
# whose rounding adds errors of up to about 1e-3.
# With more than one layer, the 600-token run compares only each layer's output.
here=${0:A:h}; layers=${1:?how many layers}; engine=${ENGINE:-$here/gemma}; py=~/mlx-env/bin/python
M=(~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-qat-GGUF/snapshots/*/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf)
tmp=$(mktemp -d); trap 'rm -rf $tmp' EXIT; mkdir $tmp/short $tmp/long
short=(2 818 5279 529 7001 563)       # <bos>The capital of France is
long=($(llama-tokenize -m $M[1] --ids --log-disable -p "$(cat $here/../TENSOR_MAP.md)" 2>/dev/null | tr -d '[],'))
long=($long[1,600]); (( $#long == 600 )) || { echo "could not make 600 tokens"; exit 1; }
own=$(( layers < 15 ? layers : 15 ))                      # layers 15-34 have no K and V results
every=$(( 2 + 7 * layers + 2 * own )); some=$every
all=$layers; (( layers == 35 )) && { all=all; every=$(( every + 2 )) }      # the final norm and the scores too
(( layers > 1 )) && { export DUMP_ONLY=l_out; some=$layers; }
fail=0
check() {                             # name, expected number of results, layers to compare, batch, tokens
  local dir=$tmp/$1 want=$2 compare=$3 batch=$4; shift 4
  $engine $M[1] dump $dir $layers $batch $* || { fail=1; return; }
  $py -B $here/../test_gemma.py $M[1] $dir $compare $* > $dir.txt || fail=1
  grep -E 'FAIL|compared' $dir.txt
  awk '/error/ {if ($NF+0 > w) w = $NF+0} END {printf "  worst error %.1e\n", w}' $dir.txt
  grep -q "^$want results compared" $dir.txt || { echo "  FAIL expected $want results"; fail=1; }
}
echo "32-bit cache"; export KV32=1 LIMIT=1e-4
DUMP_ONLY= check short $every $all 6 $short
check long $some $layers 7 $long
check long $some $layers 45 $long          # 32 + 13: the multiply for many tokens
echo "16-bit cache"; unset KV32; export LIMIT=3e-3
DUMP_ONLY= check short $every $all 6 $short
check long $some $layers 7 $long
(( fail )) && echo FAIL || echo PASS
exit $fail
