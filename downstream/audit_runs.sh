#!/bin/bash
# audit every downstream run log on the cair server: steps reached, OOM skips, NaN, best dev
F=/home/spl-domain/puneeth_fastdata/downstream_runs
for log in $(find $F -name train.log | sort); do
  d=$(dirname $log); rel=${d#$F/}
  steps=$(grep -a -o -E '[0-9]+/[0-9]+ \[' $log | tail -1 | tr -d ' [')
  oom=$(grep -a -c 'CUDA out of memory' $log)
  nan=$(grep -a -c -i -E 'nan|inf loss' $log)
  ckpt=$(ls $d/*.ckpt 2>/dev/null | wc -l)
  printf '%-48s steps=%-12s oom=%-5s nan=%-4s ckpts=%s\n' "$rel" "$steps" "$oom" "$nan" "$ckpt"
done
