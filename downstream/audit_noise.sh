#!/bin/bash
# list run dirs on this server whose noise tests (awgn20/10/5/0) are missing or have no metric
F=/home/spl-domain/puneeth_fastdata/downstream_runs
N=/mnt/storage/puneeth/sal_project_experiments/downstream/results_noise
for log in $(find $F -name train.log | sort); do
  rel=$(dirname $log); rel=${rel#$F/}
  miss=""
  for s in 20 10 5 0; do
    grep -q -i -E "(per|wer|acc):" $N/$rel/awgn$s.txt 2>/dev/null || miss="$miss $s"
  done
  [[ -n $miss ]] && echo "$rel missing:$miss"
done
echo "audit done"
