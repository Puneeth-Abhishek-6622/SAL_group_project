#!/usr/bin/env bash
# Parallel ranged download with per-part resume/retry and size (+ optional md5) verification.
# Usage: pdl.sh URL OUTFILE [PARTS=8] [MD5]
set -euo pipefail
url=$1; out=$2; parts=${3:-8}; md5=${4:-}
size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
[[ -n "$size" && "$size" -gt 0 ]] || { echo "cannot determine size of $url"; exit 1; }
if [[ -f "$out" && "$(stat -c %s "$out")" == "$size" ]]; then echo "OK $out (already complete)"; exit 0; fi
tmp="$out.parts"; mkdir -p "$tmp"
chunk=$(( (size + parts - 1) / parts ))
pids=()
for i in $(seq 0 $((parts - 1))); do
  s=$(( i * chunk )); e=$(( s + chunk - 1 )); (( e >= size )) && e=$(( size - 1 ))
  want=$(( e - s + 1 )); f="$tmp/$i"
  (
    for try in $(seq 1 50); do
      have=$( [[ -f "$f" ]] && stat -c %s "$f" || echo 0 )
      (( have >= want )) && exit 0
      curl -sL --max-time 1800 -r "$(( s + have ))-$e" "$url" >> "$f" || true
    done
    echo "part $i failed"; exit 1
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cat $(for i in $(seq 0 $((parts - 1))); do echo "$tmp/$i"; done) > "$out"
got=$(stat -c %s "$out"); [[ "$got" == "$size" ]] || { echo "size mismatch $got != $size"; exit 1; }
if [[ -n "$md5" ]]; then
  [[ "$(md5sum "$out" | cut -d' ' -f1)" == "$md5" ]] || { echo "md5 mismatch for $out"; exit 1; }
fi
rm -rf "$tmp"
echo "OK $out ($size bytes${md5:+, md5 verified})"
