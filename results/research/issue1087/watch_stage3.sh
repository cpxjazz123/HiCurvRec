#!/bin/bash
set -u
SID=results/stage2_RQ-VAE/_runs/stage2_b5747115b60b41f49881153a3f38edb9/TIGER_2018_graphm4_v1_l3bias_rq/result/item_sids.json
for i in $(seq 120); do
  out=$(mcp__stage3_status --item-sids "$SID" 2>/dev/null)
  st=$(printf '%s' "$out" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null)
  echo "$(date +%T) ${st:-EMPTY}"
  case "$st" in finished|completed|failed|refused|error) exit 0;; esac
  sleep 30
done
