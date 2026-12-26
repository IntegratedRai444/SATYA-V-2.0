#!/bin/bash
cd /mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp/advff_all/adv_ff || exit 1
for d in inswap simswap ff_mcnet ff_reliablefs; do
  echo "=== $d"
  ls "$d" | sed -E 's/^[0-9]+_[0-9]+_?//; s/\.mp4$//' | sort | uniq -c | sort -rn | head -10
done
