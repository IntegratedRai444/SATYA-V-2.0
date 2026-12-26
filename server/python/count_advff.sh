#!/bin/bash
cd /mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp/advff_all/adv_ff 2>/dev/null || exit 1
for d in */; do
  n=$(find "$d" -name '*.mp4' 2>/dev/null | wc -l)
  echo "$d $n"
done
