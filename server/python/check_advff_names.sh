#!/bin/bash
cd /mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp/advff_all/adv_ff || exit 1
for d in inswap simswap ff_mcnet ff_reliablefs; do
  total=$(ls "$d"/*.mp4 2>/dev/null | wc -l)
  plain=$(ls "$d"/*.mp4 2>/dev/null | grep -cvE 'enhance|mask|blend|deepfake|swap|_f[0-9]|lip')
  echo "$d total=$total plain_suffix=$plain"
done
echo '--- sample plain names inswap:'
ls inswap | grep -vE 'enhance' | head -8
echo '--- sample names ff_mcnet:'
ls ff_mcnet | head -8
echo '--- sample names ff_reliablefs:'
ls ff_reliablefs | head -8
