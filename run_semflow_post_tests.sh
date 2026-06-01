#!/usr/bin/env bash

cd /home/lyz/SemFlow
mkdir -p results
unset LD_LIBRARY_PATH

CKPT="work_dirs/semflow_massroad_backups/checkpoint-22140_backup/model.safetensors"
CONFIG="configs/massroad.yaml"
GPU=1
TH=0.35
STEP=5

echo "===== Test 1: min_area=64 close=1 open=0 ====="
CUDA_VISIBLE_DEVICES=${GPU} python3 eval_semflow_massroad_post.py --config ${CONFIG} --ckpt ${CKPT} --rgb_thresh ${TH} --valstep ${STEP} --postprocess --min_area 64 --close_iter 1 --open_iter 0 2>&1 | tee results/semflow_post_min64_close1_open0.txt

echo "===== Test 2: min_area=128 close=0 open=0 ====="
CUDA_VISIBLE_DEVICES=${GPU} python3 eval_semflow_massroad_post.py --config ${CONFIG} --ckpt ${CKPT} --rgb_thresh ${TH} --valstep ${STEP} --postprocess --min_area 128 --close_iter 0 --open_iter 0 2>&1 | tee results/semflow_post_min128_close0_open0.txt

echo "===== Test 3: min_area=64 close=1 open=1 ====="
CUDA_VISIBLE_DEVICES=${GPU} python3 eval_semflow_massroad_post.py --config ${CONFIG} --ckpt ${CKPT} --rgb_thresh ${TH} --valstep ${STEP} --postprocess --min_area 64 --close_iter 1 --open_iter 1 2>&1 | tee results/semflow_post_min64_close1_open1.txt

echo "===== Summary ====="
grep -E "Road IoU|mIoU|F1|Precision|Recall|Accuracy" results/semflow_post_*.txt