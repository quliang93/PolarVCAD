#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
#export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1


torchrun \
    --nnodes=1 \
    --nproc_per_node=6 \
    train_ddp.py