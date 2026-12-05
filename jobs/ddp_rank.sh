#!/bin/bash
# Per-rank wrapper for `torchrun --no-python`: pins this rank to one GPU / MIG
# slice (CUDA enumerates only one MIG instance per process, so the usual
# cuda:LOCAL_RANK doesn't work), then runs the given command.
# Expects ALL_GPUS = the job's comma-separated CUDA_VISIBLE_DEVICES.
IFS=, read -ra GPUS <<< "$ALL_GPUS"
export CUDA_VISIBLE_DEVICES=${GPUS[$LOCAL_RANK]}
exec "$@"
