#!/usr/bin/env bash
set -u

run_probe() {
    local label=$1
    shift
    printf '\n[%s]\n' "$label"
    timeout 15s "$@" 2>&1 || printf 'probe_failed=%s\n' "$?"
}

run_probe identity id
run_probe partitions sinfo -o '%P|%a|%l|%D|%G|%C'
run_probe association sacctmgr -nP show assoc where user="$USER" \
    format=Cluster,Account,User,Partition,QOS,DefaultQOS
run_probe user sacctmgr -nP show user "$USER" withassoc \
    format=User,DefaultAccount,Account,Partition,QOS
run_probe qos sacctmgr -nP show qos ecsgpu \
    format=Name,MaxWall,MaxTRESPerUser,MaxTRESPU,MaxTRESPerJob,MaxJobsPU,MaxSubmitPU
run_probe a100 scontrol show partition a100 --oneliner
run_probe quad_h200 scontrol show partition quad_h200 --oneliner
run_probe dual_h200 scontrol show partition dual_h200 --oneliner
run_probe queue squeue -u "$USER" -o '%.18i|%.12P|%.32j|%.2t|%.10M|%.6D|%R'
run_probe home df -h "$HOME"
run_probe scratch df -h "/scratch/$USER"
