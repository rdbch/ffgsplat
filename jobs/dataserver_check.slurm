#!/bin/bash
#SBATCH --job-name=dataserver_check
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --time=00:10:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Checks that the data server (//10.129.3.152/data_rbch, rclone remote "dataserver") can be
# FUSE-mounted from a compute node and seen inside the container. Read-only, writes nothing.
export WORK=/projects/hpc/radub
MNT=$WORK/data_server
CACHE=/tmp/rclone_$SLURM_JOB_ID

echo "== $(hostname) $(date)"
ls -l /dev/fuse; which fusermount3
timeout 5 bash -c '</dev/tcp/10.129.3.152/445' && echo "port 445 reachable" || echo "port 445 NOT reachable"
df -h /tmp | tail -1

mkdir -p $MNT
~/bin/rclone mount dataserver:data_rbch $MNT --daemon --read-only \
    --vfs-cache-mode full --cache-dir $CACHE --dir-cache-time 1h || { echo "mount failed"; exit 1; }
trap "fusermount3 -u $MNT; rm -rf $CACHE" EXIT

df -h $MNT | tail -1
ls $MNT | head
echo "== read 20 DL3DV PNGs"
D=$(find $MNT/DL3DV -maxdepth 6 -name '*.png' -print -quit 2>/dev/null | xargs -r dirname)
echo "dir: $D"
if [ -n "$D" ]; then
    time (ls $D/*.png | head -20 | xargs cat > /dev/null)
    echo "== second read (cached)"
    time (ls $D/*.png | head -20 | xargs cat > /dev/null)
fi
echo "== inside container"
apptainer exec --bind /projects/hpc/radub $WORK/images/ffgsplat.sif ls $MNT | head -3
echo "== done $(date)"
