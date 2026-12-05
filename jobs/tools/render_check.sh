#!/bin/bash
# Screenshot a viewer page with a real GPU (WebGL / Spark). Run inside a GPU job, e.g.
#   srun -p main --gres=gpu:nvidia_h200_1g.18gb:1 --cpus-per-task=12 --mem=128G -t 00:20:00 \
#       bash $WORK/jobs/tools/render_check.sh "<url> <out.png> [waitMs] [WxH]" ...
# Each argument is one quoted "url out.png waitMs WxH" spec; all are shot in one browser session.
CH=/projects/hpc/radub/comfy/probe_seq13/pw/browsers/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell
NODE=$(ls -d /home/radub/.vscode-server/cli/servers/*/server/node | while read n; do echo "$($n --version) $n"; done | sort -V | tail -1 | cut -d' ' -f2)
DIR=$(dirname "$0")
echo "host $(hostname), GPU $CUDA_VISIBLE_DEVICES, node $($NODE --version)"
$CH --no-sandbox --remote-debugging-port=9333 --ignore-gpu-blocklist --enable-gpu --use-gl=angle --use-angle=${ANGLE:-vulkan} \
    --enable-features=Vulkan --enable-unsafe-webgpu --window-size=1400,850 about:blank 2>${CHROME_LOG:-/dev/null} &
CHPID=$!
until curl -s 127.0.0.1:9333/json/version >/dev/null; do sleep 0.5; done
for spec in "$@"; do
    read -r url out wait size <<< "$spec"
    timeout 300 $NODE $DIR/cdp_shot.mjs "$url" "$out" "${wait:-20000}" "${size:-1400x850}"
done
kill $CHPID
