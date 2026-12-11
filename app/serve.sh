#!/bin/bash
# 启动一体化服务（Colab 端）。用法：bash app/serve.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${CLOVER_PORT:-8889}"
LOG="${CLOVER_LOG:-/content/server.log}"

pkill -f bd_server.py 2>/dev/null
pkill -x bd 2>/dev/null
pkill -x llama-server 2>/dev/null
sleep 1

cd "$HERE" || exit 1
nohup python3 bd_server.py > "$LOG" 2>&1 &
echo "启动中，日志：$LOG"

for i in $(seq 1 20); do
  sleep 1
  if curl -s --max-time 1 "http://127.0.0.1:$PORT/api/health" > /dev/null 2>&1; then
    echo "就绪："
    curl -s "http://127.0.0.1:$PORT/api/health"
    echo
    exit 0
  fi
done
echo "未就绪，看日志：$LOG"
tail -20 "$LOG" 2>/dev/null
exit 1
