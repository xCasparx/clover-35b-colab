#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  Clover 一键启动：SSH 隧道（自动重连）+ 本地界面 + 独立窗口
# ─────────────────────────────────────────────────────────────
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1

SESSION="${COLAB_SESSION:-clover}"
LOCAL_PORT="${CLOVER_LOCAL_PORT:-8080}"   # 本机端口（界面连这个）
REMOTE_PORT="${CLOVER_REMOTE_PORT:-8888}" # Colab 上 llama-server 的端口（8080 被 Colab 自己占了）
UI_PORT="${CLOVER_UI_PORT:-8787}"     # 界面端口
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

# 本地代理会拦 colab.dev 的 WebSocket：把 colab 的运行时域名排除掉，其余照走代理
export NO_PROXY="127.0.0.1,localhost,::1,colab.dev,.colab.dev,prod.r.colab.dev"
export no_proxy="$NO_PROXY"

# ProxyCommand 用绝对路径的 python 入口，避开 colab 包装脚本的环境问题
COLAB_PY="${COLAB_PY:-$HOME/.local/share/uv/tools/google-colab-cli/bin/python}"
if [ ! -x "$COLAB_PY" ]; then COLAB_PY="$(command -v python3)"; fi
PROXY_CMD="exec $COLAB_PY -m colab_cli.cli ssh --proxy-mode -s $SESSION"

c_gray='\033[0;90m'; c_ok='\033[0;32m'; c_warn='\033[0;33m'; c_pur='\033[0;35m'; c_off='\033[0m'
say() { printf "${c_pur}◆${c_off} %s\n" "$*"; }
dim() { printf "${c_gray}  %s${c_off}\n" "$*"; }

# ── 1. 隧道守护（断了自动重连，网络不稳就靠它） ─────────────
tunnel_loop() {
  while :; do
    ssh -N \
      -o ProxyCommand="$PROXY_CMD" \
      -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null \
      -o LogLevel=ERROR \
      -o ExitOnForwardFailure=yes \
      -o ServerAliveInterval=10 \
      -o ServerAliveCountMax=2 \
      -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" \
      root@colab-runtime
    echo "[tunnel] 断开，3 秒后重连…" >&2
    sleep 3
  done
}

if curl -s --max-time 2 "http://127.0.0.1:$LOCAL_PORT/health" >/dev/null 2>&1; then
  say "检测到已有隧道（:$LOCAL_PORT → :$REMOTE_PORT），复用"
else
  say "建立 SSH 隧道 → Colab 会话 '$SESSION'"
  tunnel_loop & TUNNEL_PID=$!
  for i in $(seq 1 40); do
    sleep 1
    if curl -s --max-time 2 "http://127.0.0.1:$LOCAL_PORT/health" >/dev/null 2>&1; then break; fi
    if [ $((i % 10)) -eq 0 ]; then dim "等待隧道… ${i}s"; fi
  done
  if curl -s --max-time 2 "http://127.0.0.1:$LOCAL_PORT/health" >/dev/null 2>&1; then
    printf "${c_ok}  ✓${c_off} 隧道已通\n"
  else
    printf "${c_warn}  !${c_off} 隧道暂未连通（界面仍会打开，并在后台持续重连）\n"
  fi
fi

# ── 2. 本地壳 ───────────────────────────────────────────────
if lsof -nP -iTCP:"$UI_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  say "界面已在 :$UI_PORT 运行"
else
  say "启动本地界面 :$UI_PORT"
  python3 server.py --port "$UI_PORT" --upstream "http://127.0.0.1:$LOCAL_PORT" &
  SHELL_PID=$!
  sleep 1
fi

URL="http://127.0.0.1:$UI_PORT"

# ── 3. 独立窗口（Chrome app 模式，像原生应用） ──────────────
open_window() {
  if [ -d "/Applications/Google Chrome.app" ]; then
    open -na "Google Chrome" --args --app="$URL" --window-size=1440,900 2>/dev/null
  elif [ -d "/Applications/Arc.app" ]; then
    open -na "Arc" --args --app="$URL" 2>/dev/null || open "$URL"
  elif [ -d "/Applications/Microsoft Edge.app" ]; then
    open -na "Microsoft Edge" --args --app="$URL" --window-size=1440,900 2>/dev/null
  else
    open "$URL"
  fi
}
open_window
printf "\n  ${c_gray}地址${c_off}  %s\n" "$URL"
printf "  ${c_gray}会话${c_off}  %s   ${c_gray}Ctrl+C 退出${c_off}\n\n" "$SESSION"

cleanup() {
  echo
  say "收工"
  [ -n "${TUNNEL_PID:-}" ] && kill "$TUNNEL_PID" 2>/dev/null
  pkill -f "colab ssh --proxy-mode -s $SESSION" 2>/dev/null
  [ -n "${SHELL_PID:-}" ] && kill "$SHELL_PID" 2>/dev/null
  exit 0
}
trap cleanup INT TERM

wait
