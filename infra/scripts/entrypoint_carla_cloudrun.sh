#!/usr/bin/env bash
set -euo pipefail

CARLA_ROOT="${CARLA_ROOT:-/home/carla}"
echo "[entrypoint] Launching CARLA headless Vulkan server on 127.0.0.1:${CARLA_PORT:-2000}..."

"${CARLA_ROOT}/CarlaUE4.sh" \
  -vulkan \
  -RenderOffScreen \
  -nosound \
  -quality-level=Low \
  -carla-rpc-port="${CARLA_PORT:-2000}" &

CARLA_PID=$!

# Wait up to 120s for CARLA RPC port before starting FastAPI UI
for i in $(seq 1 60); do
  if python3 -c "import socket; s=socket.socket(); s.settimeout(1); s.connect(('127.0.0.1', int('${CARLA_PORT:-2000}'))); s.close()" 2>/dev/null; then
    echo "[entrypoint] CARLA server ready after $((i*2))s."
    break
  fi
  if ! kill -0 "$CARLA_PID" 2>/dev/null; then
    echo "[entrypoint] CARLA exited prematurely; falling back to replay_kinematic mode."
    export SIM_BACKEND=replay_kinematic
    break
  fi
  sleep 2
done

exec uvicorn inference.app_ui:app --host 0.0.0.0 --port "${PORT:-8080}" --ws-ping-interval 20 --ws-ping-timeout 20
