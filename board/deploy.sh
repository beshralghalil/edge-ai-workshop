#!/usr/bin/env bash
# Deploy the board server to the ROCK 5C:   BOARD=<ssh name> board/deploy.sh
#
# Everything goes to /data/workshop/clearroom on the board; nothing else there is touched:
#   app/          the code, models and clip (overwritten on every deploy)
#   config.yaml   the board's own settings, created on the first deploy with a random instructor key
#                 (edit it there: the key must not end up in the public repo)
#   data/         models uploaded by students
# The server listens on port 8554, which the board's firewall already allows; the firewall is not changed.
set -euo pipefail
BOARD=${BOARD:?usage: BOARD=<ssh name of the board> board/deploy.sh}
DEST=/data/workshop/clearroom
IMAGE=${IMAGE:-localhost/edgeai-board:latest}   # Python 3.12 + RKNN-Toolkit-Lite2 + FastAPI (board/Containerfile)
cd "$(dirname "$0")/.."

# Rockchip's runtime has a licence of its own, so it is not in the repository. Same version as the compiler (pyproject.toml).
LIB=board/runtime/librknnrt.so
if [ ! -f $LIB ]; then
  mkdir -p board/runtime
  curl -fL -o $LIB.part https://github.com/airockchip/rknn-toolkit2/raw/v2.5.0/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
  echo "4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0  $LIB.part" | sha256sum -c --quiet
  mv $LIB.part $LIB
fi
BACKUP=media/hospital.mp4                       # optional, see media/ATTRIBUTION.md
[ -f $BACKUP ] || { echo "no $BACKUP: the live view will have no backup video"; BACKUP=; }

ssh "$BOARD" "mkdir -p $DEST/app $DEST/data"
# tar over ssh: the board image has no rsync
tar czf - --exclude '__pycache__' --exclude 'config.mock.yaml' \
    board notebooks/common/helpers.py models media/images media/val media/test media/clip.mp4 $BACKUP media/milestones.json | ssh "$BOARD" "tar xzf - -C $DEST/app"

ssh "$BOARD" DEST="$DEST" IMAGE="$IMAGE" bash -s <<'REMOTE'
set -euo pipefail
cd "$DEST"
if [ ! -f config.yaml ]; then
  key=$(head -c 18 /dev/urandom | base64 | tr -d '/+=')
  sed -e "s/^instructor_key: CHANGE-ME/instructor_key: $key/" -e "s#^data_dir: .*#data_dir: $DEST/data#" \
      app/board/config.yaml > config.yaml
  echo "created $DEST/config.yaml with a new instructor key"
fi
if ! sudo podman image exists "$IMAGE"; then      # first time only, needs internet on the board (~5 min)
  sudo podman build -t "$IMAGE" -f app/board/Containerfile app
fi
sudo podman rm -f clearroom >/dev/null 2>&1 || true
sudo podman run -d --name clearroom --restart=always --privileged --network host \
  -v "$DEST":"$DEST" -v "$DEST/app":/app:ro \
  -v /sys/kernel/debug:/sys/kernel/debug -v /etc/os-release:/host/os-release:ro \
  "$IMAGE" python -m board.server --config "$DEST/config.yaml" >/dev/null
port=$(awk '/^port:/ {print $2}' config.yaml)
for _ in $(seq 20); do curl -s -m 2 "localhost:$port/info" >/dev/null && break; sleep 1; done
sudo podman logs --tail 5 clearroom
curl -s -m 5 "localhost:$port/info" >/dev/null && echo "board server is up on :$port"
REMOTE
