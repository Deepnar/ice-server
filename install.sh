#!/usr/bin/env bash
# Installs ICE on this computer:   curl -fsSL https://raw.githubusercontent.com/Deepnar/ice-server/main/install.sh | sh -s
#
# It needs Docker, an NVIDIA graphics card that Docker can use, and Ollama. It checks each and says what to do about what is missing;
# it installs none of them by itself. Answers can be given ahead: ICE_MODEL, ICE_BACKGROUND_MODEL, ICE_PORT, ICE_DIR.
[ -n "${BASH_VERSION:-}" ] || { command -v bash >/dev/null || { echo "ICE's installer needs bash."; exit 1; }; [ -f "$0" ] && exec bash "$0" "$@"; exec bash -c "$(cat)"; }
set -euo pipefail
DIR="${ICE_DIR:-$HOME/.ice}"; PORT="${ICE_PORT:-8000}"; OLLAMA="${ICE_OLLAMA_LOCAL:-http://localhost:11434}"
BACKGROUND="${ICE_BACKGROUND_MODEL:-gemma4:e4b}"; REPO="${ICE_REPO:-https://github.com/Deepnar/ice-server}"
here="$(cd "$(dirname "${BASH_SOURCE[0]:-/nowhere/x}")" 2>/dev/null && pwd || true)"
if [ -f "$here/compose.yml" ] && [ -z "${ICE_DIR:-}" ]; then DIR="$here"; fi
kept() { [ ! -f "$DIR/.env" ] || sed -n "s/^$1=//p" "$DIR/.env" | tail -1; }      # what an earlier install chose
MODEL="$(kept ICE_MODEL)"; MODEL="${MODEL:-${ICE_MODEL:-}}"
was="$(kept ICE_BACKGROUND_MODEL)"; BACKGROUND="${was:-$BACKGROUND}"; was="$(kept ICE_PORT)"; PORT="${was:-$PORT}"
missing=0
ok() { echo "  ok       $1"; }
no() { echo "  MISSING  $1"; echo "           do: $2"; missing=1; }

echo "Checking this computer"
if ! command -v docker >/dev/null; then no "Docker" "install it: https://docs.docker.com/engine/install/"
elif ! docker info >/dev/null 2>&1; then no "Docker is not running, or you may not use it" "start it; on Linux also: sudo usermod -aG docker \$USER, then log in again"
elif ! docker compose version >/dev/null 2>&1; then no "Docker Compose" "install the compose plugin: https://docs.docker.com/compose/install/"
else ok "Docker"; fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then no "an NVIDIA graphics card" "ICE needs one; if there is one, install its driver"
else
  card="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)"; size="${card##*, }"
  if [ "$size" -lt 11500 ]; then no "graphics memory: ${card%,*} has $((size / 1024)) GB" "ICE needs 12 GB or more"; else ok "${card%,*}, $((size / 1024)) GB"; fi
  if docker info 2>/dev/null | grep -qiE 'nvidia'; then ok "Docker can use the graphics card"
  else no "Docker cannot use the graphics card" "install the NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"; fi
fi
models=""
if tags="$(curl -fsS -m 5 "$OLLAMA/api/tags" 2>/dev/null)"; then
  models="$(printf '%s' "$tags" | grep -oE '"name":"[^"]+"' | cut -d'"' -f4 | sort -u)"; ok "Ollama, $(printf '%s\n' "$models" | grep -c .) models"
  if [ "$(uname)" = Linux ] && command -v ss >/dev/null && ! ss -ltnH 'sport = :11434' | awk '{print $4}' | grep -qvE '^(127\.0\.0\.1|\[::1\]):'; then
    no "Ollama only listens to this computer's own programs, not to Docker" "set OLLAMA_HOST=0.0.0.0 for it and restart it (keep your firewall on)"; fi
else no "Ollama" "install and start it: https://ollama.com/download"; fi
free="$(df -Pk "$HOME" | awk 'NR==2 {print int($4 / 1048576)}')"
if [ "$free" -lt 30 ]; then no "disk space: $free GB free" "ICE needs about 30 GB"; else ok "disk space"; fi
[ "$missing" = 0 ] || { echo; echo "Nothing was installed. Fix the lines above and run this again."; exit 1; }

have() { printf '%s\n' "$models" | grep -qxE "$(printf '%s' "$1" | sed 's/[.[\*^$/]/\\&/g')(:latest)?"; }
if [ -z "$MODEL" ]; then
  choices="$(printf '%s\n' "$models" | grep -vE 'embed' || true)"
  if [ -n "$choices" ] && { : < /dev/tty; } 2>/dev/null; then
    echo; echo "Which model should answer you?"; printf '%s\n' "$choices" | nl -w3 -s'  '
    read -r -p "Number: " pick < /dev/tty; MODEL="$(printf '%s\n' "$choices" | sed -n "${pick//[^0-9]/}p")"
  fi
  [ -n "$MODEL" ] || { echo "No model was chosen. Run again with ICE_MODEL=name (ollama list shows them)."; exit 1; }
fi
for m in "$MODEL" "$BACKGROUND"; do
  if ! have "$m"; then echo; echo "Getting $m through Ollama"; curl -fsS "$OLLAMA/api/pull" -d "{\"model\": \"$m\", \"stream\": false}" | grep -q success || { echo "Ollama could not get $m."; exit 1; }; fi
done

echo; echo "Getting ICE"
if [ "$DIR" = "$here" ]; then :
elif [ -d "$DIR/.git" ]; then git -C "$DIR" pull --ff-only
else git clone -q --depth 1 "$REPO" "$DIR"; fi
cd "$DIR"
if [ ! -f .env ]; then
  ( umask 077; { echo "# Written by install.sh. ICE's settings on this computer; keep it private."
    echo "ICE_DB_PASSWORD=$(od -An -tx1 -N24 /dev/urandom | tr -d ' \n')"; echo "ICE_MODEL=$MODEL"; echo "ICE_BACKGROUND_MODEL=$BACKGROUND"; echo "ICE_PORT=$PORT"
    [ -z "${ICE_PROJECT:-}" ] || echo "ICE_PROJECT=$ICE_PROJECT"; [ -z "${ICE_MODELS:-}" ] || echo "ICE_MODELS=$ICE_MODELS"; } > .env )
fi
mkdir -p "$HOME/.local/bin"; [ -n "${ICE_NO_LINK:-}" ] || ln -sf "$DIR/ice" "$HOME/.local/bin/ice"
docker compose build ice
./ice start; echo; ./ice doctor
echo; echo "Done. Open http://localhost:$PORT and say something, or type: ice open"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "(To use the ice command, add $HOME/.local/bin to your PATH.)" ;; esac
