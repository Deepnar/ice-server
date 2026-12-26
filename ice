#!/usr/bin/env bash
# The ice command: start, stop, look after and move this computer's ICE.
set -euo pipefail
HOME_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
FROM="$PWD"; cd "$HOME_DIR"
[ -f .env ] || { echo "ICE is not set up here yet. Run: $HOME_DIR/install.sh" >&2; exit 1; }
value() { sed -n "s/^$1=//p" .env | tail -1; }
PORT="$(value ICE_PORT)"; URL="http://localhost:${PORT:-8000}"
compose() { docker compose "$@"; }

ready() {  # wait until ICE answers; say what it is doing meanwhile
  local last="" line
  for _ in $(seq 1 1800); do
    curl -fsS -m 3 "$URL/health" >/dev/null 2>&1 && return 0
    [ "$(compose ps -a --format '{{.State}}' ice 2>/dev/null)" = "exited" ] && break
    line="$(compose logs --no-log-prefix --tail 40 ice 2>/dev/null | grep -E '^ICE: |downloading$' | tail -1 || true)"
    [ -n "$line" ] && [ "$line" != "$last" ] && echo "  $line" && last="$line"
    sleep 2
  done
  echo "ICE did not start. Its last lines:" >&2; compose logs --tail 15 ice >&2; return 1
}

doctor() {
  local reply
  reply="$(curl -fsS -m 60 "$URL/doctor")" || { echo "ICE does not answer at $URL. Try: ice start"; return 1; }
  printf '%s' "$reply" | compose exec -T ice python -c '
import json, sys
d = json.load(sys.stdin)
for r in d["checks"]:
    print(("  ok       " if r["ok"] else "  MISSING  ") + r["name"] + ": " + r["found"] + ("" if r["ok"] else "\n           do: " + r["do"]))
sys.exit(not d["ok"])'
}

backup() {
  local at file; at="$(date +%Y-%m-%d_%H%M%S)"; file="${1:-$HOME_DIR/backups/ice_$at.dump}"
  mkdir -p "$(dirname "$file")"
  ( umask 077; compose exec -T db pg_dump -U ice -d ice -Fc > "$file.part" )
  compose exec -T db pg_restore --list < "$file.part" >/dev/null || { rm -f "$file.part"; echo "The backup could not be read back; nothing was kept." >&2; return 1; }
  mv "$file.part" "$file"; echo "Saved: $file ($(du -h "$file" | cut -f1))"
}

restore() {
  local file="${1:-}" answer
  [ -f "$file" ] || { echo "Which backup? ice restore FILE" >&2; return 1; }
  compose exec -T db pg_restore --list < "$file" >/dev/null || { echo "$file is not an ICE backup." >&2; return 1; }
  if [ "${2:-}" != "--yes" ]; then
    read -r -p "This replaces every memory ICE has now with the ones in $file. Type yes to go on: " answer
    [ "$answer" = "yes" ] || { echo "Nothing was changed."; return 1; }
  fi
  echo "First, a backup of what is there now:"; backup
  compose stop ice
  compose exec -T db psql -q -U ice -d postgres -c "DROP DATABASE IF EXISTS ice_before" -c "ALTER DATABASE ice RENAME TO ice_before" -c "CREATE DATABASE ice"
  if compose exec -T db pg_restore -U ice -d ice --exit-on-error < "$file"; then
    compose exec -T db psql -q -U ice -d postgres -c "DROP DATABASE ice_before"
    compose up -d ice; ready; echo "Restored."
  else
    compose exec -T db psql -q -U ice -d postgres -c "DROP DATABASE ice" -c "ALTER DATABASE ice_before RENAME TO ice"
    compose up -d ice; echo "The backup could not be restored; everything is as it was." >&2; return 1
  fi
}

update() {
  backup
  if [ -d .git ]; then git pull --ff-only; fi
  compose build ice; compose up -d; ready; doctor
}

# Coding agents: each is told ICE's address by its own command, for all projects, and gets a short note on when to use it.
AGENTS="claude codex opencode pi"
known() {  # what an agent says about ICE now; empty when it is not connected
  case "$1" in
    claude) claude mcp get ice 2>/dev/null | grep -E '^ +URL:' ;;
    codex) codex mcp get ice 2>/dev/null | grep -E '^ +url:' ;;
    opencode) grep -sE -A4 '"ice"' "${XDG_CONFIG_HOME:-$HOME/.config}"/opencode/opencode.json* | grep -E '/mcp"' ;;
    pi) pi mcp list 2>/dev/null | grep -E '^ *ice\b' ;;
  esac || true
}
skill_at() { if [ "$1" = claude ]; then echo "${CLAUDE_CONFIG_DIR:-$HOME/.claude}/skills/ice"; else echo "$HOME/.agents/skills/ice"; fi; }

# All four can also tell ICE by themselves what is said to them. Claude Code and Codex by a hook, in a settings file that holds the person's own things too;
# OpenCode (from version 2) and Pi by a small extension, a file of its own.
own_file() { case "$1" in opencode | pi) ;; *) return 1 ;; esac; }
hooks_in() { case "$1" in claude) echo "${CLAUDE_CONFIG_DIR:-$HOME/.claude}/settings.json" ;; codex) echo "${CODEX_HOME:-$HOME/.codex}/hooks.json" ;; pi) echo "${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/extensions/ice.js" ;;
  opencode) case "$(opencode --version 2>/dev/null)" in 0.* | 1.* | v0.* | v1.* | *" v0."* | *" v1."*) ;; *) echo "${XDG_CONFIG_HOME:-$HOME/.config}/opencode/plugins/ice.js" ;; esac ;; esac; }
hook() {  # hook AGENT [SCRIPT]: put ICE's hook into its settings, or take it out. ICE writes the new file; the old one stays when anything is wrong
  local file new; file="$(hooks_in "$1")"; [ -n "$file" ] || return 0
  if own_file "$1"; then
    [ ! -f "$file" ] || grep -q 'Put here by `ice connect`' "$file" || { [ -z "${2:-}" ]; return; }     # someone's own ice.js
    [ -n "${2:-}" ] || { rm -f "$file"; return 0; }
    mkdir -p "$(dirname "$file")" && sed "s|ICE_URL|$URL|" "src/mcp/skill/ice-$1.js" > "$file"; return
  fi
  [ -f "$file" ] || { [ -n "${2:-}" ] || return 0; mkdir -p "$(dirname "$file")"; }
  if [ -f "$file" ]; then new="$(cat "$file")"; else new=""; fi
  new="$(printf '%s\n%s' "${2:-}" "$new" | curl -fsS -m 10 -X POST --data-binary @- "$URL/agents/hooks")" && [ -n "$new" ] || return 1
  [ ! -f "$file" ] || cp -p "$file" "$file.before-ice"
  printf '%s\n' "$new" > "$file"
}

connect() {
  local agent at done=0 found="" said keep=1 keeping=""
  if [ "${1:-}" = "--only-ask" ]; then keep=""; shift; fi
  for agent in ${@:-$AGENTS}; do
    case " $AGENTS " in *" $agent "*) ;; *) echo "ICE can connect: $AGENTS. For any other agent, give it this address as an MCP server (streamable HTTP): $URL/mcp" >&2; return 1 ;; esac
    command -v "$agent" >/dev/null 2>&1 && found="$found $agent" || { [ $# -eq 0 ] || echo "  $agent is not installed here."; }
  done
  [ -n "$found" ] || [ $# -eq 0 ] || return 1
  [ -n "$found" ] || { echo "No coding agent found ($AGENTS). For any other, the address is $URL/mcp (streamable HTTP)."; return 1; }
  for agent in $found; do
    said="$(known "$agent")"
    if [ -n "$said" ] && ! grep -qF "$URL/mcp" <<<"$said"; then
      echo "  $agent: has something else named \"ice\" (${said#"${said%%[! ]*}"}). Nothing was changed. To replace it: ice disconnect $agent, then ice connect $agent"; continue
    fi
    if [ -z "$said" ]; then
      case "$agent" in
        claude) said="$(claude mcp add --transport http --scope user ice "$URL/mcp" 2>&1)" ;;
        codex) said="$(codex mcp add ice --url "$URL/mcp" 2>&1)" ;;
        opencode) said="$(opencode mcp add ice --url "$URL/mcp" --global 2>&1)" ;;
        pi) said="$(pi mcp add ice --url "$URL/mcp" 2>&1)" ;;
      esac || { echo "  $agent: could not be connected. It said: $said"; continue; }
    fi
    at="$(skill_at "$agent")"; mkdir -p "$at"; cp src/mcp/skill/ice/SKILL.md "$at/SKILL.md"
    echo "  $agent: connected. It asks ICE by itself when it needs to; new sessions have it."; done=1
    [ -n "$(hooks_in "$agent")" ] || continue
    if [ -z "$keep" ]; then hook "$agent" || true; own_file "$agent" || rm -f "$at/ice-hook.sh"; continue; fi
    own_file "$agent" || sed "s|ICE_URL|$URL|" src/mcp/skill/ice-hook.sh > "$at/ice-hook.sh"
    if hook "$agent" "$at/ice-hook.sh"; then keeping="$keeping $agent"; else echo "  $agent: its sessions are not kept, because $(hooks_in "$agent") could not be changed. Is ICE running? (ice start)"; fi
  done
  if [ -n "$keeping" ]; then
    echo "What you say to$keeping from now on, and the final answers, are kept in ICE on this computer, by project. To be asked only: ice connect --only-ask"
    case "$keeping" in *codex*) echo "Codex wants your yes for this once: open codex, type /hooks, and allow the two of ICE." ;; esac
  fi
  [ "$done" = 0 ] || echo "To take ICE out again: ice disconnect"
}

disconnect() {
  local agent at keep="" file
  for agent in ${@:-$AGENTS}; do
    command -v "$agent" >/dev/null 2>&1 || continue
    [ -n "$(known "$agent")" ] || continue
    hook "$agent" || echo "  $agent: ICE's hook could not be taken out of $(hooks_in "$agent"). Start ICE and do this again, or delete the entries that end in ice-hook.sh there."
    case "$agent" in
      claude) claude mcp remove --scope user ice ;;
      codex) codex mcp remove ice ;;
      pi) pi mcp remove ice ;;
      opencode) for file in "${XDG_CONFIG_HOME:-$HOME/.config}"/opencode/opencode.json*; do [ -f "$file" ] && echo "  opencode has no command for it: delete the \"ice\" entry under \"mcp\" in $file"; done ;;
    esac || echo "  $agent: could not be changed"
  done
  [ -n "$(known claude)" ] || rm -rf "$(skill_at claude)"
  for agent in codex opencode pi; do command -v "$agent" >/dev/null 2>&1 && [ -n "$(known "$agent")" ] && keep=1; done
  [ -n "$keep" ] || rm -rf "$(skill_at codex)"
}

CODE=compose.override.yml; MADE="# Made by 'ice code': folders of code ICE may read, never change."
code_folders() { [ ! -f "$CODE" ] || sed -n 's/^ *# folder: //p' "$CODE"; }
code_write() {  # the folders, one a line, on standard input
  local folder quoted folders; folders="$(sort -u | sed '/^$/d')"
  if [ -z "$folders" ]; then rm -f "$CODE"; return; fi
  { printf '%s\nservices:\n  ice:\n    volumes:\n' "$MADE"
    while IFS= read -r folder; do
      quoted="$(sed 's/\\/\\\\/g; s/"/\\"/g; s/\$/$$/g' <<<"$folder")"
      printf '      # folder: %s\n      - {type: bind, source: "%s", target: "%s", read_only: true}\n' "$folder" "$quoted" "$quoted"
    done <<<"$folders"; } > "$CODE.part" && mv "$CODE.part" "$CODE"
}
code() {
  local what="${1:-list}" folder said
  if [ -f "$CODE" ] && ! grep -qxF "$MADE" "$CODE"; then
    echo "$PWD/$CODE is your own, so it was not changed. To let ICE read a folder, add it there under services: ice: volumes: as  - /the/folder:/the/folder:ro" >&2; return 1
  fi
  case "$what" in
    list) code_folders | grep . || echo "ICE reads no folder of code yet: ice code add FOLDER"; return ;;
    add|remove) [ -n "${2:-}" ] || { echo "Which folder? ice code $what FOLDER" >&2; return 1; } ;;
    *) echo "ice code add FOLDER | list | remove FOLDER" >&2; return 1 ;;
  esac
  folder="$(cd "$FROM" && cd -- "$2" 2>/dev/null && pwd -P)" || folder="${2%/}"
  if [ "$what" = remove ]; then
    code_folders | grep -qxF -- "$folder" || { echo "ICE does not read $folder. It reads:"; code_folders; return 1; }
    { code_folders | grep -vxF -- "$folder" || true; } | code_write
    compose up -d ice; ready; echo "ICE no longer reads $folder. What it remembers of the project stays."; return
  fi
  [ -d "$folder" ] || { echo "There is no folder $folder" >&2; return 1; }
  case "$folder" in /|"$HOME") echo "Give the folder of one project, not $folder" >&2; return 1 ;; esac
  { code_folders; echo "$folder"; } | code_write
  compose up -d ice; ready
  said="$(printf '{"name": "%s", "folder": "%s"}' "$(basename "$folder" | sed 's/\\/\\\\/g; s/"/\\"/g')" "$(sed 's/\\/\\\\/g; s/"/\\"/g' <<<"$folder")" |
    curl -sS -X POST "$URL/projects" -H 'Content-Type: application/json' --data-binary @-)"
  case "$said" in
    *'"registered"'*) echo "ICE knows the code in $folder now and follows it. It can read the folder, never change it." ;;
    *"already registered"*) echo "ICE can read $folder (never change it). A project of that name was there already." ;;
    *) echo "ICE can read $folder, but the project could not be added: $said" >&2; return 1 ;;
  esac
}

case "${1:-help}" in
  start) compose up -d; ready; echo "ICE is running: $URL" ;;
  stop) compose stop; echo "ICE is stopped. Its memories stay." ;;
  restart) compose restart ice; ready; echo "ICE is running: $URL" ;;
  open) (xdg-open "$URL" || open "$URL") >/dev/null 2>&1 || echo "$URL" ;;
  doctor) doctor ;;
  logs) shift; compose logs --tail 200 -f "${1:-ice}" ;;
  backup) shift; backup "$@" ;;
  restore) shift; restore "$@" ;;
  update) update ;;
  connect) shift; connect "$@" ;;
  disconnect) shift; disconnect "$@" ;;
  code) shift; code "$@" ;;
  models) shift; compose exec ice python -m src.services.providers "${@:-list}" ;;
  *) cat <<'H'
ice start      start ICE                ice stop       stop it; memories stay
ice open       open the chat page       ice restart    start it again
ice doctor     what is missing          ice logs       what it is doing (ice logs db: the database)
ice backup     save every memory        ice restore F  bring a backup back
ice models     models from other servers: ice models add openrouter | list | remove NAME
ice code       let ICE read a folder of code: ice code add FOLDER | list | remove FOLDER
ice connect    give Claude Code, Codex, OpenCode and Pi this memory (ice connect codex: only that one); ice disconnect
               and keep what is said to Claude Code, Codex and Pi, by project; not that: ice connect --only-ask
ice update     back up, then get the newest version
H
  ;;
esac
