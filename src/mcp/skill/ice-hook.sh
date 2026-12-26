#!/bin/sh
# Put here by `ice connect`: hands what is said to this coding agent, and its final answer, to ICE on this computer. `ice disconnect` takes it away.
# When ICE is not running nothing happens, and the agent goes on as always.
curl -s -o /dev/null -m 5 -H 'Content-Type: application/json' -H "X-ICE-Repository: $(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" \
  --data-binary @- 'ICE_URL/agents/event' 2>/dev/null || true
