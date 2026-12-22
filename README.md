<div align="center">

<pre>
██╗ ██████╗███████╗
██║██╔════╝██╔════╝
██║██║     █████╗  
██║██║     ██╔══╝  
██║╚██████╗███████╗
╚═╝ ╚═════╝╚══════╝
</pre>

### Infinite Context Engine

**A memory for your AI, on your own computer. It remembers across chats, for months.**

</div>

> **Came from a paper?** The code, experiments and results of *Rashomon Recall* and *LSREP* are in
> [ice-research](https://github.com/Deepnar/ice-research). This repository is the server you can install and use.
> To test ICE, or any other memory, see [LSREP](https://github.com/Deepnar/lsrep).

**Being built.** The server works and is being tested; the chat app and the terminal app come next.
[The design](https://github.com/Deepnar/ice-research/blob/main/docs/specs/R3_server_design.md).

ICE sits between you and any model that runs in [Ollama](https://ollama.com). It keeps every exchange, writes down the facts in it with their
source, and brings back what matters when you ask, with its date. Everything stays on your computer.

## Install

You need [Docker](https://docs.docker.com/engine/install/), an NVIDIA graphics card with 12 GB or more, and Ollama. The installer checks all three, and
says what to do about anything that is missing.

```bash
curl -fsSL https://raw.githubusercontent.com/Deepnar/ice-server/main/install.sh | sh -s
```

The first start downloads about 6 GB of ICE's own small models. Then open <http://localhost:8000> and say something. Under each answer you can see
which memories it used.

| Command | |
|---|---|
| `ice start` · `ice stop` | memories stay when it stops |
| `ice doctor` | what is missing, and what to do |
| `ice backup` · `ice restore FILE` | every memory, in one file |
| `ice update` | backs up first |

ICE answers only to this computer. There is no sign-in yet, so do not open its port to a network.

## For apps

| Address | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's format, streamed or whole. Name the chat with the header `X-ICE-Conversation-ID`; without it ICE recognises the chat by its messages. With `X-ICE-Events: 1` the stream also says what ICE recalled |
| `GET /v1/models` | `ice-proxy` lets ICE choose; any other name is that model |
| `GET /chats`, `GET /chats/{id}` | the chats, a search, and one chat's messages with the memories each answer used |
| `/user-control`, `/memory-slots` | what ICE remembers: read, change, undo, delete |
| `GET /doctor` | what works and what is missing |

## Work on it

```bash
uv sync --group dev
uv run python tests/support/disposable_database.py -m pytest tests/smoke -q    # needs PostgreSQL with pgvector
```

[Apache License 2.0](LICENSE). The history before 22 December 2026 comes from [ice-research](https://github.com/Deepnar/ice-research).
