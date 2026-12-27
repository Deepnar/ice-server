<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/name-dark.svg">
  <img src="assets/name-light.svg" width="260" alt="ICE">
</picture>

### Infinite Context Engine

**A memory for your AI, on your own computer. It remembers across chats, for months.**

</div>

> **Came from a paper?** The code, experiments and results of *Rashomon Recall* and *LSREP* are in
> [ice-research](https://github.com/Deepnar/ice-research). This repository is the server you can install and use.
> To test ICE, or any other memory, see [LSREP](https://github.com/Deepnar/lsrep).

**Being built.** The server works and is being tested; the chat app and the terminal app come next.
Finding memories takes 6 to 7 seconds before an answer starts on an RTX 5090 laptop (12 before 22 December 2026); making it faster is the work now.
[The design](https://github.com/Deepnar/ice-research/blob/main/docs/specs/R3_server_design.md).

ICE sits between you and any model that runs in [Ollama](https://ollama.com). It keeps every exchange, writes down the facts in it with their
source, and brings back what matters when you ask, with its date. Everything stays on your computer.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 32}}}%%
flowchart TB
    subgraph you["What you use"]
        W["Web app (coming)"]
        T["Terminal app (coming)"]
        C["Coding tools, over MCP"]
    end
    subgraph pc["Your computer, started by one command"]
        I["ICE: finds what matters, asks the model, remembers the answer"]
        D[("Your memories: PostgreSQL + pgvector")]
        O["Your model, in Ollama"]
    end
    W --> I
    T --> I
    C --> I
    I <--> D
    I <--> O
```

What happens to one message:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 32}}}%%
flowchart TB
    M["Your message"] --> N(["Is memory needed?"])
    N -- yes --> S["Searched by words, by meaning and in stored facts"]
    S --> R["Best pieces picked, dated, fitted into the prompt"]
    R --> A["The model answers"]
    N -- no --> A
    A --> K["Saved at once: the next message can already find it"]
    K -. when things are quiet .-> F["Facts written with their source; what a new fact replaces is marked"]
```

## Install

You need [Docker](https://docs.docker.com/engine/install/), an NVIDIA graphics card with 12 GB or more, and Ollama. The installer checks all three, and
says what to do about anything that is missing.

```bash
curl -fsSL https://raw.githubusercontent.com/Deepnar/ice-server/main/install.sh | sh -s
```

The first start downloads about 6 GB of ICE's own small models. Then open <http://localhost:8000> and say something. Under each answer you can see
which memories it used and why, say that it was right or wrong, or have ICE look further. When you write "no, that changed in May", ICE understands it and
stops using what is not true any more; you can undo that.

| Command | |
|---|---|
| `ice start` · `ice stop` | memories stay when it stops |
| `ice doctor` | what is missing, and what to do |
| `ice backup` · `ice restore FILE` | every memory, in one file |
| `ice models` | models from other servers, below |
| `ice update` | backs up first |

ICE answers only to this computer. There is no sign-in yet, so do not open its port to a network.

Several chats can be answered at once. What ICE does by itself leaves the graphics card the moment someone writes, and goes on afterwards. Ollama writes one
answer at a time unless you tell it otherwise: start it with `OLLAMA_NUM_PARALLEL=2` and two are written side by side (a short question behind a long
story: 15 seconds until the model begins, instead of 52). That needs some more memory on the card
(0.3 GB for Qwen3.6-35B, more for most models), and each is then written more slowly than one alone.

## For apps

| Address | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's format, streamed or whole. Name the chat with the header `X-ICE-Conversation-ID`; without it ICE recognises the chat by its messages. With `X-ICE-Events: 1` the stream also says what ICE recalled, which search found each piece, how well it fits, where it was said, and why nothing was used when nothing was |
| `GET /v1/models` | `ice-proxy` lets ICE choose; any other name is that model |
| `GET /chats`, `GET /chats/{id}` | the chats, a search, and one chat's messages with the memories each answer used |
| `instead_of` in a chat request | the id of an earlier message this one replaces (edited, or answered again). It starts another version of the chat, whose id comes back in `X-ICE-Conversation-ID`. An app that sends the whole chat every time needs nothing: ICE sees it. Each version remembers its own words and what came before, not the other's; `GET /chats/{id}` says for each message which versions there are |
| `POST /chats/{id}/branch` | the same without a message, for an app whose own agent answers: `instead_of` or `after` a message, `new_chat: true` for a chat of its own that begins with this one, `id` for your app's own name for it |
| `PUT /chats/messages/{id}/rating` | `good`, `wrong`, `changed` (not true any more) or `none`, with a `note` saying what is true. `DELETE /chats/{id}/uses/{memory}` keeps one memory out of one chat, `PUT` lets it back |
| `GET /chats/said-not-true` | what ICE stopped using because of something the person wrote; `POST /user-control/review-queue/{id}/undo` takes it back |
| `deeper` in a chat request or in `/memory/recall` | look wider at once: `true`, or up to three searches of your own. ICE's own answers do it by themselves when the memory is missing (event `looking_again`); a person can type `/deeper` |
| `GET /chats/{id}/memory`, `PUT …` | what this chat may remember. `uses`: `everything`, `project` (its project's chats), `chosen` (chats you pick), `this_chat`, `private` (nothing goes in, nothing is learned). Also only some topics or subjects, what to leave out, and whether other chats may use this one |
| `/topics` | what all chats together have been about: "Travel", "Recipes", one story. ICE sorts and names them by itself; a person can rename, join, part, split, remove and make them, and put an exchange in or take it out, and that holds. A topic changes nothing until it is chosen: `subjects` in `PUT /chats/{id}/memory` for a chat, or `topics` in a chat request or in `/memory/recall` for one message. Several can be chosen; what is in any of them is searched, and the chat itself always |
| `GET /commands`, `POST /commands` | the commands a person can type (`/remember`, `/tasks`, `/uses` ...), for your app's `/` menu, and running one. A reply may hold a question (`ask`): show it as buttons, and send `/yes` or `/no` |
| `/providers` | models from other servers: an online service with your own key, or LM Studio, llama.cpp, vLLM or another Ollama at home |
| `look_in` in a chat request or in `/memory/recall` | chats named for this one message ("@that chat"): only they are searched |
| `/projects` | a group of chats, with a code folder or without; `kept_apart` closes it to every other chat |
| `POST /memory/recall`, `POST /memory/keep` | for an app whose own agent answers: ICE's memory for one message, then the finished exchange back. Send the message and the final answer, not what the agent's tools read |
| `POST /chats/{id}/stop` | stop the answer being written. What was asked and what was written so far are kept; closing the connection does the same |
| `/user-control`, `/memory-slots` | what ICE remembers: read, change, undo, refuse, delete |
| `POST /upload/document?filename=…`, `POST /upload/import?filename=…` | send a document (PDF, also a scanned one, Word, slides, tables, web pages, text, code, pictures, sound, video), or chats exported from ChatGPT, Claude, DeepSeek or Gemini: the zip as it came, or a file in it. The body is the file itself; `dry_run=true` lists the chats in it and how long it takes; `POST /user-control/import` with its `source_path` and `only` (the keys of some chats) starts just those. All of it can be searched within minutes; the facts follow |
| pictures, sound and documents in a message | send them as parts of the message, as to OpenAI, Anthropic or an agent. A model that sees gets the picture; for any other a small model on your computer first writes down what is in it. ICE remembers what was in it, and shows it again when you ask. `GET /chats/files/{id}` returns it |
| `GET /settings`, `PUT /settings/{name}` | the settings an app may change; a change holds at once and after a restart |
| `GET /facts` | what ICE believes, and where each fact came from: correct it, remove it, put it back |
| `GET /graph`, `/graph/entities` | the people, places and things ICE knows: a picture to draw, a list, a page for each; rename one, write a note, merge two that are one, split them again |
| `think: false` in a chat request (or `reasoning_effort: "none"`) | a model in Ollama that thinks first answers at once instead: with Qwen3.6-35B the first word came about 11 seconds sooner. For every answer: the setting `answer_thinking`. What a model thinks is streamed beside the answer as `reasoning_content` |
| `GET /background`, `POST /background/run` | what ICE is doing by itself, what waits, when each job ran; do it now. The setting `background_hours` (`22:00-07:00 Asia/Kolkata`) keeps learning to those hours |
| `GET /export` | every memory in one zip of plain text files. The exact copy that can be put back is `./ice backup` and `./ice restore` |
| `GET /doctor` | what works and what is missing |

## For coding agents

```bash
ice connect
```

This gives Claude Code, Codex, OpenCode and Pi the same memory, each through its own command, for all your projects (`ice connect codex`: only that one;
`ice disconnect` takes it out). They have it inside T3 Code too, in the Code tab of the Claude app and in the ChatGPT app's Codex: all of these use your own settings. Any other agent that speaks MCP takes the address
`http://localhost:8000/mcp` (streamable HTTP).

- **The agent asks when it needs to**, and once before its first change in a project. ICE puts nothing into its prompt by itself. An agent sends its whole prompt again at every step, so an answer holds at most
  4,000 tokens unless the agent asks for more (the setting `agent_memory_tokens`), and the tools together take about 1,000.
- What it can do: look something up (`ice_context`), the story of one thing or decision (`ice_why`), what was said last (`ice_recent`), where something is
  defined (`ice_where`), keep a note you asked for (`ice_remember`), and read or add to a project's rules, decisions and tasks (`ice_project`). A project is
  found by the folder the agent works in.
- **Your sessions are remembered.** What you say to Claude Code, Codex, OpenCode (version 2) and Pi, and their final answer, is kept in ICE on this computer; not what they read or ran in between. Each repository
  is a project of its own, made the first time you work there. Codex asks for your yes once: type `/hooks` in it. For one project not: `PUT /projects/NAME` with `{"keep_sessions": false}`; for
  none: `ice connect --only-ask`.
- **The project's own documents** are found too: README, `docs/`, rules for agents, in Markdown, reStructuredText, AsciiDoc or Org. ICE reads them again when they change, says from which file and line something comes, and never changes them.
- **What you settle is noticed.** When you and an agent agree how something is to be done from now on, in a session or in a commit message, ICE keeps it as a decision of that project, with its reason.
  A later decision that contradicts it takes its place; the old one stays in the history and can be brought back. No special words are needed.
- **The next session starts where the last one stopped.** Asked to go on, an agent gets the last answer as it was said, and what was begun in earlier sessions and never finished. ICE notices both by
  itself. An agent saying "done" does not take a thing off that list; your commit does, or you (`/tasks`).
- **Traps.** When a rule came out of something that went wrong, ICE asks you in `/traps` whether to add it to the project's traps, with what had happened. The rule holds either way.
- **Your code**: `ice code add ~/projects/shop` lets ICE read that folder, never change it. ICE then knows where everything in it is defined, follows your commits and edits, and
  keeps that project's rules and decisions with it. It reads Python, TypeScript, JavaScript, Go, Rust, Java, C, C++ and C#; what `.gitignore` leaves out is left out here too.
- **It cannot delete, approve or change settings.** Everything ICE can do is at `/mcp/all`, about 3,000 tokens of tools, for an agent you want to look after ICE itself.
- `ice connect` also installs a short note (a "skill") that tells the agent when to ask, and when not to.

## Models from other servers

ICE answers with a model in Ollama. It can also ask one elsewhere, and its memory works the same:

```bash
ice models add openrouter
```

It asks for the key without showing it. `openai`, `anthropic`, `google`, `groq`, `mistral`, `deepseek`, `xai` and `together` are known by name; any other address that speaks OpenAI's way works too, such as
`http://localhost:1234` for LM Studio. The models then appear in every app as `openrouter/...`.

- **Online means your words leave your computer**, and so do the memories ICE adds to them. ICE marks such models as `online` and never picks one by itself: you choose it in the chat, or as the setting `answer_model`.
- With `--only-this-chat` a provider is never sent what your other chats hold.
- **The key** is kept in one file that only your user can read. It is not in the database, an export, a backup or a log. After restoring a backup you give it again.
- If an online model fails, ICE says why. It does not let another model answer in its name.
- ICE's background work stays on your own computer, with the small model in Ollama.

## Work on it

```bash
uv sync --group dev
uv run scripts/test_all.sh    # every test, about a minute; needs PostgreSQL with pgvector
```

[Apache License 2.0](LICENSE). The history before 22 December 2026 comes from [ice-research](https://github.com/Deepnar/ice-research).
