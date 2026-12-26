// Put here by `ice connect`: hands what is said to Pi, and its final answer, to ICE on this computer. `ice disconnect` takes it away.
// When ICE is not running nothing happens, and Pi goes on as always.
import { execFile } from "node:child_process";

const words = (message) => (typeof message.content === "string" ? message.content : message.content.filter((part) => part.type === "text").map((part) => part.text).join("\n")).trim();
const repository = (cwd) =>
  new Promise((done) => execFile("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd, timeout: 2000 }, (error, out) => done(error ? "" : out.trim())));

export default function (pi) {
  let told = Promise.resolve();
  let answer = "";
  const tell = (ctx, event) => {
    const body = JSON.stringify({ session_id: ctx.sessionManager.getSessionId(), cwd: ctx.cwd, ...event });
    told = told.then(async () => {
      const headers = { "Content-Type": "application/json", "X-ICE-Repository": await repository(ctx.cwd) };
      await fetch("ICE_URL/agents/event", { method: "POST", headers, body, signal: AbortSignal.timeout(5000) });
    }).catch(() => {});
    return told;
  };
  pi.on("input", (event, ctx) => {
    if (event.source !== "extension") tell(ctx, { hook_event_name: "UserPromptSubmit", prompt: event.text });
  });
  pi.on("agent_end", (event) => {
    answer = event.messages.filter((message) => message.role === "assistant").map(words).filter(Boolean).pop() ?? answer;
  });
  pi.on("agent_settled", async (event, ctx) => {
    const last = answer;
    answer = "";
    if (last && !event.aborted) await tell(ctx, { hook_event_name: "Stop", last_assistant_message: last, model: ctx.model?.id });
  });
}
