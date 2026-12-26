// Put here by `ice connect`: hands what is said to OpenCode, and its final answer, to ICE on this computer. `ice disconnect` takes it away.
// When ICE is not running nothing happens, and OpenCode goes on as always.
import { execFile } from "node:child_process";

const repository = (cwd) =>
  new Promise((done) => execFile("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd, timeout: 2000 }, (error, out) => done(error ? "" : out.trim())));

export default {
  id: "ice.sessions",
  setup(ctx) {
    const here = ctx.location.directory;
    const talks = new Map(); // the person's own sessions in this folder: the last text the agent wrote, and its model
    let told = Promise.resolve();
    const tell = (session, event) => {
      const body = JSON.stringify({ session_id: session, cwd: here, ...event });
      told = told.then(async () => {
        const headers = { "Content-Type": "application/json", "X-ICE-Repository": await repository(here) };
        await fetch("ICE_URL/agents/event", { method: "POST", headers, body, signal: AbortSignal.timeout(5000) });
      }).catch(() => {});
    };
    // A session with a parent belongs to a helper another agent started: nobody typed what is said in it.
    const typed = async (session) => !(await ctx.session.get({ sessionID: session })).parentID;
    const heard = async ({ type, data, location }) => {
      const talk = talks.get(data?.sessionID);
      if (type === "session.inbox.enqueued" && data.item.type === "user" && location?.directory === here) {
        if (!data.item.payload.text?.trim() || !(talk || (await typed(data.sessionID)))) return;
        talks.set(data.sessionID, talk ?? { answer: "" });
        tell(data.sessionID, { hook_event_name: "UserPromptSubmit", prompt: data.item.payload.text });
      } else if (!talk) return;
      else if (type === "session.step.started") talk.model = data.model?.id;
      else if (type === "session.text.ended") talk.answer = data.text.trim() || talk.answer;
      else if (type === "session.execution.succeeded") {
        if (talk.answer) tell(data.sessionID, { hook_event_name: "Stop", last_assistant_message: talk.answer, model: talk.model });
        talk.answer = "";
      }
    };
    (async () => {
      for await (const event of ctx.event.subscribe()) await heard(event).catch(() => {});
    })().catch(() => {});
  },
};
