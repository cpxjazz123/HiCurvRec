// GitHub issues webhook -> local pi-routines trigger (relay.t3.codes ingress).
// The relay hook path carries its own secret; the workflow forwards a short
// text to the omp routine, which owns the issue check/completion logic.

import { readFileSync } from "node:fs";

const { workflow, step, title, skip, webhook, WebhookRequest } = T3;

const ROUTINE = "ten-mech-issue-watch";
const TOKENS = "/home/wlia0047/.pi/agent/extensions/routines/tokens.json";

const forward = (req) =>
  Effect.promise(async () => {
    const tokens = JSON.parse(readFileSync(TOKENS, "utf8"));
    const token = tokens?.tokens?.[ROUTINE];
    if (!token) throw new Error("routine token missing");
    let note = "unparseable webhook body";
    try {
      const ev = JSON.parse(req.body || "{}");
      const issue = ev.issue || {};
      note = `action=${ev.action} repo=${ev.repository?.full_name ?? "?"} ` +
        `issue=#${issue.number ?? "?"} title=${issue.title ?? ""} url=${issue.html_url ?? ""}`;
    } catch {}
    const resp = await fetch(`http://127.0.0.1:7424/routines/${ROUTINE}/trigger`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer " + token },
      body: JSON.stringify({ text: note.slice(0, 900) }),
    });
    if (resp.status !== 202) {
      throw new Error("routine api returned " + resp.status);
    }
  });

workflow(
  "ten-mech-issue-watch",
  { version: 1, payload: WebhookRequest, triggers: [webhook("github")] },
  Effect.fn(function* (req) {
    yield* title("十机制复现 issue 巡检");
    const body = req.body || "";
    // Only a newly opened issue may fire the routine. GitHub's repo webhook
    // cannot filter actions, so every other issues action lands here and is
    // recorded as a skipped run (skipped runs stay out of default run lists).
    if (!body.includes('"action":"opened"') && !body.includes('"action": "opened"')) {
      return yield* skip("not an opened issue");
    }
    yield* step("forward", { returns: Schema.Void }, forward(req));
  }),
);
