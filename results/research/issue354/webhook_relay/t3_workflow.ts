// GitHub issues webhook -> local pi-routines trigger (relay.t3.codes ingress).
// The relay hook path carries its own secret; the workflow forwards a short
// text to the omp routine, which owns the issue check/completion logic.

import { readFileSync } from "node:fs";

const { workflow, step, title, skip, webhook, WebhookRequest } = T3;

const ROUTINES = [
  { name: "ten-mech-issue-watch", id: "zWyeMEAfF9MQllLCIVOyE" },
  { name: "graph-issue-watch", id: "iTswJrs4m1b9ux3i-nYvU" },
];
const TOKENS = "/home/wlia0047/.pi/agent/extensions/routines/tokens.json";

const forward = (req) =>
  Effect.promise(async () => {
    const tokens = JSON.parse(readFileSync(TOKENS, "utf8"));
    let note = "unparseable webhook body";
    try {
      const ev = JSON.parse(req.body || "{}");
      const issue = ev.issue || {};
      note = `action=${ev.action} repo=${ev.repository?.full_name ?? "?"} ` +
        `issue=#${issue.number ?? "?"} title=${issue.title ?? ""} url=${issue.html_url ?? ""}`;
    } catch {}
    for (const routine of ROUTINES) {
      const token = tokens?.tokens?.[routine.id];
      if (!token) throw new Error(`routine token missing for ${routine.name}`);
      const resp = await fetch(`http://127.0.0.1:7424/routines/${routine.id}/trigger`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer " + token },
        body: JSON.stringify({ text: note.slice(0, 900) }),
      });
      if (resp.status !== 202) {
        throw new Error(`${routine.name} routine api returned ${resp.status}`);
      }
    }
  });

workflow(
  "ten-mech-issue-watch",
  { version: 1, payload: WebhookRequest, triggers: [webhook("github")] },
  Effect.fn(function* (req) {
    yield* title("issue 巡检（十机制复现 + 图结构监督）");
    const body = req.body || "";
    // Every issues action except `closed` may fire the routine (owner
    // requirement 2026-12-05: reopened/edited/labeled/assigned/... all wake
    // the check; a closed issue cannot be worked on). Parse the payload:
    // matching raw text would also match an issue body that merely contains
    // the literal action string.
    let action = "";
    try {
      action = String((JSON.parse(body || "{}") || {}).action ?? "");
    } catch {
      return yield* skip("unparseable webhook body");
    }
    if (action === "closed") {
      return yield* skip("closed issue");
    }
    yield* step("forward", { returns: Schema.Void }, forward(req));
  }),
);
