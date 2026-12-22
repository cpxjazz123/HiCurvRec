import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import * as fs from "node:fs";
import * as path from "node:path";

const STATE_REL = ".omp/motifgraphsid-loop-state.json";
const PROMPT_REL = ".omp/motifgraphsid-iteration-prompt.md";
const DEFAULT_MAX_ITERATIONS = 200;
const HISTORY_LIMIT = 20;

interface LoopState {
	schema: string;
	enabled: boolean;
	iteration: number;
	maxIterations: number;
	status: "continue" | "done";
	pendingContinuation: boolean;
	lastPromptAt: string | null;
	lastCommit: string | null;
	lastResult: string | null;
	nextHypothesis: string | null;
	decision: string | null;
	history: Array<Record<string, unknown>>;
}

function defaultState(): LoopState {
	return {
		schema: "motifgraphsid.loop_state/2",
		enabled: true,
		iteration: 0,
		maxIterations: DEFAULT_MAX_ITERATIONS,
		status: "continue",
		pendingContinuation: false,
		lastPromptAt: null,
		lastCommit: null,
		lastResult: null,
		nextHypothesis: null,
		decision: null,
		history: [],
	};
}

function loadState(cwd: string): LoopState {
	try {
		const raw = JSON.parse(
			fs.readFileSync(path.join(cwd, STATE_REL), "utf8"),
		) as Partial<LoopState>;
		const base = defaultState();
		return {
			...base,
			...raw,
			enabled: raw.enabled !== false,
			iteration: Number.isFinite(raw.iteration) ? Number(raw.iteration) : 0,
			maxIterations: Number.isFinite(raw.maxIterations)
				? Number(raw.maxIterations)
				: DEFAULT_MAX_ITERATIONS,
			status: raw.status === "done" ? "done" : "continue",
			pendingContinuation: raw.pendingContinuation === true,
			history: Array.isArray(raw.history) ? raw.history.slice(-HISTORY_LIMIT) : [],
		};
	} catch {
		return defaultState();
	}
}

function writeState(cwd: string, state: LoopState): void {
	const target = path.join(cwd, STATE_REL);
	fs.mkdirSync(path.dirname(target), { recursive: true });
	const temporary = `${target}.tmp`;
	fs.writeFileSync(temporary, `${JSON.stringify(state, null, 2)}\n`, "utf8");
	fs.renameSync(temporary, target);
}

function resolveCwd(ctx: { cwd?: string } | undefined): string {
	return ctx?.cwd ?? process.cwd();
}

function logExtensionError(cwd: string, message: string, error: unknown): void {
	const detail = error instanceof Error ? `${error.message}\n${error.stack ?? ""}` : String(error);
	const target = path.join(cwd, ".omp/motifgraphsid-loop-extension.log");
	try {
		fs.mkdirSync(path.dirname(target), { recursive: true });
		fs.appendFileSync(target, `${new Date().toISOString()} ${message}: ${detail}\n`, "utf8");
	} catch {
		// Never let extension logging break the agent lifecycle.
	}
	console.error(`[motifgraphsid-loop] ${message}: ${detail}`);
}

function buildPrompt(cwd: string, iteration: number, maxIterations: number, previous: LoopState | null): string {
	const templatePath = path.join(cwd, PROMPT_REL);
	const template = fs.readFileSync(templatePath, "utf8");
	const cap = maxIterations > 0 ? `${maxIterations}` : "不限（仍受 harness advisory continuation 上限约束）";
	const previousContext = previous
		? [
				previous.lastCommit ? `上一轮 commit: ${previous.lastCommit}` : null,
				previous.lastResult ? `上一轮结果: ${previous.lastResult}` : null,
				previous.nextHypothesis ? `上一轮留下的下一步假设: ${previous.nextHypothesis}` : null,
				previous.decision ? `上一轮决定: ${previous.decision}` : null,
			]
				.filter(Boolean)
				.join("\n")
		: "";
	const contextBlock = previousContext ? `上一轮状态：\n${previousContext}\n` : "";
	return template
		.replaceAll("{{iteration}}", String(iteration))
		.replaceAll("{{cap}}", cap)
		.replaceAll("{{previous_context}}", contextBlock);
}

export default function motifGraphSidLoop(pi: ExtensionAPI) {
	pi.setLabel("MotifGraphSID Hyperbolic Auto-Iteration");

	const clearPending = async (_event: unknown, ctx: { cwd?: string } | undefined) => {
		const cwd = resolveCwd(ctx);
		try {
			const state = loadState(cwd);
			if (state.pendingContinuation) {
				state.pendingContinuation = false;
				writeState(cwd, state);
			}
		} catch (error) {
			logExtensionError(cwd, "failed to clear pendingContinuation", error);
		}
	};
	pi.on("agent_start", clearPending);
	pi.on("before_agent_start", clearPending);

	pi.registerCommand("motif-loop", {
		description: "查看/控制 MotifGraphSID 双曲自动迭代：status | off | on | reset | max <N>",
		handler: async (args, ctx) => {
			const cwd = resolveCwd(ctx);
			const parts = (args ?? "").trim().split(/\s+/).filter(Boolean);
			const action = parts[0] ?? "status";
			const state = loadState(cwd);
			if (action === "off") {
				state.enabled = false;
				writeState(cwd, state);
				ctx.ui.notify(`MotifGraphSID 双曲自动迭代已关闭（iteration=${state.iteration}）`, "info");
				return;
			}
			if (action === "on") {
				state.enabled = true;
				if (state.status === "done") state.status = "continue";
				writeState(cwd, state);
				ctx.ui.notify(`MotifGraphSID 双曲自动迭代已开启（iteration=${state.iteration}）`, "info");
				return;
			}
			if (action === "reset") {
				writeState(cwd, defaultState());
				ctx.ui.notify(`MotifGraphSID 双曲自动迭代状态已重置（iteration=0，maxIterations=${DEFAULT_MAX_ITERATIONS}，重新启用）`, "info");
				return;
			}
			if (action === "max") {
				const value = Number.parseInt(parts[1] ?? "", 10);
				if (!Number.isFinite(value) || value < 0) {
					ctx.ui.notify("用法：/motif-loop max <非负整数>（0 表示不限）", "warning");
					return;
				}
				state.maxIterations = value;
				writeState(cwd, state);
				ctx.ui.notify(`MotifGraphSID 双曲 maxIterations=${value}`, "info");
				return;
			}
			ctx.ui.notify(
				`MotifGraphSID 双曲自动迭代：enabled=${state.enabled} status=${state.status} ` +
					`iteration=${state.iteration} maxIterations=${state.maxIterations}`,
				"info",
			);
		},
	});

	pi.on("session_stop", async (_event, ctx) => {
		if (process.env.MOTIFGRAPHSID_LOOP_DISABLED === "1") return;
		const cwd = resolveCwd(ctx);
		try {
			const state = loadState(cwd);
			// Termination is controlled only by explicit /motif-loop off
			// (state.enabled=false) or reaching maxIterations. A status:"done"
			// written by an agent must never stop the mandatory loop early.
			if (!state.enabled) return;
			if (state.maxIterations > 0 && state.iteration >= state.maxIterations) {
				if (state.status !== "done" || state.pendingContinuation) {
					state.status = "done";
					state.pendingContinuation = false;
					writeState(cwd, state);
				}
				return;
			}
			if (state.status === "done") {
				state.status = "continue";
				writeState(cwd, state);
			}
			if (state.pendingContinuation) {
				// Previous continuation was never acknowledged by agent_start.
				// Retry the same round prompt without incrementing iteration/history.
				// Explicit decision:"block" is uncapped by the harness (advisory
				// continue:true is capped at 8 per user turn) and is released as
				// soon as this hook stops returning it or the operator interrupts.
				return {
					decision: "block" as const,
					reason: buildPrompt(cwd, state.iteration, state.maxIterations, state),
				};
			}

			const previous = { ...state };
			state.iteration += 1;
			state.lastPromptAt = new Date().toISOString();
			state.status = "continue";
			state.pendingContinuation = true;
			state.history = [
				...state.history,
				{
					iteration: state.iteration,
					dispatchedAt: state.lastPromptAt,
					previousDecision: previous.decision,
					previousNextHypothesis: previous.nextHypothesis,
				},
			].slice(-HISTORY_LIMIT);
			writeState(cwd, state);

			return {
				decision: "block" as const,
				reason: buildPrompt(cwd, state.iteration, state.maxIterations, previous),
			};
		} catch (error) {
			logExtensionError(cwd, "session_stop continuation failed", error);
			return;
		}
	});
}
