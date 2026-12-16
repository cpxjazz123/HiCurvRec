import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import * as fs from "node:fs";
import * as path from "node:path";

const STATE_REL = ".omp/motifgraphsid-loop-state.json";
const DEFAULT_MAX_ITERATIONS = 8;
const HISTORY_LIMIT = 20;

interface LoopState {
	schema: string;
	enabled: boolean;
	iteration: number;
	maxIterations: number;
	status: "continue" | "done";
	lastPromptAt: string | null;
	lastCommit: string | null;
	lastResult: string | null;
	nextHypothesis: string | null;
	decision: string | null;
	history: Array<Record<string, unknown>>;
}

function defaultState(): LoopState {
	return {
		schema: "motifgraphsid.loop_state/1",
		enabled: true,
		iteration: 0,
		maxIterations: DEFAULT_MAX_ITERATIONS,
		status: "continue",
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

function buildPrompt(iteration: number, maxIterations: number, previous: LoopState | null): string {
	const cap = maxIterations > 0 ? `${maxIterations}` : "不限（仍受 harness 8 次 advisory 上限约束）";
	const previousContext = previous
		? [
				previous.lastCommit ? `上一轮 commit: ${previous.lastCommit}` : null,
				previous.lastResult ? `上一轮结果: ${previous.lastResult}` : null,
				previous.nextHypothesis ? `上一轮留下的下一步假设: ${previous.nextHypothesis}` : null,
				previous.decision ? `上一轮决定: ${previous.decision}` : null,
			]
				.filter(Boolean)
				.join("\n")
		: "无（这是首轮）";

	return `你正在运行 MotifGraphSID（中文论文机制）自动迭代循环的第 ${iteration}/${cap} 轮。
${previousContext ? `上一轮状态：\n${previousContext}\n` : ""}
当前已知基线：MotifGraphSID v3（\`TIGER_2018_motifgraphsid_v3_rq\`）Stage3 test R@10=0.1041095、R@5=0.0836428、NDCG@10=0.0759519；见 \`results/research/motifgraphsid/STAGE3_RESULT_v3.json\`。请始终以磁盘上的最新结果 JSON 和代码为准，不要只依赖本提示中的数字。

本轮任务（严格遵循仓库 CLAUDE.md）：
1. 先复核刚刚结束的上一轮任务：读取 CLAUDE.md、\`git status --short\`、最新 \`results/research/motifgraphsid/STAGE3_RESULT_v*.json\`、对应 Stage2 指标和候选树测试。确认需求已实现、代码/结果/测试/提交完整；若有未完成、回归或未推送改动，先修复并 commit/push，不要启动新训练。
2. 对最新 MotifGraphSID 结果做机制诊断：检查 Stage2 分层指标与 Stage3 layer_hits、target/融合坐标统计（尺度、effective rank、视图/attention 行为）、代码与中文论文公式的一致性，以及和 base_rq/beh_rq/上一版的差异。基于证据只选一个有明确机制假设的下一步优化。
3. 若需要实现优化：按 TDD 先写会失败的测试再实现，只修改 MotifGraphSID 机制及其专属测试；不修改训练配置/超参：Stage2 保持 4 卡、BATCH_SIZE_PER_RANK=4096、全局 batch 16384、1000 epochs、seed 42；Stage3 保持 150 epochs、beam 20、确定性协议。遵守 §19g：不做参数试值调优、不做消融、不对同一机制/seed 重复正式运行。新候选使用新的独立候选树和 ARM_NAME，不修改已有 v3 结果和运行目录；遵守 §19b/§19h/§90、源码绝对路径禁令和行为图契约。
4. 若确定新候选：写完机制规格/最小实现并通过测试后，先运行 \`python3 tools/commit_guard.py\`，commit 并 push；用 \`mcp__stage2_start\` 正式启动 Stage2 并监控到完成，按 §63 写入 \`stage2_metrics/<sid_sha>.json\` 并 commit/push；再用 \`mcp__stage3_start\` 正式启动 Stage3 并监控到完成，读取 final test 结果，写结果 JSON 并 commit/push。每个候选只跑一次正式 Stage2/Stage3。
5. 每轮结束前必须更新 \`.omp/motifgraphsid-loop-state.json\`：保留 \`enabled\`、\`iteration\`、\`maxIterations\`，写入 \`lastCommit\`、\`lastResult\`、\`nextHypothesis\`、\`decision\`。若还有明确可执行的下一步，把 \`status\` 保持为 \`"continue"\`；若没有可靠下一步、已收敛/达到目标、需要用户决策或环境/GPU 阻塞，把 \`status\` 设为 \`"done"\` 并写清原因，循环会停止。不要删除或重置历史候选结果。
6. 最后用中文汇报：上一轮复核结论、机制诊断、改动与测试、Stage2/Stage3 结果、与 v3/base_rq/beh_rq 对比、commit SHA、下一步假设，以及本轮写入的状态字段。`;
}

export default function motifGraphSidLoop(pi: ExtensionAPI) {
	pi.setLabel("MotifGraphSID Auto-Iteration");

	pi.registerCommand("motif-loop", {
		description: "查看/控制 MotifGraphSID 自动迭代：status | off | on | reset | max <N>",
		handler: async (args, ctx) => {
			const parts = (args ?? "").trim().split(/\s+/).filter(Boolean);
			const action = parts[0] ?? "status";
			const state = loadState(ctx.cwd);
			if (action === "off") {
				state.enabled = false;
				writeState(ctx.cwd, state);
				ctx.ui.notify(`MotifGraphSID 自动迭代已关闭（iteration=${state.iteration}）`, "info");
				return;
			}
			if (action === "on") {
				state.enabled = true;
				if (state.status === "done") state.status = "continue";
				writeState(ctx.cwd, state);
				ctx.ui.notify(`MotifGraphSID 自动迭代已开启（iteration=${state.iteration}）`, "info");
				return;
			}
			if (action === "reset") {
				writeState(ctx.cwd, defaultState());
				ctx.ui.notify("MotifGraphSID 自动迭代状态已重置（iteration=0，重新启用）", "info");
				return;
			}
			if (action === "max") {
				const value = Number.parseInt(parts[1] ?? "", 10);
				if (!Number.isFinite(value) || value < 0) {
					ctx.ui.notify("用法：/motif-loop max <非负整数>（0 表示不限）", "warning");
					return;
				}
				state.maxIterations = value;
				writeState(ctx.cwd, state);
				ctx.ui.notify(`MotifGraphSID maxIterations=${value}`, "info");
				return;
			}
			ctx.ui.notify(
				`MotifGraphSID 自动迭代：enabled=${state.enabled} status=${state.status} ` +
					`iteration=${state.iteration} maxIterations=${state.maxIterations}`,
				"info",
			);
		},
	});

	pi.on("session_stop", async (_event, ctx) => {
		if (ctx.agent && ctx.agent.kind !== "main") return;
		if (process.env.MOTIFGRAPHSID_LOOP_DISABLED === "1") return;
		const state = loadState(ctx.cwd);
		if (!state.enabled || state.status === "done") return;
		if (state.maxIterations > 0 && state.iteration >= state.maxIterations) return;

		const previous = { ...state };
		state.iteration += 1;
		state.lastPromptAt = new Date().toISOString();
		state.status = "continue";
		state.history = [
			...state.history,
			{
				iteration: state.iteration,
				dispatchedAt: state.lastPromptAt,
				previousDecision: previous.decision,
				previousNextHypothesis: previous.nextHypothesis,
			},
		].slice(-HISTORY_LIMIT);
		writeState(ctx.cwd, state);

		return {
			continue: true,
			additionalContext: buildPrompt(state.iteration, state.maxIterations, previous),
		};
	});
}
