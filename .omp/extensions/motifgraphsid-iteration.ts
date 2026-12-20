import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import * as fs from "node:fs";
import * as path from "node:path";

const STATE_REL = ".omp/motifgraphsid-loop-state.json";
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

function buildPrompt(iteration: number, maxIterations: number, previous: LoopState | null): string {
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
		: "无（这是首轮）";

	return `你正在运行 MotifGraphSID 机制研究自动迭代循环的第 ${iteration}/${cap} 轮。
${previousContext ? `上一轮状态：\n${previousContext}\n` : ""}
本轮研究主题：**在现有 MotifGraphSID v3 基础上迭代实现并验证四组固定对照 A–D（欧氏/双曲表示 × 是否加入多粒度关系监督），使正式 Stage3 \`test_final\` 的 \`test_recall@10\` 严格满足 \`D > C > B > A\` 或 \`D > B > C > A\`**。
当前唯一有效最优基线：\`TIGER_2018_motifgraphsid_v3_rq\`，Stage3 test R@10=0.1041095、R@5=0.0836428、NDCG@10=0.0759519；见 \`results/research/motifgraphsid/STAGE3_RESULT_v3.json\` 与 \`STAGE3_RESULT_v4.json\`/\`STAGE3_RESULT_v5.json\`。v4（读出去归一化）和 v5（结构化候选先验）均已相对 v3 回退并被拒绝；不要再用欧氏 target 尺度或候选参数化做小修小补。请始终以磁盘上的最新结果 JSON、代码和测试为准。

**本轮硬性验收要求（2026-12-21 owner 指令，优先于下文冲突条款）：每一轮迭代必须让四组固定对照 A–D 各自完成一次完整 Stage2 正式训练（4 卡、1000 epochs、seed 42）和完整 Stage3 正式训练（150 epochs、beam 20、确定性协议），产出每组 Stage2 指标、Stage3 \`test_final\`/结果 JSON、Stage4 诊断与 commit/push，并且最终 Stage3 \`test_final\` 的 \`test_recall@10\` 必须严格满足下列完整排序之一（并列不算满足）：**
- **\`D > C > B > A\`**
- **\`D > B > C > A\`**

四组固定定义：
- A：欧氏表示 + next-item ranking 监督（不含多粒度关系监督）
- B：双曲表示 + next-item ranking 监督（不含多粒度关系监督）
- C：欧氏表示 + next-item ranking 监督 + 多粒度关系监督
- D：双曲表示 + next-item ranking 监督 + 多粒度关系监督

四组必须使用相同数据划分、相同 Stage2 配方与相同 Stage3 配方，唯一变量仅为“欧氏/双曲表示”和“是否加入多粒度关系监督”；只有某组已有正式结果与新机制定义下的 target SHA/digest 及训练协议逐字节一致时才允许复用，否则必须按同一协议重新完成该组完整 Stage2+Stage3。禁止把仅分析、仅诊断、仅规格、仅边界测试、缺组、协议不可比或未完成四组 Stage2/Stage3 作为一轮交付；任一轮的最终 R@10 排序不满足上述任一完整排序即判定未达标，必须如实报告负向/不一致结果并继续下一轮机制实现与验证，不得将 status 设为 done 或结束循环。

本轮研究的机制目标（来自论文摘要）：
1. 可检验结构假设：按后续购买分布相似度观察商品关系时，低相似度下形成宽泛商品群，高相似度下反复细分为近似嵌套的子群；MotifGraphSID 的模体坐标近邻关系应能反映这种细分，需要同时保留同一子群内的邻近性并区分不同子群。
2. 四组固定定义（沿用 RQ3 实验口径，见 \`results/research/rq2_multigranularity_geometry/geometry_results.json\` 与 \`results/research/rq3_multigranularity_exp3/REPORT_RQ3_EXP3.md\`）：A 组为欧氏表示 + next-item ranking 监督；B 组为双曲表示 + next-item ranking 监督；C 组为欧氏表示 + next-item ranking 监督 + 多粒度关系监督；D 组为双曲表示 + next-item ranking 监督 + 多粒度关系监督。几何实现需明确欧氏表示与双曲表示（Poincaré 或 Lorentz 模型、曲率 c、原点处 exp/log 映射与数值稳定实现）；C/D 的多粒度关系监督需由训练交互构建并鼓励同一细粒度子群内距离最近、同粗群跨细群次之、不同粗群最远，A/B 不加该关系监督。B/D 双曲组的原点对数映射切空间向量可作为固定结构监督目标用于 RQ-VAE（这是 B/D 组固定定义的一部分）；但禁止用双曲几何直接改写 SID 分层/碰撞分配规则，禁止使用验证/测试标签或测试集调参，禁止改动四组定义之外的模型/量化/训练配置与超参。
3. 独立验证：用独立的下一商品记录构建多尺度参照，分析模体坐标近邻与参照子群一致性，并比较欧氏与双曲表示对分支/层级关系的保留程度；禁止使用训练融合事件或测试标签泄漏，不得用测试集调参。

每轮任务（严格遵循仓库 CLAUDE.md）：
1. 先复核刚刚结束的上一轮任务：读取 CLAUDE.md、\`git status --short\`、最新 \`results/research/motifgraphsid/STAGE3_RESULT_v*.json\`、对应 Stage2 指标、A–D 四组机制规格/诊断产物和候选树测试。确认需求已实现、代码/结果/测试/提交完整；若有未完成、回归或未推送改动，先修复并 commit/push，不要启动新训练。
2. 对当前 v3 基线、上一轮候选与四组 A–D 结果做机制诊断：检查 Stage2 分层指标与 Stage3 layer_hits、模体视图/target 统计、欧氏/双曲坐标/距离与梯度、next-item ranking 排序目标与分数、多粒度关系监督是否按预期改变不同粒度商品对距离，以及和欧氏 v3/base_rq/beh_rq 的差异；确认未用双曲几何直接改写 SID 分层/碰撞规则。**本轮必须调用 stage4 MCP 收集并比对诊断数据**：调用 \`mcp__stage4_collect --arm <候选 arm> --baseline TIGER_2018_motifgraphsid_v3_rq\`（必要时分别调用 \`mcp__stage4_validation_paired\`、\`mcp__stage4_sid_layers\`、\`mcp__stage4_target_geometry\`），读取 \`results/research/motifgraphsid/stage4/<arm>/<baseline>/.../collect.json\`；在机制诊断和决策中必须报告 validation paired top-k 的 delta、McNemar p 与 bootstrap CI、SID 分层 collision/migration、target effective rank/neighbor overlap 等结果。若 stage4 工具未加载或调用失败，必须明确报告 \`stage4 MCP not loaded\` 并提示执行 \`/mcp reload\` 或重启 omp；不得伪造诊断数据，也不得在缺少 stage4 诊断时直接启动新候选。**诊断只作为本轮机制设计输入，不能作为本轮最终交付。**每轮必须选定一个可检验的机制实现并完整验证四组 A–D：先写机制规格/数学公式/守恒与 stop-gradient 边界，再按 TDD 实现并完成四组各自完整 Stage2 正式训练与完整 Stage3 正式训练；不得只做诊断、分析、边界测试或规格后结束本轮。
3. 实现必须按 TDD：先写会失败的测试再实现，只修改 MotifGraphSID 机制及其专属测试；不修改训练配置/超参：Stage2 保持 4 卡、BATCH_SIZE_PER_RANK=4096、全局 batch 16384、1000 epochs、seed 42；Stage3 保持 150 epochs、beam 20、确定性协议。遵守 §19g：不做参数试值调优、不对同一机制/seed 重复正式运行；四组 A–D 固定对照是 owner 要求的必要验证，不属于调参试值或可选消融。每轮必须在 v3 机制基础上新建独立候选树和 ARM_NAME（除非本轮是在继续完成已启动的本轮机制训练），不修改/覆盖 v3 候选树、结果和运行目录；四组实现必须保持唯一变量为欧氏/双曲表示与是否加入多粒度关系监督，B/D 按固定定义使用原点对数映射切空间向量作为固定结构监督目标，C/D 按固定定义加入多粒度关系监督，不得用双曲几何直接改写 SID 分层/碰撞规则；遵守 §19b/§19h/§90、源码绝对路径禁令和行为图契约。
4. **本轮必须完整验证机制（不是可选）**：写完机制规格/最小实现并通过 TDD 测试后，先运行 \`python3 tools/commit_guard.py\`，commit 并 push；A–D 四组分别作为独立候选 arm，逐组用 \`mcp__stage2_start\` 正式启动 Stage2 并监控到完成（4 卡、1000 epochs、seed 42），按 §63 写入 \`stage2_metrics/<sid_sha>.json\` 并 commit/push；逐组用 \`mcp__stage3_start\` 正式启动 Stage3 并监控到完成（150 epochs、beam 20、确定性协议），读取 final test 结果并写结果 JSON，commit/push。每组在正式 Stage3 完成后必须再次调用 \`mcp__stage4_collect --arm <该组 arm> --baseline TIGER_2018_motifgraphsid_v3_rq\` 生成 stage4 诊断，并把 validation paired（delta/McNemar p/bootstrap CI）、SID 分层 collision/migration、target geometry/neighbor overlap 摘要及输出路径写入结果 JSON 和汇报，随后 commit/push。每组只跑一次正式 Stage2/Stage3；禁止同组换 seed 重跑；若任一组 Stage2 或 Stage3 进程未完成，本轮不得结束，必须继续监控直到四组全部完成并核对 \`D > C > B > A\` 或 \`D > B > C > A\` 的 \`test_recall@10\` 排序。
5. 每轮结束前必须更新 \`.omp/motifgraphsid-loop-state.json\`：保留 \`enabled\`、\`iteration\`、\`maxIterations\`、\`pendingContinuation\`，写入 \`lastCommit\`、\`lastResult\`、\`nextHypothesis\`、\`decision\`；\`lastResult\` 必须记录本轮 A–D 四组各自的完整 Stage2 run_id、SID sha256、Stage2 指标与完整 Stage3 final metrics，并明确写出四组 \`test_recall@10\` 排序以及是否满足 \`D > C > B > A\` 或 \`D > B > C > A\`（未满足时如实标记未达标）。必须完成全部 \`maxIterations=${cap}\` 轮；在达到 ${cap} 轮上限之前，除非用户明确要求停止或遇到不可恢复的环境/GPU 阻塞，不得把 \`status\` 设为 \`"done"\`。若当前机制假设未达标，仍须基于诊断证据提出下一个可检验的机制变体，并在本轮完整完成四组 Stage2+Stage3 训练；不得以可复算诊断步骤替代完整训练，也不得把未完成四组 Stage2+Stage3 训练或未验证排序的轮次标记为完成。保持 \`status\` 为 \`"continue"\`，直到完成第 ${cap} 轮。不要删除或重置历史候选结果。
6. 最后用中文汇报：上一轮复核结论、stage4 诊断结果（validation paired delta/McNemar p/bootstrap CI、SID 分层 collision/migration、target geometry/neighbor overlap）、四组 A–D 机制实现与诊断、公式/规格与改动、测试结果、**A–D 四组完整 Stage2/Stage3 正式训练结果（必须包含每组 run_id、SID sha256、Stage2 指标、Stage3 \`test_final\` 指标与 commit/push；不得缺省为无）**、四组 \`test_recall@10\` 完整排序及是否满足 \`D > C > B > A\` 或 \`D > B > C > A\`、与 v3/base_rq/beh_rq 对比、commit SHA、下一步机制假设，以及本轮写入的状态字段。`;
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
			if (!state.enabled || state.status === "done") return;
			if (state.maxIterations > 0 && state.iteration >= state.maxIterations) return;
			if (state.pendingContinuation) {
				// Previous continuation was never acknowledged by agent_start.
				// Retry the same round prompt without incrementing iteration/history.
				// Explicit decision:"block" is uncapped by the harness (advisory
				// continue:true is capped at 8 per user turn) and is released as
				// soon as this hook stops returning it or the operator interrupts.
				return {
					decision: "block" as const,
					reason: buildPrompt(state.iteration, state.maxIterations, state),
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
				reason: buildPrompt(state.iteration, state.maxIterations, previous),
			};
		} catch (error) {
			logExtensionError(cwd, "session_stop continuation failed", error);
			return;
		}
	});
}
