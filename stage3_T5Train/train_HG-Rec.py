"""Train HG-Rec with the vanilla TIGER protocol used by RecBole3.0.

Hardware: tuned for 4x L40S (46GB each).
Validation runs as DDP across all 4 ranks (4x speedup over rank-0 only).
torch.compile is OFF by default; the model has + multi-GPU DDP has functorch
compat issues on this stack. Enable manually only after verifying.

=== 2026-09-17 DDP launcher enabled ===
`python3 train_HG-Rec.py` 自动 fork torchrun --nproc_per_node=4 (硬编码 4 卡).
如果在 torchrun 下调用 (RANK 已 set), 直接执行 main, 不再二次 fork.

=== 单卡路径 (genrec MCP 探测后选布局) ===
genrec MCP 派发前探测可见卡数: >= 4 卡走上面的 4 卡 DDP; 少于 4 卡时写
GENREC_SINGLE_GPU=1 且只暴露一张卡, 于是本脚本不 fork torchrun, 单进程直跑
main() 里原有的 world_size=1 分支 (infer batch 缩到 SINGLE_GPU_INFER_SIZE)。
batch 语义随之变化: 单卡每步全局 batch 4096, 4 卡是 16384, 所以单卡结果不能与
4 卡基线直接比较。详见单卡常量块处的注释。



The hyperbolic component only supplies the SID file.  The sequence model,
token namespace, prefix expansion, generation and full-evaluation behavior in
this entry point are deliberately the same as RecBole's ``model=tiger``.
"""

from contextlib import nullcontext
import hashlib
import json
import logging
import math
import os
from trace_identity import trace_identity, validate_frozen_batch, trace_manifest
import subprocess
import sys
import random
import time
import re
import tempfile
import threading
from pathlib import Path

# --- the persistent torch.compile caches (owner instruction 2026-11-30) -------------------------
# The inductor's codecache resolves TORCHINDUCTOR_CACHE_DIR at its FIRST import and then pins it;
# the project imports below pull torch._inductor in, so a later setdefault is a no-op and every run
# silently fell back to $TMPDIR/torchinductor_<user>. Pinning the caches here (before numpy/torch and
# the project imports) makes the traced/lowered graphs and the triton kernels actually persist in
# results/research/torch_compile_cache and be reused across launches.
COMPILE_CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "research" / "torch_compile_cache"
# issue #975: cuBLAS reads this before torch initialises its handles.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(COMPILE_CACHE_DIR / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(COMPILE_CACHE_DIR / "triton"))
# Kernel-only caching still re-runs dynamo tracing + lowering every process; the FX graph cache
# persists the traced/lowered graph across processes.
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
# ----------------------------------------------------------------------------------------------

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Subset
from tqdm import tqdm

from data.dataloader import GenRecDataLoader
from data.dataset import GenRecDataset
from model.hg_rec import HG_Rec
from model.utils import ensure_dir, get_local_time, set_color


# Keep the existing deterministic setting used by the HG-Rec experiments.
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("high")


# === 模块级常量 (CLAUDE.md §4 + §1 R30/R43: 全部硬编码, 禁止 argparse / CLI flag) ===
# 训练 / 吞吐
# BATCH_SIZE / INFER_SIZE 都是「每个进程」的 batch: main() 把它们原样传给
# GenRecDataLoader, 代码里没有按 world_size 缩放的地方 (DistributedSampler 只分样本,
# 不缩 batch)。issue #380: 4 卡 DDP 下每步的全局 train batch = 1024 * 4 = 4096,
# test/valid 的 infer batch 是每 rank INFER_SIZE。
BATCH_SIZE       = 1024   # issue #380: 1024 x 4 ranks = frozen global train batch 4096
RECORD_DECODE_TRACE = True   # record decode_trace.npz inside the test (owner request)
INFER_SIZE       = 1024   # 每 rank beam 生成 batch (4 卡时在 46GB 卡上跑通过 test)
NUM_EPOCHS       = 150      # 2026-09-22 恢复 post-R53 短训练设定

# === 单卡训练路径 (single-GPU run; 冻结超参一律不改) ===
# genrec MCP 在派发前探测本机可见卡数: >= 4 卡走原来的 4 卡 DDP; 少于 4 卡时写
# GENREC_SINGLE_GPU=1 并且只暴露一张卡, 于是本脚本不 fork torchrun, 单进程直跑
# (main() 本来就有 world_size=1 的非 DDP 分支, 缺的只是这个入口分支)。
# 约定与 stage2 的单卡路径完全一致 (同名 env、同一个 marker), 所以 genrec MCP 能用
# 同一个 SINGLE_GPU_MARKER 判定入口是否支持单卡。
#
# batch 语义:
#   train  BATCH_SIZE 是每 rank 值; 4 卡每步全局 4096 (issue #380), 单卡每步全局 1024。
#   infer  INFER_SIZE 是每 rank 值且随 beam=20 的生成峰值线性涨, 4 卡时在 46GB 卡上
#          才装得下; 单卡 (40GB) 用 SINGLE_GPU_INFER_SIZE。infer batch 只影响吞吐,
#          不影响指标: 每行独立 beam search, 按行 reduce, 所以缩小它不改 test 数字。
SINGLE_GPU_MODE = None            # None = 自动; True = 强制单卡; False = 强制 4 卡 DDP
REFERENCE_WORLD_SIZE = 4          # = _LAUNCHER["nproc"], 冻结数字所依赖的布局
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"      # MCP 探测后写入的启动模式
LAUNCHED_ENV = "GENREC_STAGE3_LAUNCHED"    # 本进程已被 launcher 拉起, 不再二次 fork
SINGLE_GPU_INFER_SIZE = 512       # 单卡 beam 生成 batch; 1024 实测无加速 (13.6s/it x 57 = 同 512 的 6.75s/it x 113), 回滚
EVAL_INTERVAL    = 5      # validate every N epochs (NO_EVAL=False 时生效)
EVAL_START_EPOCH = 75     # 200/400=50% 比例 → 150x0.5=75, 保持 50% 比例
EARLY_EVAL_EPOCHS = (25, 50, 75, 100, 125)  # 早期诊断点, 仅记录走势; 不影响训练长度
FAST             = True   # A100 吞吐向: 关 deterministic, 开 cuDNN benchmark
BF16             = True   # BF16 autocast (require CUDA+bf16-supported)
COMPILE          = True   # 2026-11-29: owner requested compile for the short 2018 epochs (single-GPU trainer)
COMPILE_MODE     = "default"  # torch.compile 模式: default / reduce-overhead / max-autotune

# 模型 / Transformer
NUM_LAYERS          = 6   # Issue #290: HG-Rec reference encoder depth (6 enc / 4 dec)
NUM_DECODER_LAYERS  = 4
D_MODEL             = 128
D_FF                = 1024
NUM_HEADS           = 6
D_KV                = 64
DROPOUT_RATE        = 0.1
ACTIVATION_FUNCTION = "relu"
FEED_FORWARD_PROJ   = "relu"
DEVICE              = "cuda"  # DDP 路径下由 local_rank 覆盖, 非 DDP 时用此

# Optimizer
LR            = 0.003
WEIGHT_DECAY  = 0.05

# 路径 helper: _resolve_code_file 期望两个根: stage0 output 目录
# (含 train/valid/test + Amazon_2023_Instruments 子目录) 和 stage3 旧
# dataset/Amazon_2023_Instruments/ (stage2 直接落地的 item_sids_*.json).
SCRIPT_DIR = Path(__file__).resolve().parent
# === iter12: cosine LR schedule + 5% warmup (Loshchilov & Hutter 2017 SGDR) ===
# 让 stage3 训练在 epoch 200 后 LR 缓降, 帮助 valid/test 突破 0.06 ceiling.
# 2026-09-23 调整: 在 150 epoch 预算下, warmup 由 0.05->0.10(15 epoch, 0.3e-3->3e-3 更稳),
#                  LR_MIN_FACTOR 由 0.1->0.20 (末段 LR=6e-4 而非 3e-4, 末 10 epoch loss 仍在动,
#                  给末段精调更多空间).
USE_LR_SCHEDULER = True   # iter12: 启用 cosine annealing
LR_WARMUP_PCT   = 0.10    # 10% warmup (前 15 epoch 从 0.3e-3 升到 3e-3)
LR_MIN_FACTOR   = 0.20    # cosine 末端 LR = LR * 0.20 (= 6e-4, 旧 3e-4)

# Token / 数据集命名空间 (0 = 运行时由 train_dataset 覆盖)
VOCAB_SIZE    = 0
EOS_TOKEN_ID  = 0
PAD_TOKEN_ID  = 0
N_USER_TOKENS = 1
MAX_LEN       = 20

# 数据集 / 路径
DATASET_NAME  = "Amazon_2018_Instruments"
# Stage0 emits train/valid/test.parquet into results/stage0_build_parquet/.
# Stage3 reads from there directly -- the per-stage duplicate under
# stage3_T5Train/dataset/Amazon_2023_Instruments/ is obsolete.
DATASET_PATH  = "/home/wlia0047/ar57/wenyu/GeneRec/results/stage0_build_parquet_2018/"
# Stage1 keeps ``sentence_t5.npy`` (and sidecar ``item_ids.json``) at
# stage1_GeneEmbedding/output/ — declared here only so the contract is
# visible; stage3 itself does not consume them.
STAGE1_OUT_DIR = "/home/wlia0047/ar57/wenyu/GeneRec/stage1_GeneEmbedding/output"
SENT_EMB_NPY   = os.path.join(STAGE1_OUT_DIR, "sentence_t5.npy")
ITEM_IDS_JSON  = os.path.join(STAGE1_OUT_DIR, "item_ids.json")
# Stage2 RQ-VAE writes the per-variant item_sids_<variant>.json (the SID
# codebook) into either the project-level results/ root or the historical
# stage3_T5Train/dataset/Amazon_2023_Instruments/ folder.  ``_resolve_code_file``
# below checks a small set of fallback paths so the SID file is found
# regardless of which stage emits it (see CLAUDE.md §8: only ``main``
# branch touched; the fallback chain mirrors the upstream layout).
RESULTS_DIR    = "/home/wlia0047/ar57/wenyu/GeneRec/results"
STAGE2_RESULTS  = "/home/wlia0047/ar57/wenyu/GeneRec/results/stage2_RQ-VAE"
STAGE3_RESULTS = "/home/wlia0047/ar57/wenyu/GeneRec/results/stage3_T5Train"
CODEBOOK_SIZE = [256, 256, 256, 1]
CODE_PATH     = "/home/wlia0047/ar57/wenyu/GeneRec/results/stage2_RQ-VAE/TIGER_RQ-VAE/item_sids.json"
TRAIN_FILE    = "train.parquet"
VALID_FILE    = "valid.parquet"
TEST_FILE     = "test.parquet"
# === 按 RQ-VAE 变体分类输出目录 ===
# 从 CODE_PATH 文件名 (item_sids_<variant>.json) 自动派生 variant 名,
# 写入 LOG_PATH / SAVE_PATH 子目录, 让 test_final.json / ckpt 按 RQ-VAE 分类.
_RQVAE_VARIANT_MAP = {
    "item_sids.json":         "tiger",
    "item_sids_iter2.json":           "iter2",
    "item_sids_iter3.json":           "iter3",
    "item_sids_iter4.json":           "iter4",
    "item_sids_iter5.json":           "iter5_mixed_curvature_hhs",
    "item_sids_iter6.json":           "iter6",
    "item_sids_iter8.json":           "iter8_mgc_fixed_c",
    "item_sids_iter9.json":           "iter9",
    "item_sids_iter10.json":          "iter10_gumbel_softmax_anneal",
    "item_sids_iter11.json":          "iter11_L0_collapse_sk05",
    "item_sids_iter28.json":          "iter28_density_radial_alpha025",
    "item_sids_iter32.json":          "iter32_per_layer_hetero_c_sk_eps",
    "item_sids_iter33.json":          "iter33_per_item_curvature",
    "item_sids_iter12.json":          "iter12_L0_sk01",
    "item_sids_iter13.json":          "iter13_L0_sk005",
    "item_sids_iter14.json":          "iter14_L0_sk001",
    "item_sids_iter20.json":          "iter20_L0L1_05_sk05",
    "item_sids_iter23.json":          "iter23_dup2unique_iter20",
    "item_sids_iter24.json":          "iter24_collision_ext_iter20",
    "item_sids_iter23.json":          "iter25_dup2unique_L2_iter20",
    "item_sids_iter11.json":          "iter11_L0_collapse_sk05",
    "/home/wlia0047/ar57/wenyu/GeneRec/results/stage2_RQ-VAE/curvature_RQ-VAE/item_sids.json": "curvature_RQ-VAE_repaired",
    "/home/wlia0047/ar57/wenyu/GeneRec/results/stage2_RQ-VAE/TIGER_RQ-VAE/item_sids.json": "tiger",
}
RQVAE_VARIANT  = _RQVAE_VARIANT_MAP.get(CODE_PATH, "unknown_variant")
# 输出统一落到仓库 results/ 下, 跟 stage0/stage1/stage2 同层级.
LOG_PATH      = "/home/wlia0047/ar57/wenyu/GeneRec/results/stage3_T5Train/" + RQVAE_VARIANT + "/logs/"
SAVE_PATH     = "/home/wlia0047/ar57/wenyu/GeneRec/results/stage3_T5Train/" + RQVAE_VARIANT + "/ckpt/"
SEED          = 42

# 2026-11-15: 逐行记录预测用的 top-k SID（owner 要求）。
# 之前只记 target_rank（目标在第几名），丢掉了模型实际给出的商品与 SID，因此无法回答
# "错成了哪个 SID"。开启后 final test 会写 predictions/rank<r>.jsonl，每行一个测试样本：
#   global_row 全局测试行号；target_item/target_sid；target_rank；
#   topk[].item 预测商品；topk[].sid_generated 模型实际生成的 SID；topk[].sid_canonical 该商品的规范 SID。
SID_PREDICTION_DUMP = True
PER_USER_DUMP = False
# Issue #990: count-only test mode. It keeps the beam search and the metrics but
# turns off every trace/prediction artifact and the merge/derived post-processing.
COUNT_ONLY = os.environ.get("GENREC_COUNT_ONLY") == "1"
if COUNT_ONLY:
    SID_PREDICTION_DUMP = False
    RECORD_DECODE_TRACE = False


def normalize_test_flags() -> bool:
    """COUNT_ONLY must also defeat a launcher-forced per-user dump (issue #1019)."""
    global PER_USER_DUMP
    if COUNT_ONLY:
        PER_USER_DUMP = False
    return PER_USER_DUMP

class RunDirectoryNotPublishedError(RuntimeError):
    """The run-directory publication file exists but has no complete value."""


def _publish_run_dir(sync_dir, run_dir):
    destination = os.path.join(sync_dir, "run_dir.txt")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=sync_dir, prefix=".run_dir.", delete=False
    ) as temp_file:
        temp_file.write(run_dir + "\n")
        temp_path = temp_file.name
    os.replace(temp_path, destination)


def _read_run_dir(path):
    with open(path, encoding="utf-8") as run_dir_file:
        run_dir = run_dir_file.read().strip()
    if not run_dir:
        raise RunDirectoryNotPublishedError(
            f"run-directory publication at {path!r} is empty"
        )
    return run_dir

def global_row_index(rank, local_row_index, world_size):
    return rank + local_row_index * world_size

# 评估 / Screen
TOPK_LIST                = [5, 10]   # 必须包含 10 (RecBole 监控 ndcg@10)
BEAM_SIZE                = 20        # >= max(TOPK_LIST)
NO_EVAL                  = True      # 2026-09-22: 150 epoch 短训练关闭评估, 仅 train_loss 监控
SKIP_TEST                = False
TEST_ONLY_CKPT           = ""       # non-empty: skip training and test this checkpoint directly
SCREEN_BASELINE_LOG      = ""        # 早期对照旧 run Recall/NDCG 曲线; 空串 = 不启用
SCREEN_START_EPOCH       = 40
SCREEN_WINDOW            = 5
SCREEN_MIN_NDCG_GAIN      = 0.001
SCREEN_MIN_RECALL_GAIN   = 0.001
# Issue #290: fixed-length SID beam search (sid_beam_search.py). The parity flag runs both the
# generic generate() and the specialised search on every eval batch and reports token equality.
USE_SID_BEAM_SEARCH      = True   # vectorised scorer: token-identical to generate(), 14x faster on the test
SID_BEAM_PARITY          = False
SID_BEAM_PARITY_LIMIT    = 0       # >0: stop the debug eval after this many batches

# DataLoader
NUM_WORKERS          = 4  # 2026-09-24: 16 -> 4 (建议 <= 8; 64 fork 进程在 4-rank DDP 下反而慢)
PREFETCH_FACTOR      = 8
EXCLUDE_HISTORY      = True   # 评估时排除 seen items
NO_EXCLUDE_HISTORY   = False  # 拍平, 与 EXCLUDE_HISTORY 互斥, runtime 派生
PIN_MEMORY           = True   # 拍平后最终值, runtime 仍按 device 派生
NO_PIN_MEMORY        = False  # 拍平, 与 PIN_MEMORY 互斥, runtime 派生


def cleanup_distributed():
    # === R7-fix v5: dist.destroy_process_group 在多 NUMA 拓扑上挂住,
    # 用后台线程 + 短超时跑 destroy, 超时直接 os._exit 跳过 NCCL 退出. ===
    if dist.is_available() and dist.is_initialized():
        import threading
        _done = threading.Event()
        def _destroy():
            try:
                dist.destroy_process_group()
            finally:
                _done.set()
        _t = threading.Thread(target=_destroy, daemon=True)
        _t.start()
        if not _done.wait(timeout=10):
            # 10s 还没 destroy 完, 直接强制退出 (跳过 NCCL 收尾)
            os._exit(0)
        # 正常路径再走 return


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dataset_file(dataset_dir: Path, filename: str) -> Path:
    path = Path(filename)
    return path if path.is_absolute() else dataset_dir / path


def _resolve_code_file(dataset_dir: Path, requested: str) -> Path:
    """Resolve the SID codebook file ``CODE_PATH``.

    Post-Refactor (2026-09-23): stage2 RQ-VAE is expected to write
    ``item_sids_<variant>.json`` into ``results/stage2_RQ-VAE/<variant>/``
    (the project-wide ``results/`` root houses every stage's output
    independently).  Historical locations are checked as fallbacks so
    legacy checkpoints keep working.
    """
    requested_path = Path(requested)
    candidates = []
    if requested_path.is_absolute():
        candidates.append(requested_path)
    else:
        # Stage0 output root may also host the SID JSON for backward compat
        # (curvature_config.py names it "sids_for_hgrec.npy" but JSON is a
        # common alias).
        candidates.extend(
            [
                dataset_dir / requested_path,
                dataset_dir / (dataset_dir.name + requested_path.name),
            ]
        )

    # Layered fallback chain across the post-Refactor layout:
    # 1. stage2 RQ-VAE's per-variant output dirs (TIGER + curvature RQ-VAE
    #    each write to a slightly different shape).
    # 2. Historical stage3_T5Train/dataset/Amazon_2023_Instruments/ folder
    #    (where export_sids_for_stage3.py historically wrote the JSON).
    candidates.extend(
        [
            SCRIPT_DIR.parent / "results" / "stage2_RQ-VAE" / "TIGER_RQ-VAE" / requested_path,
            SCRIPT_DIR.parent / "results" / "stage2_RQ-VAE" / "curvature_RQ-VAE" / requested_path,
            SCRIPT_DIR.parent / "results" / "stage2_RQ-VAE" / requested_path,
            SCRIPT_DIR / "dataset" / "Amazon_2023_Instruments" / requested_path,
            SCRIPT_DIR / "dataset" / "Amazon_2023_Instruments"
            / ("Amazon_2023_Instruments" + requested_path.name),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    joined = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"SID file does not exist; checked: {joined}")


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stage2_input_provenance(code_file):
    """Capture the resolved input, not the requested filename or a nearby run."""
    sid = Path(code_file).resolve()
    repo = SCRIPT_DIR.parent
    export_path = sid.parent / "export_manifest.json"
    if not export_path.is_file():
        raise ValueError("missing Stage2 export provenance for actual SID: " + str(sid))
    export = json.loads(export_path.read_text(encoding="utf-8"))
    sid_sha = _sha256_file(sid)
    if export.get("sid_sha256") != sid_sha or export.get("tokens_match") is not True:
        raise ValueError("actual SID does not match Stage2 export provenance")
    named = export.get("checkpoint")
    if not named:
        raise ValueError("missing Stage2 checkpoint provenance")
    checkpoint = Path(named)
    checkpoint = checkpoint.resolve() if checkpoint.is_absolute() else (repo / checkpoint).resolve()
    if not checkpoint.is_file():
        raise ValueError("missing exact Stage2 checkpoint: " + str(checkpoint))
    checkpoint_sha = _sha256_file(checkpoint)
    if export.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError("actual Stage2 checkpoint does not match export provenance")
    result = {
        "sid_path": str(sid), "sid_sha256": sid_sha,
        "stage2_checkpoint": str(checkpoint),
        "stage2_checkpoint_sha256": checkpoint_sha,
        "stage2_export_manifest": str(export_path),
        "stage2_export_manifest_sha256": _sha256_file(export_path),
    }
    binding_path = sid.parent / "archive_binding.json"
    if binding_path.is_file():
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
        if (binding.get("sid", {}).get("sha256") != sid_sha
                or binding.get("checkpoint", {}).get("sha256") != checkpoint_sha):
            raise ValueError("Stage2 archive binding does not match actual SID/checkpoint")
        result.update(archive_binding=str(binding_path),
                      archive_binding_sha256=_sha256_file(binding_path),
                      stage2_run_id=binding.get("run_id"),
                      stage2_source_tree=binding.get("source_tree"))
    return result


def make_sample_collator(dataset: GenRecDataset, *, include_eval_metadata=False):
    """Create the [user, history SID..., EOS] TIGER input and target labels."""

    def sample_collator(item):
        history_tokens = [token for sid in item["history"] for token in sid]
        input_ids = [
            dataset.user_token_for(item["user"]),
            *history_tokens,
            dataset.eos_token,
        ]
        result = {
            "input_ids": input_ids,
            "labels": [*item["target"], dataset.eos_token],
        }
        if include_eval_metadata:
            result["target_item"] = int(item["target_item"])
            result["seen_item_ids"] = list(item["seen_item_ids"])
        return result

    return sample_collator


def _autocast_context(device, use_bf16):
    """Use A100-friendly BF16 autocast without changing the default path."""
    if use_bf16 and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _loader_options(config):
    """Return loader options that overlap CPU collation with GPU work."""
    options = {
        "num_workers": int(config["num_workers"]),
        "pin_memory": bool(config["pin_memory"]),
    }
    if options["num_workers"] > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = int(config["prefetch_factor"])
    return options


def train(model, train_loader, optimizer, device, epoch, *, use_bf16=False):
    model.train()
    total_loss = 0.0
    batches = 0
    for batch in tqdm(
        train_loader,
        ncols=100,
        desc=set_color(f"Training Epoch {epoch}", "pink"),
    ):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, use_bf16):
            loss, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        batches += 1
    return total_loss / max(batches, 1)


def sid_prediction_line(global_row, target_item, target_sid, target_rank, selected,
                        generated_sids, canonical_sids, checkpoint_sha256=None):
    """One JSON-serialisable dump line for a single test row.

    Kept as a plain function so the format can be checked without a GPU: the evaluator hands it the
    items it kept, the SID tuple each item was generated from (None for the deterministic fallback
    fill), and the item -> canonical SID table from the dataset.
    """
    def as_list(tokens):
        return None if tokens is None else [int(token) for token in tokens]

    return {
        "global_row": int(global_row),
        "target_item": int(target_item),
        "target_sid": as_list(target_sid),
        "sid_namespace": "token(raw+1)",
        "target_rank": None if target_rank is None else int(target_rank),
        "checkpoint_sha256": checkpoint_sha256,
        "topk": [
            {"item": int(item),
             "sid_generated": as_list(generated),
             "sid_canonical": as_list(canonical_sids.get(int(item)))}
            for item, generated in zip(selected, generated_sids)
        ],
    }


def resolve_test_checkpoint(best_checkpoint, ckpt_path):
    """The test weights must be the same file on every rank.

    ``best_checkpoint`` was assigned only inside the rank-0 save block, so ranks 1-3
    silently evaluated their final-epoch weights while rank 0 loaded the best-loss
    checkpoint. This helper resolves the shared path on every rank (issue #369).
    """
    if best_checkpoint is not None:
        return best_checkpoint
    candidate = os.path.join(ckpt_path, "HG_Rec_best.pth")
    return candidate if os.path.exists(candidate) else None


def evaluate(
    model,
    eval_loader,
    eval_dataset: GenRecDataset,
    topk_list,
    beam_size,
    device,
    *,
    exclude_history=True,
    use_bf16=False,
    sid_dump_path=None,
    sid_dump_rank=0,
    sid_dump_world=1,
    trace_dump_path=None,
    checkpoint_sha256=None,
):
    """Evaluate with RecBole's full item-level TIGER semantics.

    Generation stays on the GPU, while the small set of beam tuples is mapped
    back to item ids before metrics are computed. Invalid tuples, duplicate
    items and items in the complete seen history are skipped, then the
    deterministic item order fills a short list just like RecBole.

    The return value is the *raw* accumulator triple, not the normalized
    ratios: a per-shard run must be reducible by weighting each shard by its
    own ``n_eval``, and ratios cannot be re-weighted after the fact. Callers
    that hold the whole split reduce with :func:`reduce_metric_sums`.
    """
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.eval()
    topk_list = [int(k) for k in topk_list]
    if not topk_list:
        raise ValueError("topk_list must not be empty")
    max_k = max(topk_list)
    if beam_size < max_k:
        raise ValueError(f"beam_size ({beam_size}) must be >= max top-k ({max_k})")

    recall_sums = {k: 0.0 for k in topk_list}
    ndcg_sums = {k: 0.0 for k in topk_list}
    layer_counts = {"L1": 0, "L2": 0, "L3": 0, "full": 0}
    normalize_test_flags()
    if COUNT_ONLY and PER_USER_DUMP:
        raise ValueError("COUNT_ONLY and PER_USER_DUMP are mutually exclusive")
    per_user = [] if PER_USER_DUMP else None
    sid_dump = None
    _trace_rows = [] if trace_dump_path else None
    if sid_dump_path:
        from pathlib import Path as _Path
        _Path(sid_dump_path).parent.mkdir(parents=True, exist_ok=True)
        sid_dump = open(sid_dump_path, "w", encoding="utf-8")
    n_eval = 0
    with torch.inference_mode():
        from gpu_selection import build_code_tables
        _eval_code_keys, _eval_code_items = build_code_tables(
            eval_dataset.code_to_item, eval_dataset.max_sid_token, device)
        _eval_n_items = int(max(eval_dataset.item_to_code.keys())) + 1
        _eval_fallback = torch.tensor(
            list(eval_dataset.fallback_item_ids), dtype=torch.long, device=device)

        _batch_index = 0
        for batch in tqdm(
            eval_loader,
            ncols=100,
            desc=set_color("Evaluating", "pink"),
        ):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            batch_size = int(input_ids.shape[0])
            _batch_index += 1
            if SID_BEAM_PARITY and SID_BEAM_PARITY_LIMIT and _batch_index > SID_BEAM_PARITY_LIMIT:
                break
            _step_trace = None

            with _autocast_context(device, use_bf16):
                # === R7-fix v7: 显式 max_new_tokens = n_digit+1 (含 SOS),
                # 避免模型 generation_config.max_length 用训练期 n_digit=3 太短
                # 导致生成只有 4 token, slice 1:5 只能取 3 个 SID token ===
                _t_hf = 0.0
                # generate() only runs when it is the chosen path, or as the parity reference.
                if not USE_SID_BEAM_SEARCH or SID_BEAM_PARITY:
                    if SID_BEAM_PARITY:
                        torch.cuda.synchronize()
                        _t0 = time.time()
                    generated = raw_model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        num_beams=beam_size,
                        max_new_tokens=eval_dataset.n_digit + 1,
                    )
                    if SID_BEAM_PARITY:
                        torch.cuda.synchronize()
                        _t_hf = time.time() - _t0
                        _t0 = time.time()
                if USE_SID_BEAM_SEARCH or SID_BEAM_PARITY:
                    from sid_beam_search import sid_beam_search as _sid_search
                    _t5 = raw_model.model if hasattr(raw_model, "model") else raw_model
                    _custom = _sid_search(
                        _t5, input_ids, attention_mask,
                        beam_size=beam_size,
                        n_digit=eval_dataset.n_digit,
                        eos_token_id=_t5.config.eos_token_id,
                        pad_token_id=_t5.config.pad_token_id,
                        decoder_start_token_id=_t5.config.decoder_start_token_id,
                        target_tokens=batch["labels"][:, : eval_dataset.n_digit],
                    )
                    _step_trace = None
                    if isinstance(_custom, tuple):
                        _custom, _step_trace = _custom
                    if trace_dump_path is not None and _step_trace is None:
                        raise RuntimeError("decode trace requested without the SID beam search")
                    if COUNT_ONLY and _step_trace is None:
                        raise RuntimeError("COUNT_ONLY requires the SID beam search")
                    _t_custom = 0.0
                    if SID_BEAM_PARITY:
                        torch.cuda.synchronize()
                        _t_custom = time.time() - _t0
                    if SID_BEAM_PARITY:
                        _hf_tokens = generated.reshape(batch_size, beam_size, -1)[:, :, 1:1 + eval_dataset.n_digit]
                        _match = (_hf_tokens == _custom[:, :, 1:1 + eval_dataset.n_digit]).all(dim=-1)
                        _state = globals().setdefault(
                            "_SID_BEAM_PARITY_STATE",
                            {"rows": 0, "match": 0, "hf_time": 0.0, "custom_time": 0.0},
                        )
                        _state["rows"] += int(_match.numel())
                        if _state.get("batches", 0) == 0:
                            logging.info("SID_BEAM_PARITY_DEBUG hf=%s", _hf_tokens[0, :5].tolist())
                            logging.info("SID_BEAM_PARITY_DEBUG custom=%s", _custom[0, :5, 1:1 + eval_dataset.n_digit].tolist())
                            logging.info(
                                "SID_BEAM_PARITY_DEBUG first_token_match=%.3f",
                                float((_hf_tokens[0, :, 0] == _custom[0, :, 1]).float().mean()),
                            )
                        _state["batches"] = _state.get("batches", 0) + 1
                        _state["match"] += int(_match.sum())
                        _state["hf_time"] += float(_t_hf)
                        _state["custom_time"] += float(_t_custom)
                        logging.info(
                            "SID_BEAM_PARITY batch rows=%d match=%d total=%d/%d hf=%.1fs custom=%.1fs",
                            int(_match.numel()), int(_match.sum()), _state["match"], _state["rows"],
                            _state["hf_time"], _state["custom_time"],
                        )
                    if USE_SID_BEAM_SEARCH:
                        generated = _custom.reshape(batch_size * beam_size, -1)
            if generated.ndim != 2 or generated.shape[0] != batch_size * beam_size:
                raise ValueError(
                    "Generation must return [batch * beam, sequence] when using "
                    f"num_return_sequences=beam; got {tuple(generated.shape)}"
                )
            generated = generated.reshape(batch_size, beam_size, -1)
            sid_tokens = generated[:, :, 1 : 1 + eval_dataset.n_digit]
            if sid_tokens.shape[-1] != eval_dataset.n_digit:
                raise ValueError(
                    f"Generation returned SID width {sid_tokens.shape[-1]}, "
                    f"expected {eval_dataset.n_digit}"
                )

            target_items = batch.get("target_item")
            if target_items is None:
                target_sid_tokens = batch["labels"][:, : eval_dataset.n_digit]
                target_items = torch.as_tensor(
                    [
                        eval_dataset.code_to_item.get(
                            tuple(int(v) for v in row.tolist()), -1
                        )
                        for row in target_sid_tokens
                    ],
                    dtype=torch.long,
                )

            seen_items = batch.get("seen_item_ids")
            seen_mask = batch.get("seen_mask")

            # GPU mapping/filtering (gpu_selection): one searchsorted over the whole beam
            # tensor, [batch, n_items] boolean seen/duplicate masks, and a vectorised
            # fallback scan -- the same order and rules as the former per-user loop.
            from gpu_selection import select_items as _select_items
            _seen = seen_items.to(device, non_blocking=True) if seen_items is not None else None
            _seen_mask = seen_mask.to(device, non_blocking=True) if seen_mask is not None else None
            _selected, _from_fallback = _select_items(
                sid_tokens,
                _eval_code_keys,
                _eval_code_items,
                _eval_n_items,
                max_k,
                seen_items=_seen if exclude_history else None,
                seen_mask=_seen_mask if exclude_history else None,
                fallback=_eval_fallback,
                max_token=eval_dataset.max_sid_token,
            )
            selected_cpu = _selected.cpu()
            from_fallback_cpu = _from_fallback.cpu()
            target_items_cpu = target_items.detach().cpu().tolist()
            targets_gpu = torch.tensor(target_items_cpu, dtype=torch.long, device=device)
            hits = _selected.eq(targets_gpu.unsqueeze(1))
            has_hit = hits.any(dim=1)
            ranks_gpu = torch.where(has_hit, hits.float().argmax(dim=1), torch.full_like(targets_gpu, -1))
            ranks_cpu = ranks_gpu.cpu().tolist()
            if COUNT_ONLY:
                _step = _step_trace if "_step_trace" in locals() else None
                if _step is None:
                    raise RuntimeError("COUNT_ONLY requires the SID beam search")
                for _layer in ("L1", "L2", "L3"):
                    layer_counts[_layer] += int(_step[f"{_layer}_survived"].sum())
                layer_counts["full"] += int(has_hit.sum())
            if _trace_rows is not None:
                _target_tokens = batch["labels"][:, : eval_dataset.n_digit].to(device)
                _match = (sid_tokens == _target_tokens.unsqueeze(1)).all(dim=-1)
                _in_final = _match.any(dim=1)
                _sid_rank = torch.where(_in_final, _match.float().argmax(dim=1),
                                        torch.full_like(targets_gpu, -1))
                _rows = np.arange(batch_size) + n_eval
                _trace_rows.append({
                    "global_row": np.asarray([global_row_index(sid_dump_rank, int(r), sid_dump_world)
                                              for r in _rows], dtype=np.int64),
                    "target_item": targets_gpu.cpu().numpy(),
                    "target_sid": np.asarray([
                        eval_dataset.item_to_code.get(int(item), [-1, -1, -1, -1])[:4]
                        for item in target_items_cpu], dtype=np.int64),
                    "hit": has_hit.cpu().numpy(),
                    "item_rank": ranks_gpu.cpu().numpy(),
                    "sid_in_final": _in_final.cpu().numpy(),
                    "sid_final_rank": _sid_rank.cpu().numpy(),
                    **{key: _step_trace[key].cpu().numpy() for key in _step_trace},
                })
            for row_index in range(batch_size):
                rank_value = int(ranks_cpu[row_index])
                if rank_value < 0:
                    rank_value = None
                if PER_USER_DUMP:
                    per_user.append(
                        {
                            "local_row_index": n_eval + row_index,
                            "target_rank": rank_value,
                        }
                    )
                if sid_dump is not None:
                    selected = selected_cpu[row_index].tolist()
                    generated_for_row = [
                        None if bool(from_fallback_cpu[row_index, slot])
                        else eval_dataset.item_to_code.get(item)
                        for slot, item in enumerate(selected)
                    ]
                    sid_dump.write(json.dumps(sid_prediction_line(
                        global_row_index(sid_dump_rank, n_eval + row_index, sid_dump_world),
                        int(target_items_cpu[row_index]),
                        eval_dataset.item_to_code.get(int(target_items_cpu[row_index])),
                        rank_value,
                        selected,
                        generated_for_row,
                        eval_dataset.item_to_code,
                        checkpoint_sha256,
                    )) + "\n")
                if rank_value is not None:
                    for k in topk_list:
                        if rank_value < k:
                            recall_sums[k] += 1.0
                            ndcg_sums[k] += 1.0 / math.log2(rank_value + 2.0)
            n_eval += batch_size

    if sid_dump is not None:
        sid_dump.flush()
        sid_dump.close()
    if _trace_rows is not None:
        merged = {key: np.concatenate([row[key] for row in _trace_rows]) for key in _trace_rows[0]}
        if "forced_hit" not in merged:
            merged["forced_hit"] = np.full(len(merged["hit"]), -1, dtype=np.int64)
        for key in ("target_item", "hit", "item_rank", "sid_in_final", "sid_final_rank", "forced_hit"):
            merged[key] = merged[key].astype(np.int64)
        np.savez(trace_dump_path, **merged)
    if n_eval == 0:
        raise ValueError("Cannot evaluate an empty split")
    if COUNT_ONLY:
        return recall_sums, ndcg_sums, n_eval, layer_counts
    if PER_USER_DUMP:
        return recall_sums, ndcg_sums, n_eval, per_user
    return recall_sums, ndcg_sums, n_eval


def layer_hit_summary(counts, n_eval):
    """Issue #990: integer layer hits plus first-loss and conditional survival."""
    l1, l2, l3, full = (int(counts.get(k, 0)) for k in ("L1", "L2", "L3", "full"))
    return {
        "L1": l1, "L2": l2, "L3": l3, "full": full,
        "L1_first_loss": int(n_eval) - l1,
        "L2_first_loss": int(n_eval) - l2,
        "L3_first_loss": int(n_eval) - l3,
        "L2_given_L1": (l2 / l1) if l1 else None,
        "L3_given_L2": (l3 / l2) if l2 else None,
    }


def reduce_metric_sums(shards):
    """Combine per-shard ``(recall_sums, ndcg_sums, n_eval)`` into global metrics.

    Each shard accumulates unnormalized hit counts and gains over its own
    samples, so the reduction is a plain sum and the denominators sum too.
    This keeps the result identical to evaluating the whole split in one pass
    regardless of how the split was partitioned.
    """
    recall_sums: dict[int, float] = {}
    ndcg_sums: dict[int, float] = {}
    n_eval = 0
    for shard_recalls, shard_ndcgs, shard_n in shards:
        if shard_n <= 0:
            continue
        n_eval += int(shard_n)
        for key, value in shard_recalls.items():
            recall_sums[key] = recall_sums.get(key, 0.0) + value
        for key, value in shard_ndcgs.items():
            ndcg_sums[key] = ndcg_sums.get(key, 0.0) + value
    if n_eval == 0:
        raise ValueError("Cannot reduce empty evaluation shards")
    recalls = {f"recall@{k}": recall_sums[k] / n_eval for k in sorted(recall_sums)}
    ndcgs = {f"ndcg@{k}": ndcg_sums[k] / n_eval for k in sorted(ndcg_sums)}
    return recalls, ndcgs, n_eval


def _build_dataset(config, filename, mode, code_file):
    # Post-stage0: train/valid/test sit directly inside ``DATASET_PATH``;
    # ``DATASET_NAME`` is preserved only as a log/ckpt path segment below.
    dataset_dir = Path(config["dataset_path"])
    return GenRecDataset(
        dataset_path=_dataset_file(dataset_dir, filename),
        code_path=code_file,
        mode=mode,
        codebook_size=config["codebook_size"],
        max_len=config["max_len"],
        PAD_TOKEN=config["pad_token_id"] if "pad_token_id" in config else 0,
        n_user_tokens=config["n_user_tokens"],
    )


def _load_validation_curve(path):
    """Read validation Recall/NDCG pairs from a previous run's log.

    The checkpoint is never loaded and no weights are reused.  The curve is
    only a cheap decision boundary for rejecting an unpromising SID candidate
    before spending the full T5 schedule on it.
    """
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"screen baseline log does not exist: {path}")
    curve = {}
    current_epoch = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        epoch_match = re.search(r"Epoch\s+(\d+)/", line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
        if current_epoch is None:
            continue
        recall_match = re.search(r"recall@10['\"]?:\s*([0-9.eE+-]+)", line)
        if recall_match and "Validation recall" in line:
            curve.setdefault(current_epoch, {})["recall@10"] = float(recall_match.group(1))
        ndcg_match = re.search(r"ndcg@10['\"]?:\s*([0-9.eE+-]+)", line)
        if ndcg_match and "Validation ndcg" in line:
            curve.setdefault(current_epoch, {})["ndcg@10"] = float(ndcg_match.group(1))
    return {
        epoch: metrics
        for epoch, metrics in curve.items()
        if "recall@10" in metrics and "ndcg@10" in metrics
    }


def _baseline_metrics_at(curve, epoch):
    """Use the same epoch when available, otherwise the latest earlier one."""
    if epoch in curve:
        return curve[epoch]
    earlier = [candidate for candidate in curve if candidate <= epoch]
    return curve[max(earlier)] if earlier else None


def _enforce_stage4_sid_gate():
    """Issue1209: every training launch must present a valid hard-gate receipt."""
    if int(NUM_EPOCHS) <= 0:
        return
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from tools.stage3_runtime.sid_quality import verify_gate_receipt
    verdict = verify_gate_receipt(CODE_PATH)
    if not verdict.get("allow"):
        raise RuntimeError("Stage4 SID admission gate blocked training: "
                           + str(verdict.get("reason")))


def main():
    _enforce_stage4_sid_gate()
    # === 训练/模型配置: 0 argparse, 全部硬编码模块常量 (CLAUDE.md §4) ===
    config = {
        # 训练/吞吐
        "batch_size":       BATCH_SIZE,
        "infer_size":       INFER_SIZE,
        "num_epochs":       NUM_EPOCHS,
        "eval_interval":    EVAL_INTERVAL,
        "eval_start_epoch": EVAL_START_EPOCH,
        "early_eval_epochs": EARLY_EVAL_EPOCHS,
        "fast":             FAST,
        "bf16":             BF16,
        "use_lr_scheduler": USE_LR_SCHEDULER,
        "lr_warmup_pct":    LR_WARMUP_PCT,
        "lr_min_factor":    LR_MIN_FACTOR,
        "compile":          COMPILE,
        "compile_mode":     COMPILE_MODE,
        # 模型
        "num_layers":           NUM_LAYERS,
        "num_decoder_layers":   NUM_DECODER_LAYERS,
        "d_model":              D_MODEL,
        "d_ff":                 D_FF,
        "num_heads":            NUM_HEADS,
        "d_kv":                 D_KV,
        "dropout_rate":         DROPOUT_RATE,
        "activation_function":  ACTIVATION_FUNCTION,
        "feed_forward_proj":    FEED_FORWARD_PROJ,
        "device":               DEVICE,
        # Optimizer
        "lr":           LR,
        "weight_decay": WEIGHT_DECAY,
        # Token
        "vocab_size":    VOCAB_SIZE,
        "eos_token_id":  EOS_TOKEN_ID,
        "pad_token_id":  PAD_TOKEN_ID,
        "n_user_tokens": N_USER_TOKENS,
        "max_len":       MAX_LEN,
        # 数据/路径
        "dataset_name":  DATASET_NAME,
        "dataset_path":  DATASET_PATH,
        "codebook_size": CODEBOOK_SIZE,
        "code_path":     CODE_PATH,
        "train_file":    TRAIN_FILE,
        "valid_file":    VALID_FILE,
        "test_file":     TEST_FILE,
        "log_path":      LOG_PATH,
        "save_path":     SAVE_PATH,
        "seed":          SEED,
        # 评估/Screen
        "topk_list":                TOPK_LIST,
        "beam_size":                BEAM_SIZE,
        "no_eval":                  NO_EVAL,
        "skip_test":                SKIP_TEST,
        "screen_baseline_log":      SCREEN_BASELINE_LOG,
        "screen_start_epoch":       SCREEN_START_EPOCH,
        "screen_window":            SCREEN_WINDOW,
        "screen_min_ndcg_gain":     SCREEN_MIN_NDCG_GAIN,
        "screen_min_recall_gain":   SCREEN_MIN_RECALL_GAIN,
        # DataLoader (含拍平别名, 供 line 576-582 runtime 派生)
        "num_workers":         NUM_WORKERS,
        "prefetch_factor":     PREFETCH_FACTOR,
        "exclude_history":     EXCLUDE_HISTORY,
        "no_exclude_history":  NO_EXCLUDE_HISTORY,
        "pin_memory":          PIN_MEMORY,
        "no_pin_memory":       NO_PIN_MEMORY,
    }
    if config["n_user_tokens"] <= 0:
        raise ValueError("RecBole TIGER requires --n_user_tokens >= 1")
    if 10 not in config["topk_list"]:
        raise ValueError("topk_list must contain 10 because RecBole monitors ndcg@10")
    if config["beam_size"] < max(config["topk_list"]):
        raise ValueError("beam_size must be at least the largest requested top-k")
    if config["num_workers"] < 0 or config["prefetch_factor"] <= 0:
        raise ValueError("num_workers must be >= 0 and prefetch_factor must be > 0")
    if config["eval_interval"] <= 0 and not config["no_eval"]:
        raise ValueError("eval_interval must be a positive integer unless --no_eval is set")
    if config["eval_start_epoch"] <= 0 and not config["no_eval"]:
        raise ValueError("eval_start_epoch must be positive unless --no_eval is set")
    if config["screen_start_epoch"] <= 0 or config["screen_window"] <= 0:
        raise ValueError("screen_start_epoch and screen_window must be positive")
    if config["screen_min_ndcg_gain"] < 0 or config["screen_min_recall_gain"] < 0:
        raise ValueError("screen gains must be non-negative")

    # issue #975: deterministic opt-in per arm (marker file) or per process (env).
    deterministic_mode = (os.environ.get("GENREC_DETERMINISTIC") == "1"
                          or (Path(__file__).resolve().parents[1] / "results" / "stage3_T5Train"
                              / str(RQVAE_VARIANT) / "DETERMINISTIC").is_file())
    config["deterministic"] = bool(deterministic_mode)
    if deterministic_mode:
        config["fast"] = False
        config["compile"] = False
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    if config["fast"]:
        # The default remains deterministic for reproducibility.  This opt-in
        # path is useful on A100 when throughput is the priority.
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        if config["device"].startswith("cuda") and torch.cuda.is_available():
            device = torch.device(config["device"])
        else:
            device = torch.device("cpu")
    if config["bf16"]:
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("--bf16 requires a CUDA GPU with BF16 support")
    set_seed(config["seed"])

    # 单卡布局: 只缩 infer batch。INFER_SIZE 是每 rank 值, beam=20 的生成峰值随 batch
    # 线性涨, 4 卡时它在 46GB 卡上才装得下, 单卡 (40GB) 改用 SINGLE_GPU_INFER_SIZE;
    # infer batch 不进指标 (每行独立 beam search, 按行 reduce), 所以不改变 test 数字。
    # train 的 BATCH_SIZE 一律不动: 单卡 peak 等于今天 4 卡里每张卡的 peak。world_size=4
    # 时本段不生效, 4 卡路径逐值不变。
    launch_mode = "single-gpu" if world_size == 1 else f"ddp{world_size}"
    validate_frozen_batch(config, world_size)
    if world_size < REFERENCE_WORLD_SIZE:
        config["infer_size"] = SINGLE_GPU_INFER_SIZE
    if rank == 0:
        print(
            f"[layout] mode={launch_mode} world_size={world_size} "
            f"train_batch={config['batch_size']}/process "
            f"global_train_batch={config['batch_size'] * world_size} "
            f"infer_batch={config['infer_size']}/process "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
            flush=True,
        )

    screen_curve = _load_validation_curve(config["screen_baseline_log"])
    if config["screen_baseline_log"] and not screen_curve:
        raise ValueError(
            f"No complete Validation recall/ndcg pairs found in {config['screen_baseline_log']}"
        )

    dataset_dir = Path(config["dataset_path"])
    code_file = _resolve_code_file(dataset_dir, config["code_path"])
    input_provenance = _stage2_input_provenance(code_file)
    trainer_sha256 = _sha256_file(Path(__file__).resolve())
    train_dataset = _build_dataset(config, config["train_file"], "train", code_file)
    valid_dataset = (
        _build_dataset(config, config["valid_file"], "evaluation", code_file)
        if not config["no_eval"]
        else None
    )
    if _sha256_file(code_file) != input_provenance["sid_sha256"]:
        raise ValueError("SID changed while constructing Stage3 datasets")

    # Runtime-derived config (就地赋值, 模块常量不动; line 584 之后无代码读 no_exclude_history/no_pin_memory, 故保留可见性)
    config["vocab_size"] = train_dataset.vocab_size if config["vocab_size"] == 0 else config["vocab_size"]
    config["eos_token_id"] = train_dataset.eos_token if config["eos_token_id"] == 0 else config["eos_token_id"]
    config["sid_length"] = train_dataset.n_digit
    config["max_token_seq_len"] = train_dataset.max_token_seq_len
    config["decoder_start_token_id"] = config["pad_token_id"]
    config["exclude_history"] = not config["no_exclude_history"]
    config["pin_memory"] = device.type == "cuda" and not config["no_pin_memory"]

    if rank == 0:
        cur_time = get_local_time()
        log_path = os.path.join(config["log_path"], config["dataset_name"], cur_time)
        ckpt_path = os.path.join(config["save_path"], config["dataset_name"], cur_time)
        ensure_dir(log_path)
        ensure_dir(ckpt_path)
        # Publish the run directory name so every rank can write its test shard
        # into the same directory. This is a file hand-off, not a collective,
        # which is what keeps the eval path off NCCL entirely (see the
        # R7-fix notes: collectives deadlock on this multi-NUMA topology).
        _run_dir_sync = os.path.join(config["log_path"], "_ddp_sync")
        os.makedirs(_run_dir_sync, exist_ok=True)
        _publish_run_dir(_run_dir_sync, cur_time)
        logging.basicConfig(
            filename=os.path.join(log_path, "HG_Rec.log"),
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )
        logging.info("Configuration: %s", config)
        print(
            f"[RecBole-aligned] train={len(train_dataset)} "
            f"valid={len(valid_dataset) if valid_dataset is not None else 'skipped'} "
            f"num_items={train_dataset.num_items} vocab={config['vocab_size']} "
            f"eos={config['eos_token_id']} n_digit={train_dataset.n_digit} "
            f"beam={config['beam_size']} topk={config['topk_list']} exclude_history={config['exclude_history']}",
            flush=True,
        )
        if config["bf16"]:
            print("[AMP] BF16 autocast enabled for train/eval", flush=True)
    if rank != 0:
        log_path = ckpt_path = None
    # One startup collective, before training: the run directory name must be the
    # SAME on every rank. The file hand-off alone is not enough, because the file
    # survives the previous run: a rank that starts after rank 0 has created the
    # new directory but before it has rewritten the file reads the OLD name and
    # writes its test shard into the previous run's directory, where the reduction
    # never finds it (this happened: ranks 2 and 3 wrote into the run before).
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        _payload = [cur_time if rank == 0 else None]
        dist.broadcast_object_list(_payload, src=0)
        cur_time = _payload[0]
        if rank != 0:
            log_path = os.path.join(config["log_path"], config["dataset_name"], cur_time)
            ckpt_path = os.path.join(config["save_path"], config["dataset_name"], cur_time)
    if rank != 0 and log_path is None:
        # Single-process path or a group that could not be asked: fall back to the
        # file hand-off, and require it to be FRESH (not older than this process).
        _run_dir_file = os.path.join(config["log_path"], "_ddp_sync", "run_dir.txt")
        _deadline_run = time.time() + 300
        _started = time.time()
        while True:
            if time.time() > _deadline_run:
                raise RuntimeError("rank 0 never published the run directory name")
            if os.path.exists(_run_dir_file):
                try:
                    _value = _read_run_dir(_run_dir_file)
                except RunDirectoryNotPublishedError:
                    _value = None
                if _value and os.path.getmtime(_run_dir_file) >= _started - 60:
                    cur_time = _value
                    log_path = os.path.join(config["log_path"], config["dataset_name"], cur_time)
                    ckpt_path = os.path.join(config["save_path"], config["dataset_name"], cur_time)
                    break
            time.sleep(0.5)

    train_collator = make_sample_collator(train_dataset)
    eval_collator = (
        make_sample_collator(valid_dataset, include_eval_metadata=True)
        if valid_dataset is not None
        else None
    )
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=config["seed"],
            drop_last=False,
        )
        if is_ddp
        else None
    )
    loader_options = _loader_options(config)
    train_loader = GenRecDataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=train_sampler is None,
        sampler=train_sampler,
        sample_collator=train_collator,
        max_token_seq_len=train_dataset.max_token_seq_len,
        **loader_options,
    )
    valid_sampler = (
        DistributedSampler(
            valid_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            seed=config["seed"],
            drop_last=False,
        )
        if is_ddp and valid_dataset is not None
        else None
    )
    valid_loader = (
        GenRecDataLoader(
            valid_dataset,
            batch_size=config["infer_size"],
            shuffle=False,
            sampler=valid_sampler,
            sample_collator=eval_collator,
            max_token_seq_len=valid_dataset.max_token_seq_len,
            include_seen=True,
            **loader_options,
        )
        if valid_dataset is not None
        else None
    )
    # === R7-fix: rank-0-only validation 用的 full (non-sharded) loader ===
    # 4 卡 DDP 时 valid_sampler 是 DistributedSampler, 分片给 4 个 rank;
    # 这里给 rank 0 一个非分片的全集 loader, 单卡 eval 全部 valid 用户,
    # 彻底绕开 NCCL all_reduce 在多 NUMA 拓扑上的死锁.
    valid_loader_full = (
        GenRecDataLoader(
            valid_dataset,
            batch_size=config["infer_size"],
            shuffle=False,
            sampler=None,
            sample_collator=eval_collator,
            max_token_seq_len=valid_dataset.max_token_seq_len,
            include_seen=True,
            **loader_options,
        )
        if valid_dataset is not None and rank == 0
        else None
    )

    model = HG_Rec(config).to(device)
    train_model = model
    if config["compile"]:
        # DDP + torch.compile works since PyTorch 2.0; only the legacy
        # `--fast` benchmark path was single-GPU only. We removed the guard
        # so users can opt into compile on multi-GPU DDP runs.
        # genrec_env currently contains a newer torch package together with an
        # older top-level functorch compatibility package.  torch.compile
        # imports functorch.compile, whose eager import expects this debug-only
        # symbol even though current inductor paths do not use it.  Bridge the
        # renamed symbol locally instead of changing the shared environment.
        import torch._functorch.partitioners as _partitioners
        if (
            not hasattr(_partitioners, "draw_joint_graph")
            and hasattr(_partitioners, "draw_graph")
        ):
            _partitioners.draw_joint_graph = _partitioners.draw_graph
            if rank == 0:
                print(
                    "[CompileCompat] aliased draw_joint_graph -> draw_graph",
                    flush=True,
                )
        train_model = torch.compile(model, mode=config["compile_mode"], dynamic=False)
        if rank == 0:
            logging.info("torch.compile enabled for training with mode=%s", config["compile_mode"])
            print(
                f"[Compile] torch.compile enabled for training ({config['compile_mode']}); evaluation remains uncompiled",
                flush=True,
            )
    if rank == 0:
        print(model.n_parameters, flush=True)
        logging.info(model.n_parameters)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    # === iter12: cosine LR schedule + 5% warmup ===
    scheduler = None
    if config.get("use_lr_scheduler", False):
        from torch.optim.lr_scheduler import LambdaLR
        import math
        total_epochs = int(config["num_epochs"])
        warmup_epochs = max(1, int(total_epochs * config["lr_warmup_pct"]))
        def _lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                # linear warmup: lr/10 → lr
                return (0.1 + 0.9 * (epoch + 1) / warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return float(config["lr_min_factor"] + (1.0 - config["lr_min_factor"]) * cosine)
        scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_monitor = -1.0
    best_train_loss = float("inf")
    best_checkpoint = None
    screen_best_ndcg_gain = float("-inf")
    screen_best_recall_gain = float("-inf")
    screen_decided = not bool(screen_curve)
    screen_passed = None
    screen_failed = False
    screen_history = []
    # === 2026-09-22: 全程训练数据 JSONL 收集器 ===
    _metrics_path = os.path.join(log_path, "training_metrics.jsonl") if (rank == 0 and log_path is not None) else None
    _metrics_lock = threading.Lock() if (rank == 0 and log_path is not None) else None
    _T0 = time.time()
    def _record(event, **fields):
        if _metrics_path is None:
            return
        rec = {"event": event, "timestamp": time.time(), "wall_time_s": round(time.time() - _T0, 3)}
        rec.update(fields)
        with _metrics_lock:
            with open(_metrics_path, "a", encoding="utf-8") as _fh:
                _fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                _fh.flush()
                try:
                    os.fsync(_fh.fileno())
                except OSError:
                    pass
    # The digest of the SID file this run reads: the pairing of a run with a
    # table is otherwise only arguable, because the path holds a different table
    # after every Stage 2 run of that arm. With the digest in the run's own
    # record, the pair is a fact and not a reconstruction.
    _code_sha256 = ""
    try:
        import hashlib as _hashlib
        _code_sha256 = _hashlib.sha256(open(config["code_path"], "rb").read()).hexdigest()
    except OSError:
        _code_sha256 = ""
    _record("train_start", num_epochs=config["num_epochs"], no_eval=config["no_eval"], batch_size=config["batch_size"], infer_size=config["infer_size"], global_train_batch=config["batch_size"] * world_size, launch_mode=launch_mode, code_path=config["code_path"], code_path_sha256=_code_sha256, variant=config.get("variant", "unknown_variant"), log_path=log_path, ckpt_path=ckpt_path, rank=rank, world_size=world_size, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    # === R7-fix v6: 共享信号目录 (所有 rank 都知道, 与 ckpt_path 无关) ===
    _ddp_sync_dir = os.path.join(config["log_path"], "_ddp_sync")
    if rank == 0:
        os.makedirs(_ddp_sync_dir, exist_ok=True)
    _validation_sync_file = os.path.join(_ddp_sync_dir, "validation_done.txt")
    _shutdown_file = os.path.join(_ddp_sync_dir, "shutdown_signal.txt")
    for epoch in range(1, config["num_epochs"] + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        _epoch_t0 = time.time()
        train_loss = train(
            train_model,
            train_loader,
            optimizer,
            device,
            epoch,
            use_bf16=config["bf16"],
        )
        _epoch_train_time_s = round(time.time() - _epoch_t0, 3)
        if scheduler is not None:
            scheduler.step()
        if rank == 0:
            logging.info("Epoch %d/%d train_loss=%s", epoch, config["num_epochs"], train_loss)
            cur_lr = optimizer.param_groups[0]["lr"]
            n_ep = config["num_epochs"]
            print(
                f"[train] epoch={epoch}/{n_ep} done loss={train_loss:.6f} lr={cur_lr:.3e} "
                f"best_recall@10={best_monitor:.6f}",
                flush=True,
            )
            _record("train", epoch=epoch, loss=train_loss, lr=cur_lr, best_recall_at_10=best_monitor, best_train_loss=best_train_loss, epoch_train_time_s=_epoch_train_time_s, cumulative_time_s=round(time.time() - _T0, 3))

        if is_ddp:
            dist.barrier()
        should_validate = False
        if config["no_eval"] and rank == 0:
            if train_loss < best_train_loss:
                best_train_loss = train_loss
                best_checkpoint = os.path.join(ckpt_path, "HG_Rec_best.pth")
                raw_model = model.module if hasattr(model, "module") else model
                torch.save(raw_model.state_dict(), best_checkpoint)
                logging.info("Best train loss=%s; saved %s", best_train_loss, best_checkpoint)
                _record("ckpt_saved", epoch=epoch, path=best_checkpoint, reason="new_best_train_loss", best_train_loss=best_train_loss)
        elif not config["no_eval"] and rank == 0:
            should_validate = (
                epoch >= config["eval_start_epoch"]
                and (epoch - config["eval_start_epoch"]) % config["eval_interval"] == 0
            ) or (epoch == config["num_epochs"]) or (epoch in config["early_eval_epochs"])
        if not config["no_eval"] and should_validate:
            # === R7-fix v2: 完全消除 validation 阶段的所有 NCCL collective ===
            # 上一版还保留了 dist.barrier() + dist.broadcast(monitor_tensor, src=0),
            # 在多 NUMA 拓扑上仍会死锁 (cuStreamSynchronize 60+ min).
            # 现在: rank 0 单卡 eval, 写结果到共享文件, 其他 rank 完全跳过 collective,
            # 通过共享文件仅同步 validation 完成状态; validation 不得终止训练.
            # 信号文件目录: 所有 rank 都能计算 (LOG_PATH 硬编码, 与 ckpt_path 无关)
            if rank == 0:
                _t_valid_start = time.time()
                n_ep = config["num_epochs"]
                print(
                    f"[valid] epoch={epoch}/{n_ep} START (single_rank beam={config['beam_size']} topk={config['topk_list']})",
                    flush=True,
                )
                _valid_eval = evaluate(
                    model,
                    valid_loader_full,
                    valid_dataset,
                    config["topk_list"],
                    config["beam_size"],
                    device,
                    exclude_history=config["exclude_history"],
                    use_bf16=config["bf16"],
                )
                if PER_USER_DUMP:
                    recalls, ndcgs, n_eval_local, _ = _valid_eval
                else:
                    recalls, ndcgs, n_eval_local = _valid_eval
                # Single full-split pass: reduce the raw accumulators straight
                # back to the global ratios.
                recalls, ndcgs, n_eval_total = reduce_metric_sums(
                    [(recalls, ndcgs, n_eval_local)]
                )
                _t_valid_elapsed = time.time() - _t_valid_start
                print(
                    f"[valid] epoch={epoch} rank=0/0 DONE "
                    f"n_eval={n_eval_total} elapsed={_t_valid_elapsed:.1f}s",
                    flush=True,
                )
                logging.info("Validation recall=%s", recalls)
                logging.info("Validation ndcg=%s", ndcgs)
                print(
                    f"[valid] epoch={epoch} n_eval={n_eval_total} recall={recalls} ndcg={ndcgs}",
                    flush=True,
                )
                monitor_value = recalls["recall@10"]
                if epoch in config["early_eval_epochs"]:
                    # 早期诊断 eval, 仅记录, 不影响 best_monitor / ckpt / 训练长度
                    logging.info(
                        "[early-val diagnostic] epoch=%d n_eval=%d recall=%s ndcg=%s",
                        epoch, n_eval_total, recalls, ndcgs,
                    )
                    print(
                        f"[early-val] epoch={epoch} n_eval={n_eval_total} "
                        f"recall={recalls} ndcg={ndcgs} (diagnostic only; training always continues)",
                        flush=True,
                    )
                elif monitor_value > best_monitor:
                    best_monitor = monitor_value
                    best_checkpoint = os.path.join(ckpt_path, "HG_Rec_best.pth")
                    raw_model = model.module if hasattr(model, "module") else model
                    torch.save(raw_model.state_dict(), best_checkpoint)
                    logging.info("Best Recall@10=%s; saved %s", best_monitor, best_checkpoint)
                    print(
                        f"[valid] epoch={epoch} new best Recall@10={best_monitor:.6f} -> {best_checkpoint}",
                        flush=True,
                    )
                    _record("valid", epoch=epoch, n_eval=n_eval_total, valid_elapsed_s=_t_valid_elapsed, recall_at_5=recalls["recall@5"], recall_at_10=recalls["recall@10"], ndcg_at_5=ndcgs["ndcg@5"], ndcg_at_10=ndcgs["ndcg@10"], ndcg_at_20=ndcgs.get("ndcg@20"), monitor_value=monitor_value, best_recall_at_10=best_monitor, is_new_best=True)
                    _record("ckpt_saved", epoch=epoch, path=best_checkpoint, reason="new_best_valid", recall_at_10=best_monitor)
                else:
                    logging.info(
                        "Recall@10 did not improve; training continues through the fixed epoch budget"
                    )
                    print(
                        f"[valid] epoch={epoch} no Recall@10 improvement "
                        f"(current={monitor_value:.6f}, best={best_monitor:.6f}); training continues",
                        flush=True,
                    )
                    _record("valid", epoch=epoch, n_eval=n_eval_total, valid_elapsed_s=_t_valid_elapsed, recall_at_5=recalls["recall@5"], recall_at_10=recalls["recall@10"], ndcg_at_5=ndcgs["ndcg@5"], ndcg_at_10=ndcgs["ndcg@10"], ndcg_at_20=ndcgs.get("ndcg@20"), monitor_value=monitor_value, best_recall_at_10=best_monitor, is_new_best=False)

                # Rank 0 publishes only "validation finished for this epoch".
                # This is synchronization, never a stop/continue decision.
                with open(_validation_sync_file, "w", encoding="utf-8") as _fh:
                    _fh.write(f"{epoch}\n")
            else:
                # Non-rank-0 workers wait until rank 0 finishes validation for this epoch.
                _wait_start = time.time()
                while True:
                    if os.path.exists(_validation_sync_file):
                        with open(_validation_sync_file, "r", encoding="utf-8") as _fh:
                            _sig_line = _fh.readline().strip()
                        if _sig_line and int(_sig_line) == epoch:
                            break
                    if time.time() - _wait_start > 120:
                        raise RuntimeError(
                            f"rank {rank} waited 120s for validation completion at epoch {epoch}"
                        )
                    time.sleep(1.0)

            if rank == 0 and screen_curve and epoch >= config["screen_start_epoch"] and not screen_decided:
                baseline = _baseline_metrics_at(screen_curve, epoch)
                if baseline is not None:
                    ndcg_gain = ndcgs["ndcg@10"] - baseline["ndcg@10"]
                    recall_gain = recalls["recall@10"] - baseline["recall@10"]
                    screen_best_ndcg_gain = max(screen_best_ndcg_gain, ndcg_gain)
                    screen_best_recall_gain = max(screen_best_recall_gain, recall_gain)
                    screen_history.append(
                        {
                            "epoch": epoch,
                            "baseline_ndcg@10": baseline["ndcg@10"],
                            "baseline_recall@10": baseline["recall@10"],
                            "candidate_ndcg@10": ndcgs["ndcg@10"],
                            "candidate_recall@10": recalls["recall@10"],
                            "ndcg_gain": ndcg_gain,
                            "recall_gain": recall_gain,
                        }
                    )
                    logging.info(
                        "Screen epoch=%d baseline_ndcg@10=%.6f candidate_ndcg@10=%.6f "
                        "gain=%.6f baseline_recall@10=%.6f candidate_recall@10=%.6f "
                        "gain=%.6f best_gains=(%.6f, %.6f)",
                        epoch,
                        baseline["ndcg@10"],
                        ndcgs["ndcg@10"],
                        ndcg_gain,
                        baseline["recall@10"],
                        recalls["recall@10"],
                        recall_gain,
                        screen_best_ndcg_gain,
                        screen_best_recall_gain,
                    )
                    screen_epoch_count = len(screen_history)
                    if screen_epoch_count >= config["screen_window"]:
                        screen_passed = (
                            screen_best_ndcg_gain >= config["screen_min_ndcg_gain"]
                            and screen_best_recall_gain >= config["screen_min_recall_gain"]
                        )
                        screen_decided = True
                        screen_failed = not screen_passed
                        if screen_passed:
                            logging.info(
                                "SCREEN PASS: best gains NDCG@10=%.6f Recall@10=%.6f",
                                screen_best_ndcg_gain,
                                screen_best_recall_gain,
                            )
                        else:
                            logging.warning(
                                "SCREEN FAIL: best gains NDCG@10=%.6f Recall@10=%.6f; "
                                "required=(%.6f, %.6f)",
                                screen_best_ndcg_gain,
                                screen_best_recall_gain,
                                config["screen_min_ndcg_gain"],
                                config["screen_min_recall_gain"],
                            )
                            logging.warning(
                                "Screen is diagnostic only; training continues through epoch %d/%d",
                                epoch,
                                config["num_epochs"],
                            )

    if rank == 0 and screen_curve:
        screen_summary = {
            "passed": screen_passed,
            "failed": screen_failed,
            "screen_start_epoch": config["screen_start_epoch"],
            "screen_window": config["screen_window"],
            "min_ndcg_gain": config["screen_min_ndcg_gain"],
            "min_recall_gain": config["screen_min_recall_gain"],
            "best_ndcg_gain": screen_best_ndcg_gain,
            "best_recall_gain": screen_best_recall_gain,
            "history": screen_history,
        }
        with open(os.path.join(log_path, "screen_summary.json"), "w", encoding="utf-8") as handle:
            json.dump(screen_summary, handle, indent=2)
        if screen_failed:
            logging.warning(
                "Screen failed, but screen is diagnostic only; final test will still run"
            )
            print(
                "[RecBole-aligned] screen failed (diagnostic only); continuing to final test",
                flush=True,
            )

    if config["skip_test"]:
        if rank == 0:
            logging.info("Final test skipped by --skip_test")
            print("[RecBole-aligned] final test skipped (--skip_test)", flush=True)
            with open(_shutdown_file, "w", encoding="utf-8") as _fh:
                _fh.write("skip_test\n")
        if rank != 0:
            _w = time.time()
            while not os.path.exists(_shutdown_file):
                if time.time() - _w > 1800:
                    break
                time.sleep(2.0)
        return

    # RecBole reloads the best checkpoint and evaluates test automatically.
    # === R7-fix v4: rank 0 单独做 test eval, 其他 rank 等 shutdown 文件 ===
    # === 2026-10-05: 4 卡分片 test, 无任何 NCCL collective ===
    # 之前只有 rank 0 评测, 其余 rank 空转等 shutdown 文件, 8.2 分钟里只有
    # 一张卡在算 (GPU util 23%). 这里让每个 rank 评测 test 的一个确定性分片,
    # 各自把未归一化的累加量写到自己的文件, rank 0 最后做一次纯文件归约.
    # 与 R7-fix 同构的关键点: 全程没有 dist.barrier / all_reduce / broadcast,
    # 因此不会重蹈多 NUMA 拓扑下 NCCL collective 死锁.
    # 分片是 range(rank, n, world_size) 的连续升序切片, 与 rank 到达顺序无关,
    # 所以结果是可复现的, 且 reduce 后与单卡全量评测逐位一致.
    test_dataset = _build_dataset(config, config["test_file"], "evaluation", code_file)
    test_shard = Subset(
        test_dataset,
        list(range(rank, len(test_dataset), world_size)),
    )
    test_loader = GenRecDataLoader(
        test_shard,
        batch_size=config["infer_size"],
        shuffle=False,
        sampler=None,
        sample_collator=make_sample_collator(
            test_dataset, include_eval_metadata=True
        ),
        max_token_seq_len=test_dataset.max_token_seq_len,
        include_seen=True,
        **loader_options,
    )
    raw_model = model.module if hasattr(model, "module") else model
    if is_ddp:
        # rank 0 saves the best checkpoint during training; every rank must see that
        # file before resolving the test weights (issue #369 infra fix).
        dist.barrier()
    if TEST_ONLY_CKPT:
        if not os.path.exists(TEST_ONLY_CKPT):
            raise FileNotFoundError("TEST_ONLY_CKPT does not exist: " + TEST_ONLY_CKPT)
        best_checkpoint = TEST_ONLY_CKPT
    best_checkpoint = resolve_test_checkpoint(best_checkpoint, ckpt_path)
    if best_checkpoint is not None:
        raw_model.load_state_dict(torch.load(best_checkpoint, map_location=device))
    _checkpoint_sha256 = (hashlib.sha256(Path(best_checkpoint).read_bytes()).hexdigest()
                          if best_checkpoint is not None else None)
    _t_test_start = time.time()
    # 逐行 SID 预测落盘：每个 rank 一个文件，目录与 _test_shards 同级，避免跨 rank 写同一文件
    _prediction_path = None
    if SID_PREDICTION_DUMP:
        _prediction_dir = os.path.join(
            config["log_path"], config["dataset_name"], cur_time, "predictions"
        )
        os.makedirs(_prediction_dir, exist_ok=True)
        _prediction_path = os.path.join(_prediction_dir, f"rank{rank}.jsonl")
    _trace_path = None
    if RECORD_DECODE_TRACE:
        _trace_dir = os.path.join(
            config["log_path"], config["dataset_name"], cur_time, "decode_trace_shards"
        )
        os.makedirs(_trace_dir, exist_ok=True)
        _trace_path = os.path.join(_trace_dir, f"rank{rank}.npz")
    _test_eval = evaluate(
        raw_model,
        test_loader,
        test_dataset,
        config["topk_list"],
        config["beam_size"],
        device,
        exclude_history=config["exclude_history"],
        use_bf16=config["bf16"],
        sid_dump_path=_prediction_path,
        sid_dump_rank=rank,
        sid_dump_world=world_size,
        trace_dump_path=_trace_path,
        checkpoint_sha256=_checkpoint_sha256,
    )
    shard_layer = None
    if COUNT_ONLY:
        shard_recalls, shard_ndcgs, shard_n, shard_layer = _test_eval
    elif PER_USER_DUMP:
        shard_recalls, shard_ndcgs, shard_n, shard_per_user = _test_eval
    else:
        shard_recalls, shard_ndcgs, shard_n = _test_eval
    _test_elapsed = time.time() - _t_test_start
    if RECORD_DECODE_TRACE and _trace_path is not None:
        _identity_path = os.path.join(os.path.dirname(_trace_path), f"rank{rank}.identity.json")
        _identity = trace_identity(
            config, rank, world_size, cur_time, _checkpoint_sha256,
            input_provenance["sid_sha256"],
            hashlib.sha256(Path(_trace_path).read_bytes()).hexdigest(),
            int(config.get("gradient_accumulation_steps", 1)))
        with open(_identity_path + ".partial", "w", encoding="utf-8") as _fh:
            json.dump(_identity, _fh, indent=2); _fh.flush(); os.fsync(_fh.fileno())
        os.replace(_identity_path + ".partial", _identity_path)
    # Every rank can resolve `cur_time` (rank 0 publishes it, the others read it
    # back), so the shard directory is built from the rank-independent prefix.
    # `log_path` must not be used here: it is rank-0 only and is None elsewhere,
    # which is what made the first 4-rank test run fail on ranks 1-3.
    _shard_dir = os.path.join(
        config["log_path"], config["dataset_name"], cur_time, "_test_shards"
    )
    os.makedirs(_shard_dir, exist_ok=True)
    _shard_path = os.path.join(_shard_dir, f"rank{rank}.json")
    # Publish the shard atomically and flush it to stable storage. Two separate
    # runs on this filesystem lost one rank's shard to a non-atomic write: the
    # rank logged its shard as written, the file never became visible, and rank 0
    # then spent 30 minutes waiting for it. The metric is unchanged; only the
    # durability of the hand-off is.
    _shard_tmp = _shard_path + ".partial"
    _shard_payload = {
        "rank": rank,
        "recall_sums": {str(k): float(v) for k, v in shard_recalls.items()},
        "ndcg_sums": {str(k): float(v) for k, v in shard_ndcgs.items()},
        "n_eval": int(shard_n),
        "elapsed_s": round(_test_elapsed, 3),
        "checkpoint_sha256": _checkpoint_sha256,
    }
    if PER_USER_DUMP:
        _shard_payload["per_user"] = shard_per_user
    if COUNT_ONLY:
        _shard_payload["layer_hits"] = shard_layer
    with open(_shard_tmp, "w", encoding="utf-8") as _fh:
        json.dump(_shard_payload, _fh, indent=2)
        _fh.flush()
        try:
            os.fsync(_fh.fileno())
        except OSError:
            pass
    os.replace(_shard_tmp, _shard_path)
    print(
        f"[test] rank={rank}/{world_size} shard n_eval={shard_n} "
        f"elapsed={_test_elapsed:.1f}s",
        flush=True,
    )

    if rank == 0:
        # Pure file reduction: no collective, just read the shards that are
        # already on disk. The wait is bounded so a crashed rank cannot hang
        # the run forever.
        _deadline = time.time() + 1800
        _shards = []
        while True:
            _paths = [
                os.path.join(_shard_dir, f"rank{other}.json")
                for other in range(world_size)
            ]
            if all(os.path.exists(path) for path in _paths):
                _shards = [json.load(open(path, encoding="utf-8")) for path in _paths]
                break
            if time.time() > _deadline:
                raise RuntimeError(
                    "Timed out waiting for all test shards; "
                    f"missing {[p for p in _paths if not os.path.exists(p)]}"
                )
            time.sleep(2.0)
        recalls, ndcgs, n_eval_total = reduce_metric_sums(
            [
                (
                    {int(k): float(v) for k, v in s["recall_sums"].items()},
                    {int(k): float(v) for k, v in s["ndcg_sums"].items()},
                    int(s["n_eval"]),
                )
                for s in _shards
            ]
        )
        _end_input_provenance = _stage2_input_provenance(code_file)
        _end_trainer_sha256 = _sha256_file(Path(__file__).resolve())
        if (_end_input_provenance != input_provenance
                or _end_trainer_sha256 != trainer_sha256):
            _start_view = {k: input_provenance.get(k) for k in _end_input_provenance}
            _drift = {k: (_start_view.get(k), _end_input_provenance.get(k))
                      for k in _end_input_provenance if _start_view.get(k) != _end_input_provenance.get(k)}
            print(f"[provenance] start={json.dumps(_start_view, sort_keys=True)}",
                  f"[provenance] end={json.dumps(_end_input_provenance, sort_keys=True)}",
                  f"[provenance] drift={json.dumps(_drift, sort_keys=True)}",
                  f"[provenance] trainer={trainer_sha256} vs {_end_trainer_sha256}",
                  flush=True)
            raise ValueError("Stage2 input or Stage3 trainer provenance changed during execution")
        _layer_totals = None
        if COUNT_ONLY:
            _layer_totals = {key: sum(int(shard.get("layer_hits", {}).get(key, 0))
                                       for shard in _shards)
                             for key in ("L1", "L2", "L3", "full")}
        test_result = {
            "best_checkpoint": best_checkpoint,
            "predictions": _prediction_path,
            "n_eval": n_eval_total,
            **{f"test_{key}": value for key, value in recalls.items()},
            **{f"test_{key}": value for key, value in ndcgs.items()},
            **input_provenance,
            "stage3_run_id": str(Path(log_path).resolve()),
            "stage3_input_config": config,
            "stage3_world_size": world_size,
            "stage3_completed_epochs": config["num_epochs"],
            "stage3_trainer_sha256": trainer_sha256,
            "stage3_checkpoint_sha256": _checkpoint_sha256,
        }
        if COUNT_ONLY:
            test_result["stage3_count_only"] = True
            test_result["layer_hits"] = layer_hit_summary(_layer_totals, n_eval_total)
        logging.info("Test=%s", test_result)
        with open(os.path.join(log_path, "test_final.json"), "w", encoding="utf-8") as handle:
            json.dump(test_result, handle, indent=2)
        print(f"[RecBole-aligned] test={test_result}", flush=True)
        # Owner request: record the decode history inside the test instead of a separate replay.
        # All ranks wrote their trace shards before the test_final block, so rank 0 can
        # merge them without a rank0-only barrier (that barrier deadlocked issue #369).
        _record(
            "test",
            epoch=config["num_epochs"],
            n_eval=test_result["n_eval"],
            test_recall_at_5=test_result.get("test_recall@5"),
            test_recall_at_10=test_result.get("test_recall@10"),
            test_ndcg_at_5=test_result.get("test_ndcg@5"),
            test_ndcg_at_10=test_result.get("test_ndcg@10"),
            test_ndcg_at_20=test_result.get("test_ndcg@20"),
            best_checkpoint=best_checkpoint,
            test_shard_world_size=world_size,
        )
        _record("train_end", total_wall_time_s=round(time.time() - _T0, 3))
        if RECORD_DECODE_TRACE and rank == 0:
            import importlib.util as _ilu
            _trace_path = Path(__file__).resolve().parents[1] / "results" / "research" / "issue139" / "decode_trace.py"
            _spec = _ilu.spec_from_file_location("genrec_decode_trace", str(_trace_path))
            _mod = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            _generation = Path(config["log_path"]) / config["dataset_name"] / cur_time
            _manifest = trace_manifest(
                config, world_size, _generation, test_result.get("sid_sha256"),
                _checkpoint_sha256,
                {f"rank{other}.npz": hashlib.sha256(
                    Path(_generation / "decode_trace_shards" / f"rank{other}.npz").read_bytes()
                ).hexdigest() for other in range(world_size)})
            (_generation / "decode_trace_manifest.json").write_text(
                json.dumps(_manifest, indent=2), encoding="utf-8")
            _merge_entry = (Path(__file__).resolve().parents[1] / "results" /
                            "research" / "issue415" / "merge_existing_trace.py")
            _merge = subprocess.run(
                [sys.executable, str(_merge_entry), Path(log_path).resolve().parents[2].name,
                 "--generation", str(_generation)],
                capture_output=True, text=True, check=False)
            if _merge.returncode != 0:
                raise RuntimeError("merge-only decode trace failed: " + (_merge.stderr or _merge.stdout))
        with open(_shutdown_file, "w", encoding="utf-8") as _fh:
            _fh.write("test_done\n")
    else:
        _w = time.time()
        while not os.path.exists(_shutdown_file):
            if time.time() - _w > 1800:
                break  # 30 min 安全上限
            time.sleep(2.0)
    # === 全部 rank 直接 return, 不调 dist.destroy_process_group (NCCL 退出也可能死锁) ===
    return


# === 4 卡 DDP launcher: 自动 fork torchrun (硬编码, 无 CLI flags) ===
import subprocess as _subprocess
import sys as _sys

_LAUNCHER = {
    "torchrun":   "/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/torchrun",
    "script":     os.path.abspath(__file__),
    "nproc":      4,                      # 4 卡 DDP (R36n 历史: 单卡 16s/epoch, DDP 应等效)
    "master_port": 50201,
    "log":        "logs/_stage3_launcher_curvature_repaired.log",
    "visible_dev": "0,1,2,3",            # 4 卡
    "single_visible_dev": "0",           # 单卡
}


def resolve_single_gpu() -> bool:
    """Probe the actual device count at startup and choose the layout from it (owner request).

    Four or more visible cards -> 4-rank DDP; 1-3 -> the trainer's own single-card
    branch; zero -> fail closed. A torchrun rank child is always the multi-card path.
    ``SINGLE_GPU_MODE`` remains an explicit code constant for diagnosis; the
    dispatch environment is checked for consistency, not used to hide a 4-card host.
    """
    if SINGLE_GPU_MODE is not None:
        return bool(SINGLE_GPU_MODE)
    visible = int(torch.cuda.device_count())
    forced = os.environ.get(SINGLE_GPU_ENV)
    if forced is not None and forced.strip() != "":
        single = forced.strip() not in ("0", "false", "False")
        if single and visible < 1:
            raise RuntimeError("single-card Stage3 requested but no CUDA device is visible")
        return single
    if int(os.environ.get("RANK", -1)) >= 0:
        return False
    if visible >= 4:
        return False
    if visible >= 1:
        return True
    raise RuntimeError("Stage3 needs at least one visible CUDA device; none was found")


def _launch_via_torchrun():
    """Fork torchrun subprocess with hard-coded flags (4 卡 DDP)。

    单卡模式 (``GENREC_SINGLE_GPU=1``, 或自动判定只可见 <= 1 张卡): 不 fork torchrun,
    直接跑本脚本的一个副本并只暴露一张卡; 训练循环走 main() 里原有的 world_size=1
    分支, infer batch 由 main() 缩到 ``SINGLE_GPU_INFER_SIZE``。
    """
    if int(os.environ.get("RANK", -1)) >= 0:
        return  # 已经在 torchrun 启动的子进程里
    if os.environ.get(LAUNCHED_ENV):
        return  # 单卡分支拉起的子进程没有 RANK, 必须靠这个标记, 否则它会再次 fork 自己
    log_dir = os.path.dirname(_LAUNCHER["log"])
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    env = os.environ.copy()
    # CLAUDE.md §5 mandates these child values and overrides the old recommendation.
    # Disabling IB/P2P/SHM can close available NCCL transports; prior tuning associated it with
    # cross-NUMA all-reduce deadlock/connectivity or performance risk.
    env["NCCL_IB_DISABLE"] = "1"
    env["NCCL_P2P_DISABLE"] = "1"
    env["NCCL_SHM_DISABLE"] = "1"
    env.setdefault("NCCL_NET_GDR_LEVEL", "0")  # 关闭 GPU Direct RDMA, 多 NUMA 兼容性更好
    env.setdefault("NCCL_SOCKET_IFNAME", "lo")  # local socket interface for rendezvous
    env["NCCL_TIMEOUT"] = "3600"  # 1h (collective timeout contract)
    env["TORCH_NCCL_BLOCKING_WAIT"] = "1"  # expose blocked collective stacks
    env.setdefault("NCCL_DEBUG", "WARN")  # INFO 太噪; WARN 足够暴露卡死的 transport
    if resolve_single_gpu():
        # Only pick a device list when the caller has not pinned one: an operator who
        # exported CUDA_VISIBLE_DEVICES=2 keeps card 2, and the MCP's probe counted
        # exactly that card.
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = _LAUNCHER["single_visible_dev"]
        env[LAUNCHED_ENV] = "1"     # 子进程据此跳过 __main__ 里的再次 fork
        cmd = [_sys.executable, _LAUNCHER["script"]]
        banner = (
            f"[RecBole HG-Rec] launching single-GPU run "
            f"(CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '<inherited>')}, "
            f"train_batch={BATCH_SIZE} per process, infer_batch={SINGLE_GPU_INFER_SIZE})"
        )
    else:
        env["CUDA_VISIBLE_DEVICES"] = _LAUNCHER["visible_dev"]
        # An inherited device list wins here too: the MCP probes exactly what
        # CUDA_VISIBLE_DEVICES selects and reports that count, so silently
        # replacing it with "0,1,2,3" would launch on cards the probe never saw.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        cmd = [
            _LAUNCHER["torchrun"],
            "--standalone",
            f"--nproc_per_node={_LAUNCHER['nproc']}",
            f"--master_port={_LAUNCHER['master_port']}",
            _LAUNCHER["script"],
        ]
        banner = (
            f"[RecBole HG-Rec] launching {_LAUNCHER['nproc']}-GPU DDP run "
            f"(CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']})"
        )
    with open(_LAUNCHER["log"], "wb") as fout:
        print(banner, flush=True)
        # This log is opened in binary mode because the child's stdout goes here
        # verbatim, so the banner has to be encoded, not written as text.
        fout.write((banner + "\n").encode("utf-8"))
        fout.flush()
        rc = _subprocess.call(cmd, stdout=fout, stderr=_subprocess.STDOUT, env=env)
    _sys.exit(rc)


if __name__ == "__main__":
    # Already a torchrun worker (RANK set) -> main directly.
    # GENREC_STAGE3_LAUNCHED means the single-GPU branch already re-executed this
    # script once; without it that child would fork itself forever.
    # Otherwise, fork torchrun.
    if "RANK" in os.environ or os.environ.get(LAUNCHED_ENV):
        try:
            main()
        finally:
            cleanup_distributed()
    else:
        _launch_via_torchrun()
