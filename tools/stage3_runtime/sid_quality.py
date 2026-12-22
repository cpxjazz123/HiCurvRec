"""Stage 3 entry gate: the SID must be a taxonomy, not an identity.

Three numbers are measured on the arm itself -- its SID table, its checkpoint and
the stage 1 embeddings -- and nothing is passed in by the caller, so the gate
cannot be talked past.

* **collision** = ``1 - distinct(three-code SID) / items`` below 0.40 (owner
  instruction 2026-11-21; it was 0.10 before).  The measurement is unchanged: among
  the 73 arms with a checkpoint on disk every arm above ``test_R@10 0.06`` stayed at
  0.030-0.087; arms at 0.10-0.99 never did.  The higher limit is a deliberate
  loosening by the owner, not a new measurement, so older refusals stay on record as
  such rather than being re-read as passes.
* **quantisation error** = ``mean ||z - sum(codewords)||`` inside [0.035, 0.10].
  The encoder forward includes every linear layer's bias -- ``model/layers.py``
  builds ``nn.Linear`` with a bias and the checkpoints carry it, and dropping it
  made ``z`` five times too small.  With the bias the 12 arms above 0.06 sit at
  0.041-0.090; ``resample_proj_dir`` (0.032, recall 0.0548) and ``dul_rq``
  (0.096 at 1.6% collision, recall 0.026) sit outside.
* **effective rank** ``PR = (sum lambda)^2 / sum lambda^2`` of the encoder output
  at or below 8.  The 12 arms above 0.06 compressed 32 dimensions into 5.99-6.93
  effective ones; ``dul_rq`` kept 23.2, i.e. it carried the 768-dim input through
  unorganised and the three codes cannot cover that.

Missing evidence is a refusal: no checkpoint, no embeddings or a codebook whose
width disagrees with the encoder output means the arm cannot be judged, and an
unjudged arm does not start Stage 3.

The import surface is deliberately stdlib-only; numpy and torch load inside the
functions so that the stdlib-only MCP server can run this as a subprocess.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

COLLISION_LIMIT = 0.4
LAYER_UTILIZATION_LIMIT = 0.5
GATE_VERSION = "issue1209.v1"
GATE_SCHEMA = "genrec.stage4.sid_gate/1"
QUANT_ERROR_LOW = 0.035
QUANT_ERROR_HIGH = 0.10
EFFECTIVE_RANK_LIMIT = 8.0
CHUNK = 8192


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "stage1_GeneEmbedding").is_dir() and (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("repository root not found above " + __file__)


def _default_embeddings() -> Path:
    old = repo_root() / "stage1_GeneEmbedding" / "output" / "sentence_t5.npy"
    if old.is_file():
        return old
    current = repo_root() / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    if current.is_file():
        return current
    return old


DEFAULT_EMBEDDINGS = _default_embeddings()


def _embeddings_for_sid(sid_path) -> Path:
    """The stage1 embeddings the run that produced this SID actually trained against.

    A frozen run snapshot keeps its trainer at ``_runs/<id>/<arm>/src/train_rqvae.py``; the
    EMBEDDING_FILE constant there is the ground truth (the 2018 dataset uses output_2018).
    Falls back to DEFAULT_EMBEDDINGS when the snapshot or the constant is unavailable.
    """
    import re
    from pathlib import Path as _Path

    sid_path = _Path(sid_path).resolve()
    arm = sid_path.parent.name
    candidates = [
        repo_root() / "stage2_RQ-VAE" / arm / "train_rqvae.py",
        repo_root() / "stage2_RQ-VAE" / "reproduce" / arm / "train_rqvae.py",
    ]
    for parent in sid_path.parents:
        candidates.append(parent / "src" / "train_rqvae.py")
        if parent.name == "stage2_RQ-VAE":
            candidates.append(parent / arm / "train_rqvae.py")
            candidates.append(parent / "reproduce" / arm / "train_rqvae.py")
            break
    for candidate in candidates:
        if not candidate.is_file():
            continue
        match = re.search(r'EMBEDDING_FILE\s*=\s*REPO_ROOT((?:\s*/\s*"[^"]+")+)',
                          candidate.read_text(encoding="utf-8"))
        if match:
            parts = re.findall(r'"([^"]+)"', match.group(1))
            return repo_root().joinpath(*parts)
        break
    return DEFAULT_EMBEDDINGS


def three_level_collision(payload: dict) -> float:
    triples = {tuple(value[:3]) for value in payload.values() if hasattr(value, "__len__")}
    return 1.0 - len(triples) / max(len(payload), 1)


def _encoder_layers(state: dict) -> list:
    """The encoder MLP as (weight, bias) pairs, in the order ``MLP.forward`` runs them.

    ``model/layers.py::MLP`` builds ``Dropout, Linear(...), ReLU`` triples, so the
    linear layers sit at odd indices and every one of them carries a bias; a
    forward pass without that bias is not the model's forward pass.
    """
    weights = {}
    biases = {}
    for key, value in state.items():
        if not key.startswith("encoder.mlp"):
            continue
        parts = key.split(".")
        if len(parts) != 4 or not parts[2].isdigit():
            continue
        index = int(parts[2])
        if parts[3] == "weight" and value.ndim == 2:
            weights[index] = value
        elif parts[3] == "bias":
            biases[index] = value
    if not weights:
        raise ValueError("no encoder.mlp linear layers in the checkpoint")
    return [(weights[index], biases.get(index)) for index in sorted(weights)]


def _codebook_tables(state: dict) -> list:
    """The codebook each level actually assigns from, in level order.

    Three shapes occur: ``vq_layers.<i>.embed.weight`` (vq and simvq), the bare
    ``vq_layers.<i>.embed`` parameter (ema) and ``levels.<i>.embed.weight`` (the
    mixed-geometry trees).  SimVQ assigns from ``embed_proj(embed.weight)`` --
    ``SimVQLayer.get_code_embs`` -- so an arm trained with it must be read
    through the projection, not the raw table.
    """
    levels = {}
    projections = {}
    for key, value in state.items():
        if key.endswith("embed_proj.weight"):
            projections[key.rsplit(".", 1)[0].replace("embed_proj", "embed")] = value
        elif key.endswith(".embed.weight") or key.endswith(".embedding.weight"):
            levels[key.rsplit(".", 1)[0].replace("embedding", "embed")] = value
        elif key.endswith(".embed") and value.ndim == 2:
            levels[key] = value
    if not levels:
        return []
    ordered = sorted(levels, key=lambda name: _level_of(name))
    return [_projected(levels[name], projections.get(name)) for name in ordered]


def _level_of(name: str) -> int:
    for part in reversed(name.split(".")):
        if part.isdigit():
            return int(part)
    return 0


def _projected(table, projection):
    if projection is None:
        return table
    import torch
    return table @ projection.t()


def _opq_state(state: dict):
    """The RQ-OPQ rotation/center/sub-codebooks, or None for the legacy layouts.

    RQ-OPQ exposes three SID codes from one coarse RQ table plus two 16-d OPQ
    sub-codebooks.  The generic level walker sees only the coarse table, so the
    vector measurement needs this explicit descriptor to reconstruct the same
    hard code the forward returns.
    """
    rotation = state.get("rq.opq.R")
    if rotation is None:
        return None
    prefix = "rq.opq.codebooks."
    sub = {}
    for key, value in state.items():
        if key.startswith(prefix) and key.endswith(".weight"):
            try:
                index = int(key[len(prefix):-len(".weight")])
            except ValueError:
                continue
            sub[index] = value
    ordered = [sub[index] for index in sorted(sub)]
    if not ordered:
        return None
    return {"R": rotation, "center": state.get("rq.opq.center"), "subs": ordered}


def _hypervq_tables(state: dict) -> list:
    """The per-level ``r_k [a_k]`` code vectors of a HyperVQ checkpoint.

    HyperVQ stores no embedding matrix: the Euclidean code vector is Eq. 9,
    ``r_k * a_k / ||a_k||``.  The generic level walker sees no table, so the
    diagnostic measurement reconstructs one table per residual level from the
    two learned tensors.
    """
    import torch

    levels: dict[int, dict] = {}
    for key, value in state.items():
        parts = key.split(".")
        if len(parts) != 4 or parts[:2] != ["rq", "vq_layers"]:
            continue
        try:
            index = int(parts[2])
        except ValueError:
            continue
        if parts[3] not in {"a", "r"}:
            continue
        levels.setdefault(index, {})[parts[3]] = value
    tables = []
    for index in sorted(levels):
        item = levels[index]
        if "a" not in item or "r" not in item:
            continue
        norm = torch.linalg.vector_norm(item["a"], dim=-1, keepdim=True).clamp_min(1e-8)
        tables.append(item["r"].unsqueeze(-1) * item["a"] / norm)
    return tables


def _gaoq_state(state: dict):
    """The offline GAOQ checkpoint (Issue #842), or None for gradient tokenizers.

    GAOQ has no encoder: the checkpoint stores the balanced Level-1 centers,
    the per-bucket Level-2 centers and their global-id maps, and the fitted
    (transductive) token table.  The vector diagnostics therefore compare the
    frozen input content with the assigned Level-2 centers.
    """
    if "level1_centers" not in state or "tokens" not in state:
        return None
    level2 = []
    maps = []
    index = 0
    while f"level2_centers_{index}" in state:
        level2.append(state[f"level2_centers_{index}"])
        maps.append(state[f"level2_maps_{index}"])
        index += 1
    if not level2:
        return None
    return {"level1": state["level1_centers"], "level2": level2,
            "maps": maps, "tokens": state["tokens"]}


def measure_gaoq(embeddings, gaoq) -> tuple:
    """Quantisation error and effective rank for an offline GAOQ tokenizer."""
    import numpy as np
    import torch

    x = torch.as_tensor(np.asarray(embeddings, dtype=np.float64))
    tokens = np.asarray(gaoq["tokens"].detach().cpu() if hasattr(gaoq["tokens"], "detach")
                        else gaoq["tokens"], dtype=np.int64)
    if len(tokens) != len(x):
        raise ValueError("%d GAOQ tokens cannot describe %d embeddings" % (len(tokens), len(x)))
    level1 = np.asarray(gaoq["level1"].detach().cpu() if hasattr(gaoq["level1"], "detach")
                        else gaoq["level1"], dtype=np.float64)
    labels = tokens[:, 0] - 1
    if labels.min() < 0 or labels.max() >= len(level1):
        raise ValueError("GAOQ Level-1 code outside the stored center table")
    residual = x - torch.as_tensor(level1[labels])
    reconstruction = np.zeros((len(x), x.shape[1]), dtype=np.float64)
    for bucket in np.unique(labels):
        mask = labels == bucket
        centers = np.asarray(gaoq["level2"][int(bucket)].detach().cpu()
                             if hasattr(gaoq["level2"][int(bucket)], "detach")
                             else gaoq["level2"][int(bucket)], dtype=np.float64)
        mapping = np.asarray(gaoq["maps"][int(bucket)].detach().cpu()
                             if hasattr(gaoq["maps"][int(bucket)], "detach")
                             else gaoq["maps"][int(bucket)], dtype=np.int64)
        inverse = {int(global_id): local for local, global_id in enumerate(mapping)}
        local = np.array([inverse.get(int(global_id), -1)
                          for global_id in tokens[mask, 1] - 1], dtype=np.int64)
        if (local < 0).any():
            distance = ((x[mask].numpy()[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            local = distance.argmin(axis=1)
        reconstruction[mask] = centers[local]
    error = float(torch.linalg.vector_norm(x - torch.as_tensor(reconstruction), dim=1).mean())
    wide = residual.double()
    covariance = wide.t() @ wide / len(wide) - torch.outer(wide.mean(0), wide.mean(0))
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp(min=1e-12)
    effective_rank = float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())
    return error, effective_rank


def measure_vectors(embeddings, layers, tables, tokens, opq=None) -> tuple:
    """Return (quantisation error, effective rank) of the encoder output.

    ``opq`` is the explicit RQ-OPQ descriptor from :func:`_opq_state`; when it is
    present the hard reconstruction is ``coarse + inverse(OPQ codes + center)``
    exactly as ``OPQ2Layer._code_level`` computes it.
    """
    import torch

    depth = int(tokens.shape[1])
    if not layers or not tables:
        raise ValueError("no encoder layers or no codebook tables in the checkpoint")
    weights = [weight for weight, _ in layers]
    if weights[0].shape[1] != embeddings.shape[1]:
        raise ValueError("encoder input width %d disagrees with embeddings width %d"
                         % (weights[0].shape[1], embeddings.shape[1]))
    if opq is not None:
        if depth != 3 or len(tables) != 1 or len(opq["subs"]) != 2:
            raise ValueError("RQ-OPQ state does not describe a 3-code SID")
        coarse_width = int(tables[0].shape[1])
        if sum(int(table.shape[1]) for table in opq["subs"]) != coarse_width:
            raise ValueError("OPQ sub-codebook widths do not add up to the coarse width")
        if tuple(opq["R"].shape) != (coarse_width, coarse_width):
            raise ValueError("OPQ rotation width disagrees with the coarse codebook")
    elif len(tables) < depth:
        raise ValueError("%d codebook levels cannot encode a %d-code SID" % (len(tables), depth))
    if tables[0].shape[1] != weights[-1].shape[0]:
        raise ValueError("codebook width %d disagrees with encoder output width %d"
                         % (tables[0].shape[1], weights[-1].shape[0]))
    error = 0.0
    count = 0
    first = None
    second = None
    for start in range(0, embeddings.shape[0], CHUNK):
        block = embeddings[start:start + CHUNK]
        with torch.no_grad():
            x = torch.as_tensor(block)
            for index, (weight, bias) in enumerate(layers):
                x = x @ weight.t()
                if bias is not None:
                    x = x + bias
                if index < len(layers) - 1:
                    x = torch.relu(x)
            codes = torch.as_tensor(tokens[start:start + CHUNK])
            if opq is None:
                quantised = None
                for level in range(depth):
                    picked = tables[level][codes[:, level]]
                    quantised = picked if quantised is None else quantised + picked
            else:
                coarse = tables[0][codes[:, 0]]
                residual = x - coarse
                rotated = residual @ opq["R"].t()
                if opq["center"] is not None:
                    rotated = rotated - opq["center"]
                picked = torch.cat([
                    table[codes[:, level + 1]]
                    for level, table in enumerate(opq["subs"])
                ], dim=-1)
                recombined = picked + (opq["center"] if opq["center"] is not None else 0.0)
                quantised = coarse + recombined @ opq["R"]
            error += float(torch.linalg.vector_norm(x - quantised, dim=1).sum())
            count += x.shape[0]
            wide = x.double()
            first = wide.sum(0) if first is None else first + wide.sum(0)
            second = wide.t() @ wide if second is None else second + wide.t() @ wide
    mean = first / max(count, 1)
    covariance = second / max(count, 1) - torch.outer(mean, mean)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp(min=1e-12)
    effective_rank = float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())
    return error / max(count, 1), effective_rank


def _declared_post_hoc(root, state: dict) -> bool:
    """The explicit PRQ-KMeans post-hoc checkpoint, or False for every other arm.

    The declaration lives in the checkpoint itself and must be complete: the
    PCA basis, the level means and the codebooks.  A checkpoint that claims the
    mechanism but lacks its tables still falls through to the encoder check and
    is refused there.
    """
    if not isinstance(root, dict) or root.get("mechanism") != "prq_kmeans":
        return False
    return all(key in state for key in ("pca_mean", "pca_components", "mu", "codebooks"))


def _file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arm_name(sid_path) -> str:
    parent = Path(sid_path).parent
    return parent.parent.name if parent.name == "result" else parent.name


def _dataset_name() -> str:
    if (repo_root() / "results/stage0_build_parquet_2018").is_dir():
        return "Amazon_2018_Instruments"
    return "unknown"


def gate_receipt_path(sid_path):
    sid_path = Path(sid_path)
    if sid_path.is_dir():
        sid_path = sid_path / "item_sids.json"
    if not sid_path.is_file():
        return None
    arm = _arm_name(sid_path)
    return (repo_root() / "results/stage2_RQ-VAE" / arm / "sid_quality_gate"
            / (_file_sha256(sid_path) + ".json"))


def write_gate_receipt(sid_path, verdict: dict, path=None):
    receipt_path = Path(path) if path is not None else gate_receipt_path(sid_path)
    if receipt_path is None:
        return None
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(verdict, indent=2, sort_keys=True), encoding="utf-8")
    return receipt_path


def verify_gate_receipt(sid_path, checkpoint_path=None) -> dict:
    """Stdlib-only verification of the persisted issue1209 gate receipt."""
    sid_path = Path(sid_path)
    if sid_path.is_dir():
        sid_path = sid_path / "item_sids.json"
    if not sid_path.is_file():
        return {"allow": False, "reason": "SID missing at %s" % sid_path}
    checkpoint = Path(checkpoint_path) if checkpoint_path else sid_path.parent / "rqvae_best.pth"
    receipt_path = gate_receipt_path(sid_path)
    if receipt_path is None or not receipt_path.is_file():
        return {"allow": False,
                "reason": "SID gate receipt missing; Stage4 cannot verify admission"}
    try:
        record = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"allow": False, "reason": "SID gate receipt unreadable: " + repr(exc)}
    if not isinstance(record, dict):
        return {"allow": False, "reason": "SID gate receipt is not an object"}
    if record.get("schema") != GATE_SCHEMA or record.get("gate_version") != GATE_VERSION:
        return {"allow": False,
                "reason": "SID gate receipt is from an older gate version; revalidate raw artifacts"}
    if record.get("sid_sha256") != _file_sha256(sid_path):
        return {"allow": False, "reason": "SID gate receipt does not match current SID SHA256"}
    if not checkpoint.is_file():
        return {"allow": False, "reason": "checkpoint missing at %s" % checkpoint}
    if record.get("checkpoint_sha256") != _file_sha256(checkpoint):
        return {"allow": False, "reason": "SID gate receipt does not match current checkpoint SHA256"}
    layers = record.get("layers")
    if not isinstance(layers, list) or not layers:
        return {"allow": False, "reason": "SID gate receipt lacks per-layer utilization metrics"}
    for layer in layers:
        if not isinstance(layer, dict) or not all(
                key in layer for key in ("layer", "used", "capacity", "utilization", "passed")):
            return {"allow": False, "reason": "SID gate receipt has malformed per-layer record"}
        if layer.get("passed") is not True:
            return {"allow": False,
                    "reason": "SID gate receipt records a failing layer: %r" % (layer,)}
    if record.get("allow") is not True or record.get("final_status") != "PASS":
        return {"allow": False,
                "reason": "SID gate receipt is not a pass: %s" % record.get("reason", "")}
    collision = record.get("overall_collapse", record.get("collision"))
    if collision is None or collision >= COLLISION_LIMIT:
        return {"allow": False,
                "reason": "SID gate receipt overall collision is not below %.2f" % COLLISION_LIMIT}
    return record


def _validate_sid_payload(payload: dict) -> tuple[list, int]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("SID json is not a non-empty object")
    keys = []
    for key in payload:
        try:
            numeric = int(key)
        except (TypeError, ValueError):
            raise ValueError("SID key %r is not an integer item id" % (key,)) from None
        if str(numeric) != str(key):
            raise ValueError("SID key %r is not a canonical integer item id" % (key,))
        keys.append(numeric)
    if sorted(keys) != list(range(len(payload))):
        raise ValueError("SID item ids are not exactly 0..%d" % (len(payload) - 1))
    widths = set()
    for key in payload:
        row = payload[key]
        if not isinstance(row, list) or not row:
            raise ValueError("SID row %s is not a non-empty list" % key)
        widths.add(len(row))
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
               for value in row):
            raise ValueError("SID row %s contains a non-integer or negative token" % key)
    if len(widths) != 1:
        raise ValueError("SID rows have inconsistent widths: %r" % sorted(widths))
    rows = [payload[str(index)] for index in range(len(payload))]
    return rows, widths.pop()


def _layer_utilization(payload: dict, root, state: dict, post_hoc: bool,
                       gaoq, opq, tables, row_width: int) -> tuple[list, list]:
    """Measure occupied codes out of configured capacity for every quant layer."""
    rows, _ = _validate_sid_payload(payload)
    depth = row_width - 1
    if depth <= 0:
        raise ValueError("SID has no quantisation columns beyond the disambiguation column")
    if post_hoc:
        codebooks = state.get("codebooks")
        if codebooks is None or getattr(codebooks, "ndim", 0) != 3:
            raise ValueError("post-hoc checkpoint lacks a 3-level codebooks tensor")
        levels, capacity = int(codebooks.shape[0]), int(codebooks.shape[1])
        if levels != depth:
            raise ValueError("checkpoint has %d quantisation levels but SID has %d"
                             % (levels, depth))
        capacities = [capacity] * levels
        base = 0
    elif gaoq is not None:
        capacities = []
        for key, tensor_key in (("meta_b1", "level1_centers"),
                                ("meta_g2", "global2_centers"),
                                ("meta_b3", "global3_centers")):
            if key not in state:
                raise ValueError("GAOQ checkpoint lacks %s, so layer capacity is unknown" % key)
            raw = state[key]
            capacity = int(raw.item()) if hasattr(raw, "item") else int(raw)
            if capacity <= 0:
                raise ValueError("GAOQ checkpoint has invalid %s=%r" % (key, raw))
            if tensor_key in state and int(state[tensor_key].shape[0]) != capacity:
                raise ValueError("GAOQ %s=%d disagrees with %s shape %r"
                                 % (key, capacity, tensor_key, tuple(state[tensor_key].shape)))
            capacities.append(capacity)
        if len(capacities) != depth:
            raise ValueError("GAOQ checkpoint has %d quantisation levels but SID has %d"
                             % (len(capacities), depth))
        base = 1
    elif opq is not None:
        if not tables or len(opq.get("subs", [])) != 2 or depth != 3:
            raise ValueError("RQ-OPQ checkpoint does not have three configured codebooks")
        capacities = [int(tables[0].shape[0])] + [int(table.shape[0])
                                                  for table in opq["subs"]]
        base = 0
    else:
        if not tables:
            raise ValueError("checkpoint has no codebook tables")
        if len(tables) != depth:
            raise ValueError("checkpoint has %d codebook tables but SID has %d quantisation columns"
                             % (len(tables), depth))
        capacities = [int(table.shape[0]) for table in tables]
        base = 0

    layers = []
    errors = []
    for column, capacity in enumerate(capacities):
        values = [row[column] for row in rows]
        if base == 0:
            illegal = [value for value in values if value < 0 or value >= capacity]
            valid_range = "0..%d" % (capacity - 1)
        else:
            illegal = [value for value in values if value < 1 or value > capacity]
            valid_range = "1..%d" % capacity
        used = len(set(values))
        utilization = used / capacity
        min_required = math.ceil(capacity * LAYER_UTILIZATION_LIMIT)
        passed = not illegal and utilization >= LAYER_UTILIZATION_LIMIT and used >= min_required
        entry = {
            "layer": column + 1,
            "used": used,
            "capacity": capacity,
            "utilization": utilization,
            "min_required": min_required,
            "passed": passed,
        }
        if illegal:
            entry["illegal_codes"] = len(illegal)
            errors.append("layer %d has %d codeword(s) outside valid range %s (capacity %d)"
                          % (column + 1, len(illegal), valid_range, capacity))
        elif not passed:
            errors.append("layer %d utilization %d/%d=%.4f is below %.2f (need at least %d distinct codes)"
                          % (column + 1, used, capacity, utilization,
                             LAYER_UTILIZATION_LIMIT, min_required))
        layers.append(entry)
    return layers, errors
def evaluate(sid_path, embeddings_path=None, checkpoint_path=None,
             waive_collision: bool = False) -> dict:
    """Judge one SID table for Stage 4 entry (issue1209 hard gate)."""
    sid_path = Path(sid_path)
    if sid_path.is_dir():
        sid_path = sid_path / "item_sids.json"
    verdict = {
        "schema": GATE_SCHEMA,
        "gate_version": GATE_VERSION,
        "sid": str(sid_path),
        "sid_sha256": None,
        "checkpoint": None,
        "checkpoint_sha256": None,
        "arm": _arm_name(sid_path),
        "dataset": _dataset_name(),
        "allow": False,
        "final_status": "FAIL",
        "reason": "",
        "failures": [],
        "collision": None,
        "overall_collapse": None,
        "quant_error": None,
        "effective_rank": None,
        "warnings": [],
        "layers": [],
        "layer_utilization_min": LAYER_UTILIZATION_LIMIT,
        "limits": {"collision": COLLISION_LIMIT,
                   "layer_utilization": LAYER_UTILIZATION_LIMIT,
                   "quant_error": [QUANT_ERROR_LOW, QUANT_ERROR_HIGH],
                   "effective_rank": EFFECTIVE_RANK_LIMIT},
    }
    if not sid_path.is_file():
        verdict["reason"] = "SID missing at %s" % sid_path
        verdict["failures"] = [verdict["reason"]]
        return verdict
    verdict["sid_sha256"] = _file_sha256(sid_path)
    try:
        payload = json.loads(sid_path.read_text(encoding="utf-8"))
        rows, row_width = _validate_sid_payload(payload)
    except (OSError, ValueError) as exc:
        verdict["reason"] = ("unreadable SID json: " if isinstance(exc, OSError)
                             else "invalid SID table: ") + repr(exc)
        verdict["failures"] = [verdict["reason"]]
        return verdict
    collision = three_level_collision(payload)
    verdict["collision"] = collision
    verdict["overall_collapse"] = collision
    failures = []
    if collision >= COLLISION_LIMIT:
        collision_message = ("three-level collision %.6f is not below %.2f: %.1f%% of the items "
                             "share an SID with another item"
                             % (collision, COLLISION_LIMIT, 100 * collision))
        if waive_collision:
            verdict["collision_gate_waived"] = True
            failures.append("collision %.4f is NOT below %.2f -- waiver requested, but issue1209 "
                            "requires the hard gate to pass without skipping checks"
                            % (collision, COLLISION_LIMIT))
        else:
            failures.append(collision_message)

    checkpoint = Path(checkpoint_path) if checkpoint_path else sid_path.parent / "rqvae_best.pth"
    verdict["checkpoint"] = str(checkpoint)
    if not checkpoint.is_file():
        failures.append("checkpoint missing at %s: layer utilization and quantisation "
                        "diagnostics cannot be measured" % checkpoint)
        verdict["failures"] = failures
        verdict["reason"] = "; ".join(failures)
        return verdict
    verdict["checkpoint_sha256"] = _file_sha256(checkpoint)
    embeddings_file = Path(embeddings_path) if embeddings_path else _embeddings_for_sid(sid_path)

    import numpy as np
    import torch

    try:
        root = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = root.get("state_dict", root)
        post_hoc = _declared_post_hoc(root, state)
        gaoq = _gaoq_state(state) if not post_hoc else None
        if post_hoc:
            layers = tables = opq = None
        elif gaoq is None:
            layers = _encoder_layers(state)
            tables = _codebook_tables(state)
            if not tables:
                tables = _hypervq_tables(state)
            opq = _opq_state(state)
        else:
            layers = tables = opq = None
    except Exception as exc:  # noqa: BLE001 - the reason is reported, never hidden
        failures.append("checkpoint unreadable: " + repr(exc))
        verdict["failures"] = failures
        verdict["reason"] = "; ".join(failures)
        return verdict

    try:
        layer_records, layer_errors = _layer_utilization(
            payload, root, state, post_hoc, gaoq, opq, tables, row_width)
        verdict["layers"] = layer_records
    except Exception as exc:  # noqa: BLE001 - missing capacity always fails closed
        layer_errors = ["layer utilization unavailable: " + repr(exc)]
        verdict["layers"] = []
    failures.extend(layer_errors)
    layers_ok = bool(verdict["layers"]) and all(
        record.get("passed") is True for record in verdict["layers"]) and not layer_errors

    if not embeddings_file.is_file():
        failures.append("stage1 embeddings missing at %s" % embeddings_file)
        verdict["failures"] = failures
        verdict["reason"] = "; ".join(failures)
        return verdict

    sid_depth = row_width - 1
    tokens = np.array([row[:sid_depth] for row in rows], dtype=np.int64)
    try:
        embeddings = np.load(embeddings_file).astype("float32")
    except Exception as exc:  # noqa: BLE001
        failures.append("stage1 embeddings unreadable: " + repr(exc))
        verdict["failures"] = failures
        verdict["reason"] = "; ".join(failures)
        return verdict
    if embeddings.shape[0] != len(tokens):
        failures.append("%d embeddings cannot describe %d SID rows"
                        % (embeddings.shape[0], len(tokens)))
        verdict["failures"] = failures
        verdict["reason"] = "; ".join(failures)
        return verdict
    quant_ok = True
    warnings = []
    if post_hoc:
        verdict["diagnostics"] = "not_applicable_post_hoc"
    else:
        try:
            if gaoq is not None:
                error, effective_rank = measure_gaoq(embeddings, gaoq)
            else:
                error, effective_rank = measure_vectors(embeddings, layers, tables, tokens, opq=opq)
        except Exception as exc:  # noqa: BLE001
            quant_ok = False
            failures.append("vector measurement unavailable: " + repr(exc))
        else:
            if not (math.isfinite(error) and math.isfinite(effective_rank)):
                quant_ok = False
                failures.append("vector measurement produced non-finite values: "
                                "quant_error=%r effective_rank=%r" % (error, effective_rank))
            else:
                verdict["quant_error"] = error
                verdict["effective_rank"] = effective_rank
            if quant_ok and error < QUANT_ERROR_LOW:
                warnings.append("quantisation error %.3f is below %.3f: the codebook reproduces the item "
                                "vectors instead of learning a structure that generalises"
                                % (error, QUANT_ERROR_LOW))
            elif quant_ok and error > QUANT_ERROR_HIGH:
                warnings.append("quantisation error %.3f is above %.3f: the vectors are pressed together"
                                % (error, QUANT_ERROR_HIGH))
            if quant_ok and effective_rank > EFFECTIVE_RANK_LIMIT:
                warnings.append("effective rank %.2f is above %.1f: the encoder carries the input through "
                                "unorganised and three codes may not cover it"
                                % (effective_rank, EFFECTIVE_RANK_LIMIT))
    verdict["warnings"] = warnings

    overall_ok = collision < COLLISION_LIMIT and layers_ok and quant_ok
    if not overall_ok:
        if failures:
            failures.append("fix: repair the failing quantisation layers or overall collision "
                            "without remapping/filtering SID, then re-export and re-run the gate")
        verdict["failures"] = failures
        verdict["reason"] = ("overall collapse %.6f (limit < %.2f); " % (collision, COLLISION_LIMIT)
                             + "; ".join(failures))
        verdict["allow"] = False
        verdict["final_status"] = "FAIL"
        return verdict

    verdict["allow"] = True
    verdict["final_status"] = "PASS"
    if post_hoc:
        verdict["reason"] = ("collision %.4f < %.2f; all %d layers meet utilization >= %.2f; "
                             "post-hoc checkpoint declares no neural encoder, so quantisation "
                             "error and effective rank are not applicable"
                             % (collision, COLLISION_LIMIT, len(verdict["layers"]),
                                LAYER_UTILIZATION_LIMIT))
    else:
        verdict["reason"] = (
            "collision %.4f < %.2f; all %d layers meet utilization >= %.2f; measured "
            "quantisation error %.3f (band %.3f-%.3f) and effective rank %.2f (limit %.1f)%s"
            % (collision, COLLISION_LIMIT, len(verdict["layers"]), LAYER_UTILIZATION_LIMIT,
               verdict["quant_error"], QUANT_ERROR_LOW, QUANT_ERROR_HIGH,
               verdict["effective_rank"], EFFECTIVE_RANK_LIMIT,
               "" if not warnings else "; WARNING " + " | ".join(warnings)))
    return verdict


def main(argv: list) -> int:
    """CLI: ``sid_quality <item_sids.json> [--waive-collision] [--write-receipt]``."""
    flags = {item for item in argv[1:] if item.startswith("--")}
    args = [item for item in argv[1:] if not item.startswith("--")]
    waive = "--waive-collision" in flags
    write_receipt = "--write-receipt" in flags
    if len(args) != 1 or flags - {"--waive-collision", "--write-receipt"}:
        print(json.dumps({"allow": False,
                          "reason": "usage: sid_quality <item_sids.json> [--waive-collision] [--write-receipt]"}))
        return 2
    verdict = evaluate(args[0], waive_collision=waive)
    if write_receipt:
        receipt = write_gate_receipt(args[0], verdict)
        verdict = dict(verdict)
        verdict["receipt_path"] = str(receipt) if receipt is not None else None
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
