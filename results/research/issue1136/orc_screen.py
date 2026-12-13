"""Issue #1136 offline relative Ollivier-Ricci prior screening (training only)."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import ot
from scipy.sparse.csgraph import connected_components, shortest_path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
PROTOCOL = OUT / "PREREGISTRATION.md"
N_ITEMS = 9922
SEED = 42
EARLY_FRACTION = 0.50
CAL_FRACTION = 0.25
ALPHA = 0.5
WEIGHT_TOL = 0.25
CLIP = 3.0
SHUFFLES = 200
BOOTSTRAP = 1000
MIN_SOURCES = 20
MIN_PAIRS = 100
MAX_SOURCES = 20
MAX_DEGREE = 48
MAX_PAIRS_PER_SOURCE = 50
MIN_ADVANTAGE = 0.02
SAMPLE_EDGES = 1000


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binary_undirected(pairs: np.ndarray) -> sparse.csr_matrix:
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    a = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N_ITEMS, N_ITEMS))
    a.sum_duplicates(); a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros()
    return a.tocsr()


def binary_directed(pairs: np.ndarray) -> sparse.csr_matrix:
    b = sparse.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    b.sum_duplicates(); b.data = np.ones_like(b.data); b.setdiag(0.0); b.eliminate_zeros()
    return b.tocsr()


def triangle_adjacency(a: sparse.csr_matrix) -> sparse.csr_matrix:
    m = (a @ a).multiply(a).tocsr(); m.setdiag(0.0); m.eliminate_zeros(); return m


def wedge_adjacency(a: sparse.csr_matrix) -> sparse.csr_matrix:
    degree = np.asarray(a.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    cols = a.indices
    support = np.asarray((a @ a)[rows, cols]).ravel()
    weight = degree[rows] + degree[cols] - 2.0 - 2.0 * support
    if np.any(weight < -1e-12): raise ValueError("negative wedge weight")
    m = sparse.csr_matrix((weight, (rows, cols)), shape=a.shape)
    m.sum_duplicates(); m.setdiag(0.0); m.eliminate_zeros(); return m.tocsr()


def square_motif_adjacency(a: sparse.csr_matrix, topk: int = 50, min_common: int = 2) -> sparse.csr_matrix:
    common = (a @ a).tocsr()
    common = common - common.multiply(a)
    common.setdiag(0.0); common.eliminate_zeros()
    rows, cols, vals = [], [], []
    for u in range(a.shape[0]):
        lo, hi = common.indptr[u], common.indptr[u + 1]
        idx = common.indices[lo:hi]; val = common.data[lo:hi]
        keep = val >= float(min_common)
        idx, val = idx[keep], val[keep]
        if val.size > topk:
            order = np.lexsort((idx, -val))[:topk]
            idx, val = idx[order], val[order]
        rows.append(np.full(idx.size, u, dtype=np.int64))
        cols.append(idx.astype(np.int64)); vals.append(val.astype(np.float64))
    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(vals) if vals else np.zeros(0, dtype=np.float64)
    m = sparse.csr_matrix((vals, (rows, cols)), shape=a.shape)
    m = m.maximum(m.T).tocsr(); m.setdiag(0.0); m.eliminate_zeros(); return m


def recip_adjacency(b: sparse.csr_matrix) -> sparse.csr_matrix:
    m = b.multiply(b.T).tocsr(); m.setdiag(0.0); m.eliminate_zeros(); return m


def ffl_directed(b: sparse.csr_matrix) -> sparse.csr_matrix:
    w = b.multiply(b @ b + b @ b.T + b.T @ b).tocsr()
    w.setdiag(0.0); w.eliminate_zeros(); return w


def _neighbors(adj: sparse.csr_matrix, u: int) -> np.ndarray:
    return adj.indices[adj.indptr[u]:adj.indptr[u + 1]].astype(np.int64)


def _edge_key(u: int, v: int, directed: bool) -> tuple[int, int]:
    return (int(u), int(v)) if directed else (int(min(u, v)), int(max(u, v)))


def _edge_set(adj: sparse.csr_matrix, directed: bool) -> set[tuple[int, int]]:
    coo = adj.tocoo()
    return {_edge_key(int(u), int(v), directed) for u, v in zip(coo.row, coo.col) if u != v}


def _w1_uniform(cost: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    np_, nq = len(p), len(q)
    if np_ == 0 or nq == 0:
        raise ValueError("empty support")
    # Exact network simplex (POT), deterministic single thread.
    value = ot.emd2(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64),
                    np.asarray(cost, dtype=np.float64), numThreads=1, numItermax=1000000)
    if not np.isfinite(value):
        raise RuntimeError("W1 transport failed")
    return float(value)


def _support(adj: sparse.csr_matrix, node: int) -> tuple[list[int], np.ndarray]:
    nbr = _neighbors(adj, node)
    if nbr.size == 0:
        return [int(node)], np.array([1.0])
    p = np.full(nbr.size + 1, (1.0 - ALPHA) / nbr.size, dtype=np.float64)
    p[0] = ALPHA
    return [int(node), *map(int, nbr)], p


def _orc_one(adj: sparse.csr_matrix, u: int, v: int, dist_rows: np.ndarray,
             pos: dict[int, int], directed: bool) -> float:
    su, pu = _support(adj, u)
    sv, pv = _support(adj, v)
    try:
        ru = np.asarray([pos[x] for x in su], dtype=np.int64)
        rv = np.asarray([pos[x] for x in sv], dtype=np.int64)
    except KeyError:
        return float("nan")
    # dist_rows columns are original node ids; only rows are positions.
    cost = np.asarray(dist_rows[np.ix_(ru, np.asarray(sv, dtype=np.int64))], dtype=np.float64)
    if not np.isfinite(cost).all():
        return float("nan")
    d = float(dist_rows[pos[u], v])
    if not np.isfinite(d) or d <= 0.0:
        return float("nan")
    return float(1.0 - _w1_uniform(cost, pu, pv) / d)


def build_motifs(early_pairs: np.ndarray) -> dict[str, dict]:
    b = binary_directed(early_pairs)
    u = binary_undirected(early_pairs)
    return {
        "m3": {"adj": triangle_adjacency(u), "directed": False},
        "wedge": {"adj": wedge_adjacency(u), "directed": False},
        "m4": {"adj": square_motif_adjacency(u), "directed": False},
        "ffl": {"adj": ffl_directed(b), "directed": True},
        "recip": {"adj": recip_adjacency(b), "directed": False},
    }


def split_pairs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    pairs, users = [], []
    for user, h, t in zip(frame["user"].to_numpy(), frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if h is None or len(h) == 0 or t is None:
            continue
        pairs.append((int(h[-1]), int(t))); users.append(int(user))
    pairs = np.asarray(pairs, dtype=np.int64); users = np.asarray(users, dtype=np.int64)
    early, cal, val = [], [], []
    boundaries = []
    start = 0
    for end in range(1, len(users) + 1):
        if end == len(users) or users[end] != users[start]:
            block = pairs[start:end]
            n = len(block)
            c1 = max(1, int(math.floor(EARLY_FRACTION * n)))
            c2 = max(c1, int(math.floor((EARLY_FRACTION + CAL_FRACTION) * n)))
            early.append(block[:c1]); cal.append(block[c1:c2]); val.append(block[c2:])
            boundaries.append({"user": int(users[start]), "rows": n, "early": len(block[:c1]),
                               "calibration": len(block[c1:c2]), "validation": len(block[c2:])})
            start = end
    return (np.concatenate(early), np.concatenate(cal), np.concatenate(val),
            {"users": len(boundaries), "rows": int(len(pairs)), "early_rows": int(sum(x["early"] for x in boundaries)),
             "calibration_rows": int(sum(x["calibration"] for x in boundaries)),
             "validation_rows": int(sum(x["validation"] for x in boundaries)),
             "boundaries": boundaries})


def graph_stats(adj: sparse.csr_matrix, directed: bool) -> dict:
    degree = np.asarray((abs(adj) > 0).sum(axis=1)).ravel() if directed else np.asarray((adj != 0).sum(axis=1)).ravel()
    valid = degree > 0
    ncomp = 0
    if valid.any():
        sub = adj[valid][:, valid]
        ncomp = int(connected_components(sub, directed=directed, connection="weak" if directed else "strong")[0])
    return {"nodes": int(N_ITEMS), "valid_nodes": int(valid.sum()), "edges": int(adj.nnz if directed else adj.nnz // 2),
            "components": ncomp, "isolated_nodes": int((~valid).sum()),
            "degree_ge2_fraction": float((degree[valid] >= 2).mean()) if valid.any() else 0.0,
            "degree_ge2_nodes": int((degree >= 2).sum())}


def main() -> None:
    frame = pd.read_parquet(TRAIN, columns=["user", "seen_history", "target"])
    early_pairs, cal_pairs, val_pairs, split = split_pairs(frame)
    if len(val_pairs) == 0:
        raise SystemExit("empty validation split")
    motifs = build_motifs(early_pairs)
    val_count = Counter(map(tuple, val_pairs.tolist()))
    val_sources = sorted({int(a) for a, _ in val_pairs})
    rng = np.random.default_rng(SEED)
    result = {
        "schema": "genrec.issue1136.orc_prior/1",
        "issue": 1136,
        "protocol_sha256": _sha256(PREREGISTRATION := PROTOCOL),
        "train_sha256": _sha256(TRAIN),
        "constants": {"seed": SEED, "early_fraction": EARLY_FRACTION, "calibration_fraction": CAL_FRACTION,
                      "alpha": ALPHA, "weight_tolerance": WEIGHT_TOL, "shuffles": SHUFFLES,
                      "bootstrap": BOOTSTRAP, "min_sources": MIN_SOURCES, "min_pairs": MIN_PAIRS,
                      "min_advantage": MIN_ADVANTAGE, "sample_edges": SAMPLE_EDGES,
                      "max_sources": MAX_SOURCES, "max_degree": MAX_DEGREE,
                      "max_pairs_per_source": MAX_PAIRS_PER_SOURCE, "solver": "pot.emd2"},
        "split": split,
        "motifs": {},
        "summary": {},
    }
    for name, spec in motifs.items():
        adj = spec["adj"]; directed = bool(spec["directed"])
        stats = graph_stats(adj, directed)
        all_edges = sorted(_edge_set(adj, directed))
        # Skeleton pairs first: ORC is then computed only for pair edges.
        # Row-centering is an additive per-source constant, so it cannot change
        # any pair ordering; it is retained for reporting.
        by_source = {}
        for a in val_sources:
            nbr = [int(x) for x in _neighbors(adj, a)]
            if len(nbr) < 2:
                continue
            wmap = {b: float(adj[a, b]) for b in nbr}
            pos_b = [b for b in nbr if val_count.get((a, b), 0) > 0]
            neg_b = [b for b in nbr if val_count.get((a, b), 0) == 0]
            if not pos_b or not neg_b:
                continue
            pairs = []
            for b in pos_b:
                for c in neg_b:
                    if wmap[b] <= 0 or wmap[c] <= 0:
                        continue
                    if abs(wmap[b] - wmap[c]) / max(wmap[b], wmap[c]) > WEIGHT_TOL:
                        continue
                    pairs.append({"b": b, "c": c, "wb": wmap[b], "wc": wmap[c], "label": 1})
            if pairs:
                by_source[a] = {"nbr": nbr, "w": wmap, "pairs": pairs}
        sources_before_degree = len(by_source)
        pairs_before_degree = sum(len(src["pairs"]) for src in by_source.values())
        by_source = {a: src for a, src in by_source.items() if len(src["nbr"]) <= MAX_DEGREE}
        sources_degree_eligible = len(by_source)
        pairs_degree_eligible = sum(len(src["pairs"]) for src in by_source.values())
        sources_before_cap = len(by_source)
        pairs_before_cap = pairs_degree_eligible
        if len(by_source) > MAX_SOURCES:
            keep = sorted(by_source, key=lambda a: hashlib.sha256(f"{SEED}:{int(a)}".encode()).hexdigest())[:MAX_SOURCES]
            by_source = {a: by_source[a] for a in keep}
        pairs_before_pair_cap = sum(len(src["pairs"]) for src in by_source.values())
        for a, src in by_source.items():
            if len(src["pairs"]) > MAX_PAIRS_PER_SOURCE:
                src["pairs"] = sorted(
                    src["pairs"],
                    key=lambda p: hashlib.sha256(f"{SEED}:{int(a)}:{int(p['b'])}:{int(p['c'])}".encode()).hexdigest(),
                )[:MAX_PAIRS_PER_SOURCE]
        candidate = set()
        for a, src in by_source.items():
            for p in src["pairs"]:
                candidate.add(_edge_key(a, p["b"], directed))
                candidate.add(_edge_key(a, p["c"], directed))
        # Deterministic structural sample.
        if len(all_edges) > SAMPLE_EDGES:
            pick = rng.choice(len(all_edges), size=SAMPLE_EDGES, replace=False)
            sample = {all_edges[int(i)] for i in pick}
        else:
            sample = set(all_edges)
        work = sorted(candidate | sample)
        needed = set()
        for a, b in work:
            needed.update([int(a), int(b)])
            needed.update(map(int, _neighbors(adj, int(a))))
            needed.update(map(int, _neighbors(adj, int(b))))
        needed_sorted = np.asarray(sorted(needed), dtype=np.int64)
        dist_rows = shortest_path(adj, unweighted=True, directed=directed, indices=needed_sorted)
        pos = {int(node): i for i, node in enumerate(needed_sorted)}
        kappa = {}
        for e in work:
            value = _orc_one(adj, int(e[0]), int(e[1]), dist_rows, pos, directed)
            if np.isfinite(value):
                kappa[e] = float(value)
        for a, src in by_source.items():
            vals = [kappa[_edge_key(a, p[side], directed)] for p in src["pairs"] for side in ("b", "c")
                    if _edge_key(a, p[side], directed) in kappa]
            mean_k = float(np.mean(vals)) if vals else 0.0
            src["rel"] = {b: kappa[_edge_key(a, b, directed)] - mean_k
                          for b in src["nbr"] if _edge_key(a, b, directed) in kappa}
        # Drop pair records whose edge lacks a finite ORC.
        for a, src in by_source.items():
            kept = []
            for p in src["pairs"]:
                if _edge_key(a, p["b"], directed) in kappa and _edge_key(a, p["c"], directed) in kappa:
                    kept.append(p)
            src["pairs"] = kept
        by_source = {a: src for a, src in by_source.items() if src["pairs"]}
        # Structural curvature distribution.
        sample_vals = [kappa[e] for e in sample if e in kappa]
        sample_arr = np.asarray(sample_vals, dtype=np.float64)
        stats.update({
            "sampled_edges": int(len(sample_vals)),
            "sampled_curvature_mean": float(sample_arr.mean()) if len(sample_arr) else None,
            "sampled_curvature_std": float(sample_arr.std()) if len(sample_arr) else None,
            "sampled_curvature_iqr": float(np.subtract(*np.quantile(sample_arr, [0.75, 0.25]))) if len(sample_arr) else None,
            "near_constant_share": float(np.mean(np.abs(sample_arr - sample_arr.mean()) < 1e-12)) if len(sample_arr) else None,
            "curvature_skip": int(len(work) - len(kappa)),
        })
        pair_rows = [p for s in by_source.values() for p in s["pairs"]]
        incident = defaultdict(list)
        for e, val in kappa.items():
            incident[int(e[0])].append(float(val)); incident[int(e[1])].append(float(val))
        resolvable = sum(1 for vals in incident.values()
                         if len(vals) >= 2 and float(np.ptp(np.asarray(vals))) > 1e-12)
        raw_correct = raw_n = curv_correct = curv_n = 0
        raw_groups = []
        for s in by_source.values():
            for p in s["pairs"]:
                if p["wb"] != p["wc"]:
                    raw_n += 1; raw_correct += int((p["wb"] > p["wc"]) == p["label"])
                sb = p["wb"] * math.exp(max(-CLIP, min(CLIP, s["rel"][p["b"]])))
                sc = p["wc"] * math.exp(max(-CLIP, min(CLIP, s["rel"][p["c"]])))
                if sb != sc:
                    curv_n += 1; curv_correct += int((sb > sc) == p["label"])
        # Source-grouped bootstrap for raw.
        for s in by_source.values():
            cs = ct = 0
            for p in s["pairs"]:
                if p["wb"] != p["wc"]:
                    ct += 1; cs += int((p["wb"] > p["wc"]) == p["label"])
            if ct: raw_groups.append((cs, ct))
        raw_boot = []
        rrng = np.random.default_rng(SEED + 3)
        for _ in range(BOOTSTRAP):
            if not raw_groups: break
            idx = rrng.integers(0, len(raw_groups), size=len(raw_groups))
            c = sum(raw_groups[i][0] for i in idx); t = sum(raw_groups[i][1] for i in idx)
            if t: raw_boot.append(c / t)
        raw_ci = [float(np.quantile(raw_boot, 0.025)), float(np.quantile(raw_boot, 0.975))] if raw_boot else [None, None]
        # Source-grouped bootstrap for ORC.
        groups = []
        for s in by_source.values():
            cs = ct = 0
            for p in s["pairs"]:
                sb = p["wb"] * math.exp(max(-CLIP, min(CLIP, s["rel"][p["b"]])))
                sc = p["wc"] * math.exp(max(-CLIP, min(CLIP, s["rel"][p["c"]])))
                if sb != sc:
                    ct += 1; cs += int((sb > sc) == p["label"])
            if ct: groups.append((cs, ct))
        boot = []
        brng = np.random.default_rng(SEED + 1)
        for _ in range(BOOTSTRAP):
            if not groups: break
            idx = brng.integers(0, len(groups), size=len(groups))
            c = sum(groups[i][0] for i in idx); t = sum(groups[i][1] for i in idx)
            if t: boot.append(c / t)
        boot_ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else [None, None]
        # Shuffle control.
        shuffle_conc = []
        srng = np.random.default_rng(SEED + 2)
        for _ in range(SHUFFLES):
            cs = ct = 0
            for s in by_source.values():
                keys = list(s["rel"].keys())
                perm = srng.permutation(np.asarray([s["rel"][b] for b in keys], dtype=np.float64))
                rel_perm = {b: float(perm[i]) for i, b in enumerate(keys)}
                for p in s["pairs"]:
                    sb = p["wb"] * math.exp(max(-CLIP, min(CLIP, rel_perm[p["b"]])))
                    sc = p["wc"] * math.exp(max(-CLIP, min(CLIP, rel_perm[p["c"]])))
                    if sb != sc:
                        ct += 1; cs += int((sb > sc) == p["label"])
            if ct: shuffle_conc.append(cs / ct)
        raw_conc = raw_correct / raw_n if raw_n else None
        curv_conc = curv_correct / curv_n if curv_n else None
        sh_mean = float(np.mean(shuffle_conc)) if shuffle_conc else None
        sh_q95 = float(np.quantile(shuffle_conc, 0.95)) if shuffle_conc else None
        supported = len(by_source) >= MIN_SOURCES and len(pair_rows) >= MIN_PAIRS
        positive = bool(supported and curv_conc is not None and raw_conc is not None and sh_q95 is not None
                        and curv_conc - max(raw_conc, sh_q95) >= MIN_ADVANTAGE
                        and boot_ci[0] is not None and boot_ci[0] > 0.5)
        conclusion = "WORTH_PILOT" if positive else ("NO_EVIDENCE" if supported else "COVERAGE_INSUFFICIENT")
        stats.update({
            "early_pairs": int(len(early_pairs)),
            "calibration_pairs": int(len(cal_pairs)),
            "validation_pairs": int(len(val_pairs)),
            "validation_sources": len(val_sources),
            "candidate_sources_before_degree": sources_before_degree,
            "comparable_pairs_before_degree": pairs_before_degree,
            "candidate_sources_degree_eligible": sources_degree_eligible,
            "comparable_pairs_degree_eligible": pairs_degree_eligible,
            "candidate_sources_before_cap": sources_before_cap,
            "comparable_pairs_before_cap": pairs_before_cap,
            "comparable_pairs_before_pair_cap": pairs_before_pair_cap,
            "candidate_sources": len(by_source),
            "candidate_edges": len(candidate),
            "comparable_pairs": len(pair_rows),
            "raw_pairs": raw_n, "curv_pairs": curv_n,
            "raw_concordance": raw_conc, "orc_concordance": curv_conc,
            "raw_bootstrap_ci95": raw_ci,
            "orc_bootstrap_ci95": boot_ci,
            "structural_resolvable_nodes": int(resolvable),
            "structural_resolvable_fraction": float(resolvable / N_ITEMS),
            "behaviour_coverage_sources": float(sources_before_degree / max(1, len(val_sources))),
            "behaviour_coverage_pairs": float(pairs_before_degree / max(1, len(val_pairs))),
            "shuffle_mean": sh_mean, "shuffle_q95": sh_q95,
            "support_passed": supported, "positive": positive,
            "conclusion": conclusion,
            "direction": "directed" if directed else "undirected",
        })
        result["motifs"][name] = stats
        result["summary"][name] = {"conclusion": conclusion, "orc": curv_conc,
                                   "raw": raw_conc, "shuffle_q95": sh_q95,
                                   "sources": len(by_source), "pairs": len(pair_rows),
                                   "orc_ci": boot_ci, "raw_ci": raw_ci,
                                   "resolvable_fraction": stats["structural_resolvable_fraction"],
                                   "behaviour_coverage_pairs": stats["behaviour_coverage_pairs"],
                                   "direction": stats["direction"]}
        print(name, json.dumps(result["summary"][name]), flush=True)
    (OUT / "ORC_PRIOR.json").write_text(json.dumps(result, indent=2) + "\n")
    # Markdown table.
    lines = ["# Issue #1136 relative ORC prior screening", "",
             f"Protocol `{result['protocol_sha256']}`; train `{result['train_sha256']}`.", "",
             "| motif | direction | valid nodes | edges | degree>=2 | resolvable | sampled ORC std | sources | pairs | raw [95% CI] | ORC [95% CI] | shuffle q95 | conclusion |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|"]
    for name, s in result["motifs"].items():
        def _ci(v):
            return "null" if v is None or v[0] is None else f"[{v[0]:.4f},{v[1]:.4f}]"
        lines.append("| {} | {} | {} | {} | {:.3f} | {:.3f} | {} | {} | {} | {} {} | {} {} | {} | **{}** |".format(
            name, s["direction"], s["valid_nodes"], s["edges"], s["degree_ge2_fraction"],
            s["structural_resolvable_fraction"],
            "null" if s["sampled_curvature_std"] is None else f"{s['sampled_curvature_std']:.6f}",
            s["candidate_sources"], s["comparable_pairs"],
            "null" if s["raw_concordance"] is None else f"{s['raw_concordance']:.6f}", _ci(s.get("raw_bootstrap_ci95")),
            "null" if s["orc_concordance"] is None else f"{s['orc_concordance']:.6f}", _ci(s.get("orc_bootstrap_ci95")),
            "null" if s["shuffle_q95"] is None else f"{s['shuffle_q95']:.6f}",
            s["conclusion"]))
    (OUT / "ORC_PRIOR.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"schema": result["schema"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
