"""Issue #849 (offline, no training): diffusion/spectral variant diagnostics.

For each of the five K_geo v23 motifs, recompute the rank-32 diffusion coordinates
of the frozen weighted adjacency under legal operator variants:

  beta      SECOND_ORDER in G = S + beta * S^2          {0, 0.25, 0.5, 0.75, 1}
  norm      S = D^-1/2 A D^-1/2 (sym), D^-1/2 A (left), D^-1 A (row)
  whiten    raw / singular_value instead of raw, then standardise

and measure, on the frozen Stage2 SID partition:

  procrustes    orthogonal Procrustes residual vs the v23 baseline coordinates
  eta2_L1       share of target variance explained by the frozen L1 code (256 groups)
  margin_L1     mean centroid margin (d_foreign - d_own) / (d_foreign + d_own)
  acc_L1        nearest-own-centroid accuracy of the frozen L1 partition
  eff_rank32    (sum s)^2 / sum s^2 over the 32 captured singular values

Plus a reconstruction check: the baseline variant must reproduce the frozen
geokernel target coordinates of that motif (max abs difference and Procrustes).

Writes results/research/issue849/DIAGNOSIS.json (+ per-motif npz fingerprints).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/research/issue849"
WEDGE_TREE = REPO / "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WEDGE_TREE))
import graphcoord as GC  # noqa: E402

RANK = 32
SEED = 42
ISSUE_DIRS = {"wedge": "836", "m4": "828", "m3": "840", "recip": "844", "ffl": "848"}


def load_adj(motif: str):
    z = np.load(OUT / f"adj_{motif}.npz", allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    a = sparse.csr_matrix(
        (np.asarray(z["data"], dtype=np.float64),
         (np.asarray(z["rows"], dtype=np.int64), np.asarray(z["cols"], dtype=np.int64))),
        shape=tuple(meta["shape"]),
    )
    a.sum_duplicates()
    return a, meta


def diffusion(a: sparse.csr_matrix, beta: float, norm: str) -> sparse.csr_matrix:
    d = np.asarray(a.sum(axis=1)).ravel()
    pos = d > 0
    inv = np.zeros_like(d)
    inv[pos] = 1.0 / np.sqrt(d[pos])
    if norm == "sym":
        s = (sparse.diags(inv) @ a @ sparse.diags(inv)).tocsr()
    elif norm == "left":
        s = (sparse.diags(inv) @ a).tocsr()
    elif norm == "row":
        invr = np.zeros_like(d)
        invr[pos] = 1.0 / d[pos]
        s = (sparse.diags(invr) @ a).tocsr()
    else:
        raise ValueError(norm)
    g = s if beta == 0.0 else (s + float(beta) * (s @ s)).tocsr()
    # Reproduce zero_diag.zero_diag_diffusion_matrix exactly: SciPy 1.13.1
    # setdiag(0.0) on a non-canonical CSR also reshapes off-diagonal entries
    # (7,832 entries, max 0.392 on m3), so skipping it changes the operator.
    g.setdiag(0.0)
    g.eliminate_zeros()
    diag = np.asarray(g.diagonal())
    if np.any(diag != 0.0):
        g = (g - sparse.diags(diag, format="csr")).tocsr()
    g.eliminate_zeros()
    if float(np.max(np.abs(g.diagonal()))) if g.shape[0] else 0.0:
        raise RuntimeError("diffusion diagonal failed to zero")
    return g


def robust_svd(g: sparse.csr_matrix, rank: int = RANK, solver: str = "propack"):
    """Deterministic LM truncation + the frozen graphcoord degenerate canonicalisation.

    ARPACK (the frozen builder) stalls on clustered top spectra (maxiter=10000 at
    tol 1e-10); PROPACK solves the same LM problem in seconds. Both feed the same
    canonicalisation, so the returned u*s matches the frozen target up to solver
    noise. The method is recorded per cell.
    """
    from scipy.sparse.linalg import svds

    k = min(g.shape[0] - 1, max(rank + 8, 2 * rank))
    rng = np.random.default_rng(SEED)
    v0 = rng.standard_normal(g.shape[0])
    method = "propack_1e-8"
    if solver == "arpack":
        try:
            return GC.truncated_svd(g, rank=rank, seed=SEED).astype(np.float64), "tree"
        except Exception:
            method = "propack_after_arpack"
    try:
        u, s, _ = svds(g.astype(np.float64), k=k, which="LM", v0=v0, solver="propack",
                       tol=1e-8, maxiter=20000)
    except Exception:
        method = "svds_1e-6"
        u, s, _ = svds(g.astype(np.float64), k=k, which="LM", v0=v0, tol=1e-6, maxiter=50000)
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = s[order]
    groups = []
    begin = 0
    for index in range(1, len(s)):
        if s[index - 1] - s[index] <= GC.DEGENERATE_RTOL * max(s[index - 1], 1e-12):
            continue
        groups.append((begin, index))
        begin = index
    groups.append((begin, len(s)))
    n = g.shape[0]
    projection = 1.0 + 0.5 * np.sin(2.0 * np.pi * np.arange(n, dtype=np.float64) / max(n, 1))
    for lo, hi in groups:
        block = u[:, lo:hi]
        if hi - lo > 1:
            gram = block.T @ (projection[:, None] * block)
            gram = 0.5 * (gram + gram.T)
            values, vectors = np.linalg.eigh(gram)
            block = block @ vectors[:, np.argsort(values)[::-1]]
        for column in range(block.shape[1]):
            pivot = int(np.argmax(np.abs(block[:, column])))
            if block[pivot, column] < 0.0:
                block[:, column] *= -1.0
        u[:, lo:hi] = block
    return (u * s[None, :])[:, :rank], method


def variant_coords(a, beta, norm, whiten=False, solver="propack"):
    g = diffusion(a, beta, norm)
    raw, method = robust_svd(g, solver=solver)
    singular = np.linalg.norm(raw, axis=0)  # columns of u*s, orthogonal rotation keeps norms
    if whiten:
        raw = raw / singular.reshape(1, -1)
    degree = np.asarray(a.sum(axis=1)).ravel()
    valid = degree > 0
    coords, mu, sd = GC.standardize(raw, valid)
    return coords, valid, singular, method


def procrustes(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> float:
    a = x[valid]
    b = y[valid]
    u, _, vt = np.linalg.svd(b.T @ a, full_matrices=False)
    residual = np.linalg.norm(a - b @ (u @ vt)) / max(np.linalg.norm(a), 1e-12)
    return float(residual)


def eta2(coords: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> float:
    x = coords[valid]
    y = labels[valid]
    total = float(((x - x.mean(axis=0)) ** 2).sum())
    within = 0.0
    for k in np.unique(y):
        block = x[y == k]
        within += float(((block - block.mean(axis=0)) ** 2).sum())
    return float(1.0 - within / max(total, 1e-30))


def centroid_metrics(coords: np.ndarray, labels: np.ndarray, valid: np.ndarray):
    x = coords[valid]
    y = labels[valid]
    ks = np.unique(y)
    c = np.stack([x[y == k].mean(axis=0) for k in ks])
    d2 = (x * x).sum(axis=1)[:, None] - 2.0 * (x @ c.T) + (c * c).sum(axis=1)[None, :]
    own = np.searchsorted(ks, y)
    rows = np.arange(len(y))
    own_d = np.sqrt(np.maximum(d2[rows, own], 0.0))
    d2[rows, own] = np.inf
    other_d = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    margin = (other_d - own_d) / np.maximum(other_d + own_d, 1e-12)
    return float((own_d < other_d).mean()), float(margin.mean())


def effective_rank(singular: np.ndarray) -> float:
    s = np.asarray(singular, dtype=np.float64)
    return float(s.sum() ** 2 / max((s * s).sum(), 1e-30))


def load_labels(path: Path, valid: np.ndarray) -> np.ndarray:
    tokens = json.loads(path.read_text())
    n = len(valid)
    labels = np.full(n, -1, dtype=np.int64)
    for key, value in tokens.items():
        i = int(key)
        if 0 <= i < n:
            labels[i] = int(value[0])
    if np.any(labels[valid] < 0):
        raise ValueError("missing SID row")
    return labels


def frozen_stage_numbers(issue: str) -> dict:
    s2 = json.loads((REPO / f"results/research/issue{issue}/stage2_metrics.json").read_text())
    s3 = json.loads((REPO / f"results/research/issue{issue}/STAGE3_ANALYSIS.json").read_text())["candidate"]
    return {
        "l1_hard_er": float(s2["l1_hard_er"]),
        "l3_collision": float(s2["l3_collision"]),
        "l1_positive_hit_rate": float(s2.get("l1_positive_hit_rate", float("nan"))),
        "l1_negative_hit_probability": float(s2.get("l1_negative_hit_probability", float("nan"))),
        "conditional_log_enrichment_bits": float(s2.get("conditional_log_enrichment_bits", float("nan"))),
        "hits": int(s3["hits"]),
        "first_loss": {k: int(v) for k, v in s3["first_loss"].items()},
        "L2|L1": float(s3["conditional_L2_given_L1"]),
        "L3|L2": float(s3["conditional_L3_given_L2"]),
    }


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def run_motif(motif: str, issue: str) -> dict:
    a, meta = load_adj(motif)
    tree_norm = str(meta["normalization"])
    target = np.load(REPO.joinpath(*meta["target_rel"]), allow_pickle=False)
    frozen_coords = np.asarray(target["coords"], dtype=np.float64)
    frozen_raw = np.asarray(target["raw"], dtype=np.float64)
    frozen_valid = np.asarray(target["valid"], dtype=bool)
    labels = load_labels(Path(meta["sid_path"]), frozen_valid)
    base_singular = np.linalg.norm(frozen_raw, axis=0)

    # The trained target file is the base reference. Rebuild it once as a solver check.
    check_coords, check_valid, check_singular, check_method = variant_coords(
        a, 0.5, tree_norm, False, "propack"
    )
    solver = "propack"
    check_proc = procrustes(check_coords, frozen_coords, frozen_valid)
    if check_proc > 1e-3:
        solver = "arpack"
        check_coords, check_valid, check_singular, check_method = variant_coords(
            a, 0.5, tree_norm, False, "arpack"
        )
        check_proc = procrustes(check_coords, frozen_coords, frozen_valid)
    if not np.array_equal(check_valid, frozen_valid):
        raise ValueError(f"{motif}: valid mask drifts")
    header = {
        "tree_norm": tree_norm,
        "nnz": int(a.nnz),
        "valid": int(frozen_valid.sum()),
        "reconstruction": {
            "max_abs_diff_vs_frozen": float(np.abs(check_coords - frozen_coords)[frozen_valid].max()),
            "procrustes_vs_frozen": float(check_proc),
            "svd_method": check_method,
            "solver_used_for_variants": solver,
        },
        "top_singular": [float(x) for x in base_singular[:8]],
    }
    rows = {}
    base_coords = check_coords
    base_acc, base_margin = centroid_metrics(base_coords, labels, frozen_valid)
    frozen_acc, frozen_margin = centroid_metrics(frozen_coords, labels, frozen_valid)
    rows["base"] = {
        "beta": 0.5, "norm": tree_norm, "whiten": False, "svd_method": check_method,
        "procrustes_vs_base": 0.0, "eta2_L1": eta2(base_coords, labels, frozen_valid),
        "acc_L1": base_acc, "margin_L1": base_margin,
        "frozen_eta2_L1": eta2(frozen_coords, labels, frozen_valid),
        "frozen_acc_L1": frozen_acc, "frozen_margin_L1": frozen_margin,
        "eff_rank32": base_singular.sum() ** 2 / max((base_singular ** 2).sum(), 1e-30),
        "top1_share": float(base_singular[0] / base_singular.sum()),
    }
    print(f"[{motif}] base      {'frozen':10s} eta2={rows['base']['eta2_L1']:.4f} "
          f"margin={base_margin:.4f} acc={base_acc:.4f} proc_vs_frozen="
          f"{header['reconstruction']['procrustes_vs_frozen']:.4e}", flush=True)
    variants = [
        ("beta0.0", 0.0, tree_norm, False),
        ("beta0.25", 0.25, tree_norm, False),
        ("beta0.75", 0.75, tree_norm, False),
        ("beta1.0", 1.0, tree_norm, False),
        ("norm_sym", 0.5, "sym", False),
        ("norm_left", 0.5, "left", False),
        ("norm_row", 0.5, "row", False),
        ("whiten", 0.5, tree_norm, True),
    ]
    for name, beta, norm, whiten in variants:
        coords, valid, singular, method = variant_coords(a, beta, norm, whiten, solver)
        if not np.array_equal(valid, frozen_valid):
            raise ValueError(f"{motif}/{name}: valid mask drifts")
        acc, margin = centroid_metrics(coords, labels, valid)
        rows[name] = {
            "beta": beta, "norm": norm, "whiten": whiten, "svd_method": method,
            "procrustes_vs_base": procrustes(coords, base_coords, frozen_valid),
            "eta2_L1": eta2(coords, labels, valid), "acc_L1": acc, "margin_L1": margin,
            "eff_rank32": effective_rank(singular),
            "top1_share": float(singular[0] / singular.sum()),
        }
        print(f"[{motif}] {name:9s} {method:10s} proc={rows[name]['procrustes_vs_base']:.4f} "
              f"eta2={rows[name]['eta2_L1']:.4f} margin={margin:.4f} acc={acc:.4f}", flush=True)
    return {"motif": header, "variants": rows}


def main() -> None:
    result = {
        "schema": "genrec.issue849.diagnosis/1",
        "rank": RANK,
        "seed": SEED,
        "motifs": {},
        "frozen": {},
        "cross_motif": {},
        "variants": {},
    }
    force = "--force" in sys.argv
    wanted = [x for x in sys.argv[1:] if x in ISSUE_DIRS]
    motifs_to_run = wanted if wanted else list(ISSUE_DIRS)
    for motif, issue in ISSUE_DIRS.items():
        cache = OUT / f"diag_{motif}.json"
        if motif not in motifs_to_run:
            cached = json.loads(cache.read_text())
            result["motifs"][motif] = cached["motif"]
            result["variants"][motif] = cached["variants"]
            print(f"[{motif}] cache only", flush=True)
            continue
        if cache.exists() and not force:
            cached = json.loads(cache.read_text())
            print(f"[{motif}] cached", flush=True)
        else:
            cached = run_motif(motif, issue)
            cache.write_text(json.dumps(cached, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        result["motifs"][motif] = cached["motif"]
        result["variants"][motif] = cached["variants"]

    frozen = {}
    for motif, issue in ISSUE_DIRS.items():
        frozen[motif] = {"issue": issue, **frozen_stage_numbers(issue)}
    result["frozen"] = frozen

    motifs = list(ISSUE_DIRS)
    l1_er = [frozen[m]["l1_hard_er"] for m in motifs]
    l1_loss = [frozen[m]["first_loss"]["L1"] for m in motifs]
    hits = [frozen[m]["hits"] for m in motifs]
    base_margin = [result["variants"][m]["base"]["margin_L1"] for m in motifs]
    base_eta = [result["variants"][m]["base"]["eta2_L1"] for m in motifs]
    result["cross_motif"] = {
        "pearson_l1_hard_er_vs_L1_first_loss": pearson(l1_er, l1_loss),
        "pearson_L1_first_loss_vs_hits": pearson(l1_loss, hits),
        "pearson_base_margin_vs_L1_first_loss": pearson(base_margin, l1_loss),
        "pearson_base_eta2_vs_L1_first_loss": pearson(base_eta, l1_loss),
        "spread_L1_first_loss": {"min": int(min(l1_loss)), "max": int(max(l1_loss))},
    }

    # Variant decision: improves both L1 separability proxies on every motif while
    # staying inside a compatibility band (Procrustes residual vs base).
    decision = {}
    for name in result["variants"][motifs[0]]:
        if name == "base":
            continue
        better_eta = sum(result["variants"][m][name]["eta2_L1"] > result["variants"][m]["base"]["eta2_L1"] for m in motifs)
        better_margin = sum(result["variants"][m][name]["margin_L1"] > result["variants"][m]["base"]["margin_L1"] for m in motifs)
        max_proc = max(result["variants"][m][name]["procrustes_vs_base"] for m in motifs)
        min_proc = min(result["variants"][m][name]["procrustes_vs_base"] for m in motifs)
        decision[name] = {
            "motifs_better_eta2": int(better_eta),
            "motifs_better_margin": int(better_margin),
            "procrustes_min": float(min_proc),
            "procrustes_max": float(max_proc),
            "compatible_all": bool(max_proc < 0.10),
        }
    result["decision"] = decision
    (OUT / "DIAGNOSIS.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(OUT / "DIAGNOSIS.json"),
                      "cross_motif": result["cross_motif"], "decision": decision}, indent=2))


if __name__ == "__main__":
    main()
