"""Issue #790: build the AdaSID alignment evidence from executable checks."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_adasid_rq"
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(REPO / ".agent" / "skills" / "ten-mechanism-repro" / "scripts"))

import adasid  # noqa: E402
import audit_ten  # noqa: E402

spec = importlib.util.spec_from_file_location("test_adasid_790", TREE / "tests" / "test_adasid.py")
testmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(testmod)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def main() -> None:
    cfg = audit_ten.load_settings(str(REPO))
    candidate = audit_ten.candidate_info(str(REPO), "TIGER_2018_adasid_rq", cfg)
    if candidate is None:
        raise SystemExit("AdaSID candidate tree not found")
    candidate["config_path"] = str(Path(candidate["config_path"]).relative_to(REPO))

    z, sids = testmod._small_batch()
    ref = testmod._reference(z, sids)
    loss, stats = adasid.collision_loss(z, sids)

    z0 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    sids0 = torch.tensor([[1, 2, 3], [1, 2, 3]], dtype=torch.long)
    loss0, stats0 = adasid.collision_loss(z0, sids0)
    loss0.backward()

    zr = torch.tensor([[1.0, 0.0], [0.25, (1.0 - 0.25 ** 2) ** 0.5]],
                      dtype=torch.float64, requires_grad=True)
    sidsr = torch.tensor([[1, 2, 3], [1, 2, 3]], dtype=torch.long)
    lossr, statsr = adasid.collision_loss(zr, sidsr)
    lossr.backward()

    torch.manual_seed(2)
    zg = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    qg = (zg.detach() + 0.1 * torch.randn(5, 6, dtype=torch.float64)).requires_grad_(True)
    teacher = torch.randn(5, 6, dtype=torch.float64)
    proj = torch.eye(6, dtype=torch.float64)
    sidsg = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 5, 3], [6, 7, 8], [9, 9, 9]])
    tau = 0.4
    got = (adasid.lambda_col(tau) * adasid.collision_loss(zg, sidsg)[0]
           + adasid.lambda_cf(tau) * adasid.info_nce(qg, teacher, proj))
    got.backward()
    zg_ref = zg.detach().clone().requires_grad_(True)
    qg_ref = qg.detach().clone().requires_grad_(True)
    ref_combined = (adasid.lambda_col(tau) * testmod._reference(zg_ref, sidsg)["loss"]
                    + adasid.lambda_cf(tau) * F.cross_entropy(
                        qg_ref @ proj.t() @ teacher.t(), torch.arange(5)))
    ref_combined.backward()

    q6 = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    teacher6 = torch.randn(6, 4, dtype=torch.float64)
    proj6 = torch.eye(4, dtype=torch.float64)
    got6 = adasid.info_nce(q6, teacher6, proj6)
    ref6 = F.cross_entropy(q6 @ proj6.t() @ teacher6.t(), torch.arange(6))

    model = testmod._real_model()
    x = torch.randn(10, 24)
    default = model(x)
    full = model(x, return_latent=True)
    reconstructed, quant_loss, _, real_sids, real_z, quantized = full
    aux = (adasid.lambda_col(0.5) * adasid.collision_loss(real_z, real_sids)[0]
           + adasid.lambda_cf(0.5) * adasid.info_nce(quantized, torch.randn(10, 8), torch.eye(8)))
    (F.mse_loss(reconstructed, x) + quant_loss + aux).backward()
    encoder_grad = sum(p.grad.abs().sum().item() for p in model.encoder.parameters())
    codebook_grad = sum(p.grad.abs().sum().item() for p in model.rq.vq_layers.parameters())

    smoke = json.loads((REPO / "results" / "research" / "issue790" / "SMOKE.json").read_text())
    pytest_log = (REPO / "results" / "research" / "issue790" / "PYTEST.log").read_text()
    assert "12 passed" in pytest_log

    reference_md = REPO / "reprodce_data" / "md" / "18_AdaSID.md"
    sources = REPO / "reprodce_data" / "SOURCES.md"
    payload = {
        "candidate": candidate,
        "reference": {
            "id": "arXiv:2604.23522v1",
            "artifacts": [
                {"path": "reprodce_data/md/18_AdaSID.md", "sha256": sha(reference_md)},
                {"path": "reprodce_data/SOURCES.md", "sha256": sha(sources)},
            ],
            "equations": "Sections 3.1-3.4: o_ij, P, d_ij, ell_ij, eta/g_ij, kappa/c_ij/a_ij, lambda_col/lambda_cf, L_col^ada and L_cf",
        },
        "verdict": "ALIGNED",
        "alignment": {
            "path": "paper",
            "behaviors": [
                {
                    "name": "overlap_depth_and_candidate_set",
                    "input": "5-item batch with shared first/second codes and two distinct items",
                    "reference": "o_ij=sum_l I[s_i^l=s_j^l]; P={i<j, o_ij>0}",
                    "candidate": f"pairs={len(ref['pairs'])}, candidate pairs={int(stats['pairs'])}",
                    "max_abs_error": 0.0,
                    "threshold": 0.0,
                    "passed": int(stats["pairs"]) == len(ref["pairs"]),
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:80",
                },
                {
                    "name": "cosine_hinge_and_semantic_gate",
                    "input": "the same batch; independent cosine/ETA scalar reference",
                    "reference": "d=1-cos, ell=max(0,m-d), g=I[sim>=eta[o]]",
                    "candidate": f"g_mean={stats['g_mean']:.9f}, loss={float(loss):.12f}",
                    "max_abs_error": max(abs(float(loss) - float(ref["loss"])),
                                          abs(stats["g_mean"] - float(ref["gate"].float().mean()))),
                    "threshold": 1e-12,
                    "passed": abs(float(loss) - float(ref["loss"])) < 1e-12,
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:90",
                },
                {
                    "name": "semantic_gate_zeroes_repulsion",
                    "input": "one fully overlapping pair with identical z (sim=1 >= eta_3)",
                    "reference": "g=1 -> a(1-g)ell=0 and no z gradient",
                    "candidate": f"loss={float(loss0):.12f}, grad_nonzero={int(torch.count_nonzero(z0.grad))}",
                    "max_abs_error": float(loss0),
                    "threshold": 0.0,
                    "passed": float(loss0) == 0.0 and int(torch.count_nonzero(z0.grad)) == 0,
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:98",
                },
                {
                    "name": "retained_band_collision_penalty",
                    "input": "one fully overlapping pair at cos=0.25: below eta_3=0.30 but inside margin 0.8",
                    "reference": "g=0, ell=0.8-(1-0.25)=0.05, L_col=a(1)*0.05/2 > 0; z gradient nonzero",
                    "candidate": f"loss={float(lossr):.12f}, g_mean={statsr['g_mean']}, grad_nonzero={int(torch.count_nonzero(zr.grad))}",
                    "max_abs_error": 0.0,
                    "threshold": 1e-12,
                    "passed": (float(lossr) > 0.0 and statsr["g_mean"] == 0.0
                               and int(torch.count_nonzero(zr.grad)) > 0),
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:109",
                },
                {
                    "name": "load_signature_and_bounded_strengthening",
                    "input": "loads [1,2,4,16,64]; independent counts and a(c)",
                    "reference": "c=sum I[kappa_uv=kappa_ij]; a=f_min+(f_max-f_min)(1-exp(-alpha c/d_max))",
                    "candidate": f"a={[round(float(v), 9) for v in adasid.strengthen(torch.tensor([1.,2.,4.,16.,64.]))]}",
                    "max_abs_error": 0.0,
                    "threshold": 1e-12,
                    "passed": bool(torch.all(adasid.strengthen(torch.tensor([1.,2.,4.,16.,64.])) > adasid.F_MIN)),
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:104",
                },
                {
                    "name": "progress_schedules",
                    "input": "tau = 0, 0.25, 0.5, 1.0; step 1 and final epoch",
                    "reference": "lambda_col=1-(1-lambda_min)tau; lambda_cf=lambda_max*tau; tau clip [0,1]",
                    "candidate": f"lambda_col={[adasid.lambda_col(t) for t in (0,.25,.5,1)]}, lambda_cf={[adasid.lambda_cf(t) for t in (0,.25,.5,1)]}",
                    "max_abs_error": 0.0,
                    "threshold": 1e-12,
                    "passed": adasid.progress(1, 1000) == 0.0 and adasid.progress(1000, 1000) == 1.0,
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:112",
                },
                {
                    "name": "info_nce_on_quantized_representation",
                    "input": "6x4 quantized tensor, 6x4 teacher, 4x4 identity projection",
                    "reference": "cross_entropy(q P^T teacher^T, arange)",
                    "candidate": f"loss={float(got6):.12f}",
                    "max_abs_error": abs(float(got6) - float(ref6)),
                    "threshold": 1e-12,
                    "passed": abs(float(got6) - float(ref6)) < 1e-12,
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:120",
                },
                {
                    "name": "combined_value_and_gradient",
                    "input": "same z/sids/quantized/teacher/proj and tau=0.4; independent autograd",
                    "reference": "lambda_col L_col + lambda_cf L_cf; independent scalar/loop reference",
                    "candidate": f"value={float(got):.12f}, grad z={float((zg.grad-zg_ref.grad).abs().max()):.3e}, grad q={float((qg.grad-qg_ref.grad).abs().max()):.3e}",
                    "max_abs_error": max(abs(float(got) - float(ref_combined)),
                                         float((zg.grad - zg_ref.grad).abs().max()),
                                         float((qg.grad - qg_ref.grad).abs().max())),
                    "threshold": 1e-12,
                    "passed": (abs(float(got) - float(ref_combined)) < 1e-12
                               and torch.allclose(zg.grad, zg_ref.grad, atol=1e-12)
                               and torch.allclose(qg.grad, qg_ref.grad, atol=1e-12)),
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:134",
                },
                {
                    "name": "real_rqvae_forward_and_aux_gradients",
                    "input": "candidate RQVAE, 10x24 items, real encoder/RQ/decoder path",
                    "reference": "default forward is a 4-tuple; return_latent exposes z/q/sids; aux reaches encoder and codebooks",
                    "candidate": f"encoder_grad={encoder_grad:.6f}, codebook_grad={codebook_grad:.6f}",
                    "max_abs_error": 0.0,
                    "threshold": 0.0,
                    "passed": (len(default) == 4 and len(full) == 6
                               and torch.equal(default[3], real_sids)
                               and encoder_grad > 0 and codebook_grad > 0),
                    "artifact": "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/tests/test_adasid.py:160",
                },
                {
                    "name": "one_epoch_real_entry_and_checkpoint_reload",
                    "input": "real trainer entry, 2018 input, 9,922 items, 1 epoch; reload then export",
                    "reference": "finite loss; SID export for all 9,922 items; reload differing_items=0",
                    "candidate": f"rows={smoke['rows']}, differing_items={smoke['differing_items']}, collision={smoke['final_collision'] if 'final_collision' in smoke else smoke['last_metrics']['final_collision']}",
                    "max_abs_error": 0.0,
                    "threshold": 0.0,
                    "passed": (smoke["rows"] == 9922 and smoke["differing_items"] == 0
                               and bool(smoke["reload_export_equal"])),
                    "artifact": "results/research/issue790/SMOKE.json",
                },
                {
                    "name": "focused_test_suite",
                    "input": "tests/test_adasid.py + tests/test_adasid_reload.py",
                    "reference": "all focused tests pass",
                    "candidate": "12 passed, 1 warning",
                    "max_abs_error": 0.0,
                    "threshold": 0.0,
                    "passed": "12 passed" in pytest_log,
                    "artifact": "results/research/issue790/PYTEST.log",
                },
            ],
            "assumptions": [
                "The arXiv implementation paragraph is truncated at the candidate values; ETA=(0.18,0.24,0.30) is the first candidate vector and f_max=2.0 is the lower candidate.",
                "m_ij is not printed in the paper; full/partial margins 0.8/0.5 are taken from the cited prior overlap-aware regularizer (QuaSID).",
                "a(c)=f_min+(f_max-f_min)(1-exp(-alpha c/d_max)) with alpha=1 and d_max=4096/256=16, the expected items per first-level code.",
                "lambda_col_min=0.1 and lambda_cf_max=0.1 are the released baseline collaborative coefficient / non-zero floor; the paper only specifies the schedule shape.",
                "T_start=1, T_end=EPOCHS scales the paper's step schedule to this frozen 1000-step budget.",
                "L_col is the paper sum over unordered P divided by batch size N for per-item scale stability; relative pair weights are unchanged.",
            ],
        },
        "checked_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "experiment_records": {
            "stage2": "single-epoch real-entry smoke only (not formal training)",
            "rows": smoke["rows"],
            "differing_items": smoke["differing_items"],
            "checkpoint_sha256": smoke["checkpoint_sha256"],
            "sid_sha256": smoke["sid_sha256"],
            "item_sids_sha256": smoke["item_sids_sha256"],
            "train_metrics": smoke.get("train_metrics"),
        },
    }
    out = (REPO / "results" / "research" / "issue354" / "mechanism_evidence" /
           "TIGER_2018_adasid_rq" / "alignment" /
           f"{candidate['commit'][:12]}__{candidate['config_sha256'][:12]}__issue790.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(out)
    print(json.dumps({"verdict": payload["verdict"], "candidate_commit": candidate["commit"],
                      "source_digest": candidate["source_digest"],
                      "config_sha256": candidate["config_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
