"""Five mechanism mutations for issue #685; each must make the bispectral tests fail."""
from __future__ import annotations
import shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "stage2_RQ-VAE" / "TIGER_2018_graphffl_bispectral_rq"
WORK = REPO / "results" / "research" / "issue685" / "_mutation_tree"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
MUTATIONS = {
    "no_straight_through_alpha": ("return clamped + (theta - theta.detach())", "return clamped"),
    "mix_missing_minus_t0": ("return t0 + alpha * (product - t0)", "return t0 + alpha * product"),
    "exp_c0_forward_only": ("return z - c * z * r2 / 6.0", "return z"),
    "curvature_ignored": ("return c_max * torch.tanh(theta)", "return torch.zeros_like(theta)"),
    "in_curvature_ignored": ("torch.cat([exp_map(out, c_out), exp_map(inn, c_in)], dim=-1)", "torch.cat([exp_map(out, c_out), exp_map(inn, torch.zeros_like(c_in))], dim=-1)"),
}
SELECTED = [
    "tests/test_bispectral.py::test_alpha_zero_is_bitwise_t0",
    "tests/test_bispectral.py::test_alpha_gradient_at_zero_and_below",
    "tests/test_bispectral.py::test_both_curvatures_receive_gradient_when_gate_open",
    "tests/test_bispectral.py::test_exp_zero_is_identity_and_continuous",
    "tests/test_bispectral.py::test_alpha_one_c_zero_is_bidirectional_product",
]
def main():
    rows=[]
    for name,(old,new) in MUTATIONS.items():
        if WORK.exists(): shutil.rmtree(WORK)
        shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("__pycache__",".pytest_cache","logs"))
        path=WORK/"model"/"bispectral.py"; text=path.read_text()
        if old not in text: raise SystemExit("missing target "+name)
        path.write_text(text.replace(old,new,1))
        done=subprocess.run([PY,"-m","pytest",*SELECTED,"-q"],cwd=WORK,capture_output=True,text=True,timeout=300)
        rows.append((name,done.returncode!=0)); print(name, "DETECTED" if done.returncode!=0 else "MISSED", flush=True)
    shutil.rmtree(WORK, ignore_errors=True)
    print({"total":len(rows),"detected":sum(x[1] for x in rows)})
    return 0 if all(x[1] for x in rows) else 1
if __name__=="__main__": sys.exit(main())
