"""Issue #308: match the 2018 SIDs against the actual R2 objects."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "results/research/issue139")
import r2_layout

OUT = Path("results/research/issue308")
TARGETS = {
    "c2421a21fcef630bdaa2fc41a4a74e418733ba189473fe9911899f6ee79b5174": "TIGER_2018_base_rq",
    "0c29570dc6d302df99f1f3233d66b7828f45d6a87af51a39e49b9c7357970f62": "TIGER_2018_rq",
    "a75ce44b936acf75af9f230041cb797473850f0a91b020b1c204b57e2ed023c1": "TIGER_2018_beh_rq/2ad97bf6",
    "da4a8cac2fa7da12a81d": "",
    "a4aae887378631bfa8e9": "",
    "6bc500078532dad3c6bddb3ac17af78a157544faa04a97ca733b09039c4c9197": "TIGER_2018_rgeo_rq",
    "367b0a1e2022e956123e37ce1a4810ccc191ba541b49b2589835ed47f718da0b": "TIGER_2018_brM2_rq",
    "ab9494113c0283aac85396442f4ef402b5c59f71e9faa4b9f0410954a5a86c40": "TIGER_2018_brLH_rq",
}


def main() -> int:
    listing = r2_layout.rclone(["lsf", r2_layout.BUCKET, "-R", "--files-only", "--format", "sp"], timeout=600)
    lines = [line for line in (listing.stdout if isinstance(listing.stdout, str) else listing.stdout.decode()).splitlines() if line.strip()]
    per_number = {}
    for line in lines:
        parts = line.split(";", 1)
        if len(parts) < 2:
            continue
        size, path = parts
        number = path.split("/")[0]
        per_number.setdefault(number, []).append((path, size))
    numbers = sorted(per_number)
    report = {"schema": "genrec.issue308.r2/1", "numbers": len(numbers), "objects": len(lines),
              "matches": {}, "entries": {}}
    for number in numbers:
        files = per_number[number]
        names = [path.split("/")[1] if path.count("/") > 1 else "" for path, _ in files]
        dirs = sorted({name for name in names if name and not name.endswith(".json")
                       and not name.endswith(".pth")})
        has_sid = any(path.endswith("/item_sids.json") or path.endswith("item_sids.json")
                      for path, _ in files)
        has_ckpt = any(path.endswith("rqvae_best.pth") for path, _ in files)
        has_recall = any(path.endswith("recall.json") for path, _ in files)
        report["entries"][number] = {"files": len(files), "dirs": dirs[:4],
                                     "four_piece": bool(has_sid and has_ckpt and has_recall)}
        if not has_sid:
            continue
        sid_path = next(path for path, _ in files
                        if path.endswith("/item_sids.json") or path.endswith("item_sids.json"))
        result = r2_layout.rclone(["cat", "%s/%s" % (r2_layout.BUCKET, sid_path)], timeout=600)
        payload = result.stdout if isinstance(result.stdout, bytes) else result.stdout.encode()
        digest = hashlib.sha256(payload).hexdigest()
        for prefix, label in TARGETS.items():
            if digest == prefix or digest.startswith(prefix[:16]):
                report["matches"].setdefault(label or prefix, []).append(
                    {"number": number, "dirs": dirs[:2], "sid_sha256": digest})
    (OUT / "R2_AUDIT_308.json").write_text(json.dumps(report, indent=1))
    print("numbers", report["numbers"], "objects", report["objects"])
    for label, hits in sorted(report["matches"].items()):
        print(label, "->", [(hit["number"], hit["dirs"]) for hit in hits])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
