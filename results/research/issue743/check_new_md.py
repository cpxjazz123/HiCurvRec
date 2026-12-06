from __future__ import annotations
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
rows = []
for name in ("11_HypRQ-VAE", "12_GeometryAwareHyperbolicRQVAE"):
    text = (ROOT / "reprodce_data" / "md" / (name + ".md")).read_text(encoding="utf-8")
    rows.append({
        "paper": name,
        "display_formulas": len(re.findall(r"\$\$", text)) // 2,
        "inline_formulas": len(re.findall(r"(?<!\$)\$(?!\$)", text)) // 2,
        "table_rows": len(re.findall(r"^\|.*\|.*$", text, flags=re.M)),
        "headers": len(re.findall(r"^#{1,3} ", text, flags=re.M)),
        "missing_key_tokens": [t for t in ("\\mathcal", "\\sum", "\\oplus") if t not in text],
    })
print(json.dumps(rows, indent=2, ensure_ascii=False))
assert all(not row["missing_key_tokens"] for row in rows)
