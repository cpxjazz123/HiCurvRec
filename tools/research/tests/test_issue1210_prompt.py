"""Issue #1210: the actual auto-research prompt targets TIGER codebook quality."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROMPT = ROOT / ".omp" / "motifgraphsid-iteration-prompt.md"
EXTENSION = ROOT / ".omp" / "extensions" / "motifgraphsid-iteration.ts"


def test_prompt_is_dynamic_and_declares_issue1210_contract():
    text = PROMPT.read_text(encoding="utf-8")
    assert "{{iteration}}" in text
    assert "{{cap}}" in text
    assert "{{previous_context}}" in text
    assert "TIGER" in text
    assert "256" in text
    assert "128" in text
    assert "0.4" in text
    assert "#1209" in text
    assert "Stage4" in text and "T5" in text
    assert "首个通过准入" in text
    assert "无结构监督" in text


def test_extension_reads_prompt_from_disk_on_each_build():
    source = EXTENSION.read_text(encoding="utf-8")
    assert 'const PROMPT_REL = ".omp/motifgraphsid-iteration-prompt.md";' in source
    assert "fs.readFileSync(templatePath" in source
    assert '.replaceAll("{{iteration}}"' in source
    assert '.replaceAll("{{cap}}"' in source
    assert '.replaceAll("{{previous_context}}"' in source


def test_prompt_update_record_binds_current_hashes():
    record = json.loads((ROOT / "results" / "research" / "issue1210" /
                         "PROMPT_UPDATE.json").read_text(encoding="utf-8"))
    prompt_sha = hashlib.sha256(PROMPT.read_bytes()).hexdigest()
    extension_sha = hashlib.sha256(EXTENSION.read_bytes()).hexdigest()
    assert record["prompt"]["after_sha256"] == prompt_sha
    assert record["scheduler_entry"]["sha256"] == extension_sha
    assert record["prompt"]["placeholders_preserved"] == [
        "{{iteration}}", "{{cap}}", "{{previous_context}}"
    ]
