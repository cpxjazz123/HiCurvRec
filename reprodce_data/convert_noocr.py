"""Batch PDF -> Markdown with formula enrichment, OCR off (digital PDFs).

docling defaults do_ocr=True, which needlessly runs RapidOCR on text PDFs and
dominates runtime. Formulas and tables stay enabled.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, AcceleratorOptions

opts = PdfPipelineOptions()
opts.do_ocr = False
opts.do_formula_enrichment = True
opts.do_table_structure = True
opts.table_structure_options.do_cell_matching = True
opts.accelerator_options = AcceleratorOptions(device="cuda", num_threads=4)

conv = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)

for pdf in sorted(Path("papers").glob("*.pdf")):
    md = pdf.with_suffix(".md")
    t0 = time.time()
    res = conv.convert(str(pdf))
    md.write_text(res.document.export_to_markdown(), encoding="utf-8")
    print(f"{pdf.name}: {time.time()-t0:.1f}s size={md.stat().st_size}", flush=True)
