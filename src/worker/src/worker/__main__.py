"""Docling worker CLI.

Invoked as ``docling convert ...`` / ``docling probe`` from the main Aria
env via the ~/.aria/bin/docling shim. Emits one JSON object on stdout.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

_MODEL_PRESETS = {
    "ibm-granite/granite-docling-258m": "granite_docling",
    "ibm-granite/granite-docling-v2-500m": "granite_docling_v2_500m",
    "ibm-granite/granite-docling-v2-2b": "granite_docling_v2_2b",
}


def _preset_for_model(model_id: str) -> str:
    """Map the configured HF model ID to a Docling VLM preset.

    ``ARIA_DOCLING_MODEL`` may be a Granite model ID or a Docling preset ID.
    Unknown repositories fail loudly rather than silently running 258M.
    """
    value = model_id.strip()
    preset = _MODEL_PRESETS.get(value.lower())
    if preset is not None:
        return preset
    from docling.datamodel.pipeline_options import VlmConvertOptions

    if value in VlmConvertOptions.list_preset_ids():
        return value
    raise ValueError(
        f"Unsupported Docling model {model_id!r}. Set ARIA_DOCLING_MODEL to "
        "ibm-granite/granite-docling-258M, ibm-granite/granite-docling-v2-500m, "
        "ibm-granite/granite-docling-v2-2b, or a Docling VLM preset ID."
    )


def _build_converter(device: str, model_id: str) -> Any:
    """Build a docling ``DocumentConverter`` for the configured VLM.

    Imports docling lazily — this module is never imported by Aria's main
    env; only the isolated worker venv has docling installed.
    """
    from docling.backend.image_backend import ImageDocumentBackend
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        VlmConvertOptions,
        VlmPipelineOptions,
    )
    from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions
    from docling.document_converter import DocumentConverter, FormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline

    preset = _preset_for_model(model_id)
    torch_dtype = "bfloat16" if device == "cuda" else "float32"
    engine = TransformersVlmEngineOptions(
        load_in_8bit=False,
        torch_dtype=torch_dtype,
    )
    vlm_options = VlmConvertOptions.from_preset(preset, engine_options=engine)
    opts = VlmPipelineOptions(
        do_picture_classification=False,
        do_picture_description=False,
        do_table_structure=False,
        generate_page_images=False,
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice(device)),
        vlm_options=vlm_options,
    )
    pdf_fmt = FormatOption(
        pipeline_options=opts,
        backend=PyPdfiumDocumentBackend,
        pipeline_cls=VlmPipeline,
    )
    image_fmt = FormatOption(
        pipeline_options=opts,
        backend=ImageDocumentBackend,
        pipeline_cls=VlmPipeline,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: pdf_fmt, InputFormat.IMAGE: image_fmt}
    )


def _page_count(pdf: Path) -> int:
    import pypdfium2

    doc = pypdfium2.PdfDocument(str(pdf))
    n = len(doc)
    doc.close()
    return n


def _page_count_safe(path: Path) -> int:
    """Page count for any input: PDF pages, image frames, else 1.

    Images report their frame count (a multi-page TIFF is multi-page);
    anything the backend treats as a single page counts as 1.
    """
    if path.suffix.lower() == ".pdf":
        return _page_count(path)
    from PIL import Image

    with Image.open(path) as img:
        return getattr(img, "n_frames", 1)


def _emit(result: dict[str, Any]) -> int:
    """Print a JSON result and return its exit code (1 when not ok)."""
    print(json.dumps(result))
    return 0 if result.get("ok") else 1


class _ErrorLogCapture(logging.Handler):
    """Hold the last ERROR log line (docling logs the real cause there)."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.last = ""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.last = record.getMessage()
        except Exception:  # logging must never break conversion
            pass


def _describe_failure(exc: BaseException, logged: str = "") -> str:
    """Describe *exc* with its cause chain and the last logged ERROR.

    Docling's VLM pipeline raises a generic ``RuntimeError`` while the
    actionable reason (e.g. ``CUDA out of memory``) is only logged, so
    include both in the JSON the main env receives.
    """
    parts = [f"{type(exc).__name__}: {exc}"]
    cause: BaseException | None = exc.__cause__ or exc.__context__
    seen = {id(exc)}
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        parts.append(f"{type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
    detail = " | ".join(parts)
    if logged and logged not in detail:
        detail = f"{detail} | logged: {logged}"
    return detail


def _page_counts(srcs: list[Path], max_pages: int) -> list[int] | dict[str, Any]:
    """Per-file page counts, enforcing the ``max_pages`` cap.

    Returns a list of counts, or an error result dict when any file
    exceeds the cap.
    """
    counts = []
    for src in srcs:
        n = _page_count_safe(src)
        if max_pages and n > max_pages:
            return {
                "ok": False,
                "error": f"page count {n} exceeds max_pages {max_pages} ({src.name})",
            }
        counts.append(n)
    return counts


def _write_chunks(documents: list[Any], out: Path) -> dict[str, Any]:
    """Emit a JSON chunk array via HierarchicalChunker."""
    from docling_core.transforms.chunker.hierarchical_chunker import (
        HierarchicalChunker,
    )

    chunker = HierarchicalChunker()
    items = [
        {"text": c.text, "headings": c.meta.headings or []}
        for document in documents
        for c in chunker.chunk(document)
    ]
    out.write_text(json.dumps(items), encoding="utf-8")
    return {"chunks": len(items)}


def _write_markdown(
    srcs: list[Path],
    documents: list[Any],
    counts: list[int],
    out: Path,
) -> dict[str, Any]:
    """Emit markdown — per-file section comments when batching."""
    parts = [
        f"<!-- {src.name} -->\n{document.export_to_markdown()}"
        if len(srcs) > 1
        else document.export_to_markdown()
        for src, document in zip(srcs, documents)
    ]
    out.write_text("\n\n".join(parts), encoding="utf-8")
    return {
        "markdown_path": str(out),
        "files": [{"name": src.name, "pages": n} for src, n in zip(srcs, counts)],
    }


def cmd_convert(args: argparse.Namespace) -> int:
    srcs = [Path(p) for p in args.input]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Force CPU before torch import when device=="cpu" — must be set
    # before docling/torch is imported inside _build_converter.
    if args.device == "cpu":
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    capture = _ErrorLogCapture()
    logging.getLogger().addHandler(capture)
    try:
        counted = _page_counts(srcs, args.max_pages)
        if isinstance(counted, dict):
            return _emit(counted)
        counts = counted
        conv = _build_converter(args.device, args.model)
        # One converter (one model load) for all inputs — the reason
        # batching exists.
        documents = [conv.convert(src).document for src in srcs]
        dur_ms = int((time.time() - t0) * 1000)
        if args.chunks:
            result = _write_chunks(documents, out)
        else:
            result = _write_markdown(srcs, documents, counts, out)
        return _emit(
            {
                "ok": True,
                "pages": sum(counts),
                "duration_ms": dur_ms,
                "model": args.model,
                "device": args.device,
                **result,
            }
        )
    except Exception as exc:  # surface to the main env as JSON
        return _emit({"ok": False, "error": _describe_failure(exc, capture.last)})
    finally:
        logging.getLogger().removeHandler(capture)


def cmd_probe(args: argparse.Namespace) -> int:
    try:
        import docling  # noqa: F401

        return _emit({"ok": True, "venv": "healthy", "device_hint": args.device})
    except Exception as exc:
        return _emit({"ok": False, "error": str(exc)})


def main() -> int:
    p = argparse.ArgumentParser(prog="docling")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--input", nargs="+", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--device", default="cpu")
    c.add_argument("--max-pages", type=int, default=0)
    c.add_argument(
        "--chunks",
        action="store_true",
        help="emit JSON chunks via HierarchicalChunker instead of markdown",
    )
    pr = sub.add_parser("probe")
    pr.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.cmd == "convert":
        return cmd_convert(args)
    return cmd_probe(args)


if __name__ == "__main__":
    sys.exit(main())
