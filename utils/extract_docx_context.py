from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = {"w": W_NS, "m": M_NS}


def _read_zip_text(zf: zipfile.ZipFile, name: str) -> str:
    try:
        with zf.open(name) as f:
            return f.read().decode("utf-8", errors="replace")
    except KeyError:
        return ""


def _extract_paragraph_texts(xml_text: str) -> list[str]:
    if not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    paragraphs: list[str] = []
    for p in root.findall(".//w:p", NS):
        tokens = []
        for t in p.findall(".//w:t", NS):
            if t.text:
                tokens.append(t.text)
        if tokens:
            paragraphs.append("".join(tokens))
    return paragraphs


def _extract_omml_blocks(xml_text: str) -> list[str]:
    if not xml_text.strip():
        return []
    blocks: list[str] = []
    for pattern in [r"<m:oMathPara[\s\S]*?</m:oMathPara>", r"<m:oMath[\s\S]*?</m:oMath>"]:
        blocks.extend(re.findall(pattern, xml_text))
    return blocks


def extract_docx_context(docx_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(docx_path, "r") as zf:
        entries = sorted(zf.namelist())
        (out_dir / "package_entries.txt").write_text("\n".join(entries), encoding="utf-8")

        document_xml = _read_zip_text(zf, "word/document.xml")
        footnotes_xml = _read_zip_text(zf, "word/footnotes.xml")
        endnotes_xml = _read_zip_text(zf, "word/endnotes.xml")

        if document_xml:
            (out_dir / "document.raw.xml").write_text(document_xml, encoding="utf-8")
        if footnotes_xml:
            (out_dir / "footnotes.raw.xml").write_text(footnotes_xml, encoding="utf-8")
        if endnotes_xml:
            (out_dir / "endnotes.raw.xml").write_text(endnotes_xml, encoding="utf-8")

        document_paragraphs = _extract_paragraph_texts(document_xml)
        footnote_paragraphs = _extract_paragraph_texts(footnotes_xml)

        (out_dir / "document_text.txt").write_text("\n\n".join(document_paragraphs), encoding="utf-8")
        (out_dir / "footnotes_text.txt").write_text("\n\n".join(footnote_paragraphs), encoding="utf-8")

        omml_blocks = _extract_omml_blocks(document_xml) + _extract_omml_blocks(footnotes_xml)
        (out_dir / "equations_omml.xml").write_text("\n\n".join(omml_blocks), encoding="utf-8")

        media_entries = [
            (name, zf.getinfo(name).file_size)
            for name in entries
            if name.startswith("word/media/")
        ]
        with (out_dir / "media_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["media_path", "bytes"])
            writer.writerows(media_entries)

        summary = {
            "document_chars": len("".join(document_paragraphs)),
            "footnotes_chars": len("".join(footnote_paragraphs)),
            "document_paragraphs": len(document_paragraphs),
            "footnote_paragraphs": len(footnote_paragraphs),
            "omml_blocks": len(omml_blocks),
            "media_files": len(media_entries),
            "package_entries": len(entries),
        }

    summary_lines = [f"{k}: {v}" for k, v in summary.items()]
    (out_dir / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    docx = repo_root / "Memoria TFG.docx"
    out = repo_root / "docs" / "docx_context" / "Memoria_TFG"

    if not docx.exists():
        raise FileNotFoundError(f"DOCX no encontrado: {docx}")

    extract_docx_context(docx, out)
    print(f"Extraído contexto DOCX en: {out}")
