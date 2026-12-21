"""Member 1: document parsing, metadata extraction, and chunking."""
"""Member 1: document parsing, metadata extraction, and chunking."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import fitz  # pymupdf
import yaml
from bs4 import BeautifulSoup

from src.models import DocumentChunk


def _chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def _extract_cves(text: str) -> list[str]:
    """Extract unique CVE identifiers from text."""
    return sorted(set(re.findall(r"CVE-\d{4}-\d{4,7}", text, flags=re.IGNORECASE)))


def parse_pdf(path: Path, chunk_size: int = 300, overlap: int = 50) -> list[DocumentChunk]:
    """Parse PDF files using PyMuPDF while preserving block reading order."""
    chunks: list[DocumentChunk] = []
    doc = fitz.open(path)
    try:
        for page_idx, page in enumerate(doc, start=1):
            # sort=True keeps multi-column layouts in top-to-bottom, left-to-right order
            text = page.get_text("text", sort=True).strip()
            if not text:
                continue
            for part_idx, part in enumerate(_chunk_text(text, chunk_size, overlap), start=1):
                cves = _extract_cves(part)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.stem}::p{page_idx}_c{part_idx}",
                        text=part,
                        metadata={
                            "source_file": path.name,
                            "file_format": "pdf",
                            "page": page_idx,
                            "cve_ids": cves,
                        },
                    )
                )
    finally:
        doc.close()
    return chunks


def parse_json_stix(path: Path) -> list[DocumentChunk]:
    """Parse NVD CVE JSON feeds or STIX 2.1 threat intelligence bundles."""
    data: Any = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    chunks: list[DocumentChunk] = []

    # Case 1: NVD CVE 2.0 JSON feed
    if isinstance(data, dict) and "vulnerabilities" in data:
        for idx, item in enumerate(data.get("vulnerabilities", []), start=1):
            cve = item.get("cve", {})
            cve_id = cve.get("id", f"unknown_{idx}")
            descriptions = cve.get("descriptions", [])
            desc_text = next(
                (d.get("value", "") for d in descriptions if d.get("lang") == "en"),
                "",
            )
            cvss_score = None
            metrics = cve.get("metrics", {})
            for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
                if key in metrics and metrics[key]:
                    cvss_score = metrics[key][0].get("cvssData", {}).get("baseScore")
                    break
            text = f"CVE ID: {cve_id}\nCVSS Score: {cvss_score}\nDescription: {desc_text}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.stem}::{cve_id}",
                    text=text.strip(),
                    metadata={
                        "source_file": path.name,
                        "file_format": "json_nvd",
                        "cve_id": cve_id,
                        "cvss": cvss_score,
                    },
                )
            )
        return chunks

    # Case 2: STIX 2.1 Bundle
    if isinstance(data, dict) and "objects" in data:
        for idx, obj in enumerate(data.get("objects", []), start=1):
            stix_type = obj.get("type", "unknown")
            name = obj.get("name", "")
            description = obj.get("description", "")
            if not (name or description):
                continue
            tactics = [
                phase.get("phase_name")
                for phase in obj.get("kill_chain_phases", [])
                if phase.get("phase_name")
            ]
            text = f"STIX Type: {stix_type}\nName: {name}\nDescription: {description}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.stem}::stix_{idx}",
                    text=text.strip(),
                    metadata={
                        "source_file": path.name,
                        "file_format": "stix_2.1",
                        "stix_type": stix_type,
                        "tactic": tactics,
                        "cve_ids": _extract_cves(text),
                    },
                )
            )
        return chunks

    # Fallback: generic JSON document
    raw_text = json.dumps(data, indent=2)
    for part_idx, part in enumerate(_chunk_text(raw_text), start=1):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{path.stem}::json_{part_idx}",
                text=part,
                metadata={
                    "source_file": path.name,
                    "file_format": "json",
                    "cve_ids": _extract_cves(part),
                },
            )
        )
    return chunks


def parse_yaml(path: Path) -> list[DocumentChunk]:
    """Parse YAML / Sigma detection rules atomically to preserve syntax boundaries."""
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    chunks: list[DocumentChunk] = []

    for idx, doc in enumerate(yaml.safe_load_all(raw_text), start=1):
        if not isinstance(doc, dict):
            continue
        title = str(doc.get("title", path.stem))
        description = str(doc.get("description", ""))
        tags = doc.get("tags", [])
        level = doc.get("level", "")
        text = (
            f"Rule Title: {title}\n"
            f"Severity Level: {level}\n"
            f"Description: {description}\n"
            f"Tags: {', '.join(tags) if isinstance(tags, list) else tags}\n\n"
            f"Raw YAML Rule:\n{raw_text.strip()}"
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{path.stem}::yaml_{idx}",
                text=text.strip(),
                metadata={
                    "source_file": path.name,
                    "file_format": "yaml",
                    "title": title,
                    "level": level,
                    "tactic": tags if isinstance(tags, list) else [],
                    "cve_ids": _extract_cves(text),
                },
            )
        )
    return chunks


def parse_markdown_or_html(
    path: Path, chunk_size: int = 300, overlap: int = 50
) -> list[DocumentChunk]:
    """Parse Markdown by heading hierarchy or HTML via BeautifulSoup."""
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    ext = path.suffix.lower()

    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(raw_text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        clean_text = soup.get_text(separator="\n")
        sections = [("HTML Body", clean_text)]
    else:
        # Split Markdown on #, ##, ### headings
        sections = []
        current_header = "Overview"
        current_lines: list[str] = []
        for line in raw_text.splitlines():
            if re.match(r"^#{1,3}\s+", line):
                if current_lines:
                    sections.append((current_header, "\n".join(current_lines).strip()))
                current_header = line.lstrip("#").strip()
                current_lines = []
            else:
                current_lines.append(line)
        if current_lines:
            sections.append((current_header, "\n".join(current_lines).strip()))

    chunks: list[DocumentChunk] = []
    chunk_counter = 1
    for header, body in sections:
        if not body.strip():
            continue
        for part in _chunk_text(body, chunk_size, overlap):
            contextual_text = f"Section: {header}\n{part}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.stem}::s{chunk_counter}",
                    text=contextual_text,
                    metadata={
                        "source_file": path.name,
                        "file_format": "html" if ext in {".html", ".htm"} else "markdown",
                        "section": header,
                        "cve_ids": _extract_cves(contextual_text),
                    },
                )
            )
            chunk_counter += 1
    return chunks


def ingest_directory(
    raw_dir: str | Path = "data/raw",
    output_path: str | Path | None = "data/processed/chunks.json",
) -> list[DocumentChunk]:
    """Walk raw_dir, parse all supported formats, and optionally save chunks to JSON."""
    raw_path = Path(raw_dir)
    all_chunks: list[DocumentChunk] = []

    for file_path in sorted(raw_path.rglob("*")):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            all_chunks.extend(parse_pdf(file_path))
        elif ext == ".json":
            all_chunks.extend(parse_json_stix(file_path))
        elif ext in {".yml", ".yaml"}:
            all_chunks.extend(parse_yaml(file_path))
        elif ext in {".md", ".markdown", ".html", ".htm"}:
            all_chunks.extend(parse_markdown_or_html(file_path))

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps([asdict(c) for c in all_chunks], indent=2),
            encoding="utf-8",
        )
    return all_chunks


if __name__ == "__main__":
    chunks = ingest_directory()
    print(f"Ingested {len(chunks)} chunks into data/processed/chunks.json")