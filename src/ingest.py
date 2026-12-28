"""Member 1: document parsing, metadata extraction, and token-based chunking."""

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pymupdf
import yaml
from bs4 import BeautifulSoup
from transformers import AutoTokenizer

from src.models import DocumentChunk

_TOKENIZER = None


def _get_tokenizer():
    """Lazy-load the BAAI/bge-small-en-v1.5 tokenizer once."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    return _TOKENIZER


def _chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping token chunks using BAAI/bge-small-en-v1.5."""
    if not text or not text.strip():
        return []

    tokenizer = _get_tokenizer()
    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not token_ids:
        return []
    if len(token_ids) <= chunk_size:
        return [text.strip()]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(token_ids), step):
        end = start + chunk_size
        chunk_ids = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(token_ids):
            break
    return chunks


def _extract_cves(text: str) -> list[str]:
    """Extract unique CVE identifiers from text."""
    return sorted(set(re.findall(r"CVE-\d{4}-\d{4,7}", text, flags=re.IGNORECASE)))


def _load_kev_ids(raw_path: Path) -> set[str]:
    """Load CVE IDs from CISA KEV catalog if present."""
    kev_ids: set[str] = set()
    for p in raw_path.rglob("*.json"):
        if "cisa_catalog" in p.name.lower() or "known_exploited" in p.name.lower():
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                for item in data.get("vulnerabilities", []):
                    cve_id = item.get("cveID")
                    if cve_id:
                        kev_ids.add(cve_id)
            except Exception:
                pass
    return kev_ids


def parse_pdf(path: Path, chunk_size: int = 400, overlap: int = 50) -> list[DocumentChunk]:
    """Parse PDF files using PyMuPDF while preserving block reading order."""
    chunks: list[DocumentChunk] = []
    doc = pymupdf.open(path)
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


def parse_json_stix(
    path: Path,
    kev_ids: set[str] | None = None,
    min_cvss: float = 9.0,
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[DocumentChunk]:
    """Parse CISA KEV, filtered NVD CVE 2.0 JSON, or active STIX 2.1 attack-patterns."""
    data: Any = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    chunks: list[DocumentChunk] = []
    kev_ids = kev_ids or set()

    # Case 1: CISA KEV Catalog (has "catalogVersion" and "vulnerabilities")
    if isinstance(data, dict) and "catalogVersion" in data and "vulnerabilities" in data:
        for item in data.get("vulnerabilities", []):
            cve_id = item.get("cveID", "")
            if not cve_id:
                continue
            name = item.get("vulnerabilityName", "")
            desc = item.get("shortDescription", "")
            action = item.get("requiredAction", "")
            ransomware = item.get("knownRansomwareCampaignUse", "Unknown")
            text = (
                f"CISA KEV CVE ID: {cve_id}\n"
                f"Name: {name}\n"
                f"Known Ransomware Use: {ransomware}\n"
                f"Description: {desc}\n"
                f"Required Action: {action}"
            )
            parts = _chunk_text(text, chunk_size, overlap)
            for part_idx, part in enumerate(parts, start=1):
                chunk_id = (
                    f"{path.stem}::{cve_id}"
                    if len(parts) == 1
                    else f"{path.stem}::{cve_id}_c{part_idx}"
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=part,
                        metadata={
                            "source_file": path.name,
                            "file_format": "json_kev",
                            "cve_id": cve_id,
                            "in_kev": True,
                            "ransomware": ransomware,
                        },
                    )
                )
        return chunks

    # Case 2: NVD CVE 2.0 JSON feed (filtered to KEV or CVSS >= min_cvss)
    if isinstance(data, dict) and "vulnerabilities" in data:
        for idx, item in enumerate(data.get("vulnerabilities", []), start=1):
            cve = item.get("cve", {})
            cve_id = cve.get("id", f"unknown_{idx}")
            cvss_score = None
            metrics = cve.get("metrics", {})
            for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
                if key in metrics and metrics[key]:
                    cvss_score = metrics[key][0].get("cvssData", {}).get("baseScore")
                    break

            in_kev = cve_id in kev_ids
            if not in_kev and (cvss_score is None or cvss_score < min_cvss):
                continue

            descriptions = cve.get("descriptions", [])
            desc_text = next(
                (d.get("value", "") for d in descriptions if d.get("lang") == "en"),
                "",
            )
            text = (
                f"CVE ID: {cve_id}\n"
                f"CVSS Score: {cvss_score}\n"
                f"In CISA KEV: {in_kev}\n"
                f"Description: {desc_text}"
            )
            parts = _chunk_text(text, chunk_size, overlap)
            for part_idx, part in enumerate(parts, start=1):
                chunk_id = (
                    f"{path.stem}::{cve_id}"
                    if len(parts) == 1
                    else f"{path.stem}::{cve_id}_c{part_idx}"
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=part,
                        metadata={
                            "source_file": path.name,
                            "file_format": "json_nvd",
                            "cve_id": cve_id,
                            "cvss": cvss_score,
                            "in_kev": in_kev,
                        },
                    )
                )
        return chunks

    # Case 3: STIX 2.1 Bundle (active attack-patterns only)
    if isinstance(data, dict) and "objects" in data:
        for idx, obj in enumerate(data.get("objects", []), start=1):
            if obj.get("type") != "attack-pattern":
                continue
            if obj.get("revoked") or obj.get("x_mitre_deprecated"):
                continue
            name = obj.get("name", "")
            description = obj.get("description", "")
            if not (name or description):
                continue
            tactics = [
                phase.get("phase_name")
                for phase in obj.get("kill_chain_phases", [])
                if phase.get("phase_name")
            ]
            text = (
                f"STIX Type: attack-pattern\n"
                f"Name: {name}\n"
                f"Tactics: {', '.join(tactics)}\n"
                f"Description: {description}"
            )
            parts = _chunk_text(text, chunk_size, overlap)
            for part_idx, part in enumerate(parts, start=1):
                chunk_id = (
                    f"{path.stem}::stix_{idx}"
                    if len(parts) == 1
                    else f"{path.stem}::stix_{idx}_c{part_idx}"
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=part,
                        metadata={
                            "source_file": path.name,
                            "file_format": "stix_2.1",
                            "stix_type": "attack-pattern",
                            "tactic": tactics,
                            "cve_ids": _extract_cves(part),
                        },
                    )
                )
        return chunks

    # Fallback: generic JSON document
    raw_text = json.dumps(data, indent=2)
    for part_idx, part in enumerate(_chunk_text(raw_text, chunk_size, overlap), start=1):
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


def parse_yaml(path: Path, chunk_size: int = 400, overlap: int = 50) -> list[DocumentChunk]:
    """Parse YAML / Sigma detection rules with token-based chunking when over limit."""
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
        parts = _chunk_text(text, chunk_size, overlap)
        for part_idx, part in enumerate(parts, start=1):
            chunk_id = (
                f"{path.stem}::yaml_{idx}"
                if len(parts) == 1
                else f"{path.stem}::yaml_{idx}_c{part_idx}"
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=part,
                    metadata={
                        "source_file": path.name,
                        "file_format": "yaml",
                        "title": title,
                        "level": level,
                        "tactic": tags if isinstance(tags, list) else [],
                        "cve_ids": _extract_cves(part),
                    },
                )
            )
    return chunks


def parse_markdown_or_html(
    path: Path, chunk_size: int = 400, overlap: int = 50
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
    kev_ids = _load_kev_ids(raw_path)
    all_chunks: list[DocumentChunk] = []

    for file_path in sorted(raw_path.rglob("*")):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            all_chunks.extend(parse_pdf(file_path))
        elif ext == ".json":
            all_chunks.extend(parse_json_stix(file_path, kev_ids=kev_ids))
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