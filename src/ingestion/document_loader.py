"""
M1 — Document Loader
=====================
Loads documents from multiple formats (PDF, TXT, Markdown, DOCX)
and extracts text with metadata (source path, domain tag).
"""

import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class Document:
    """A loaded document with text content and metadata."""
    text: str
    source: str
    domain: str = "general"
    metadata: dict = field(default_factory=dict)

    @property
    def token_count_approx(self) -> int:
        """Rough whitespace-based token count."""
        return len(self.text.split())


def _load_pdf(path: Path) -> str:
    """Extract text from a PDF file."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    except ImportError:
        logger.warning("pypdf not installed — skipping PDF: {}", path)
        return ""


def _load_docx(path: Path) -> str:
    """Extract text from a DOCX file."""
    try:
        import zipfile
        import xml.etree.ElementTree as ET

        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with zipfile.ZipFile(str(path)) as docx:
            xml_content = docx.read("word/document.xml")
        tree = ET.fromstring(xml_content)
        paragraphs = tree.findall(".//w:p", ns)
        lines = []
        for p in paragraphs:
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            lines.append("".join(texts))
        return "\n".join(lines)
    except Exception as e:
        logger.warning("Failed to load DOCX {}: {}", path, e)
        return ""


def _load_text(path: Path) -> str:
    """Load plain text or markdown file."""
    return path.read_text(encoding="utf-8", errors="replace")


def _detect_domain(text: str, path: Path) -> str:
    """
    Heuristic domain tagger based on content and path.
    Tags: general, regulatory, scientific, technical
    """
    text_lower = text[:2000].lower()
    path_str = str(path).lower()

    if any(kw in text_lower for kw in ["regulation", "compliance", "statute", "legal"]):
        return "regulatory"
    if any(kw in text_lower for kw in ["abstract", "methodology", "hypothesis", "experiment"]):
        return "scientific"
    if any(kw in path_str for kw in ["regulatory", "legal", "compliance"]):
        return "regulatory"
    if any(kw in path_str for kw in ["scientific", "research", "paper"]):
        return "scientific"
    return "general"


_LOADERS = {
    ".pdf": _load_pdf,
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
    ".docx": _load_docx,
}


def load_document(
    path: str | Path,
    domain: Optional[str] = None,
) -> Document:
    """
    Load a single document from disk.

    Parameters
    ----------
    path : str or Path
        Path to the document file.
    domain : str, optional
        Override domain tag. If None, auto-detected.

    Returns
    -------
    Document
        Loaded document with text and metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise ValueError(
            f"Unsupported file format: {suffix}. "
            f"Supported: {list(_LOADERS.keys())}"
        )

    logger.info("Loading document: {}", path.name)
    text = loader(path)
    # Basic cleaning
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse excessive newlines
    text = text.strip()

    if not text:
        logger.warning("Empty document after extraction: {}", path)

    detected_domain = domain or _detect_domain(text, path)

    return Document(
        text=text,
        source=str(path),
        domain=detected_domain,
        metadata={
            "filename": path.name,
            "format": suffix,
            "char_count": len(text),
            "approx_tokens": len(text.split()),
        },
    )


def load_directory(
    directory: str | Path,
    domain: Optional[str] = None,
    recursive: bool = True,
) -> list[Document]:
    """
    Load all supported documents from a directory.

    Parameters
    ----------
    directory : str or Path
        Path to the directory.
    domain : str, optional
        Override domain tag for all documents.
    recursive : bool
        If True, search subdirectories recursively.

    Returns
    -------
    list[Document]
        List of loaded documents.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    documents = []
    pattern = "**/*" if recursive else "*"
    for path in sorted(directory.glob(pattern)):
        if path.is_file() and path.suffix.lower() in _LOADERS:
            try:
                doc = load_document(path, domain=domain)
                if doc.text:
                    documents.append(doc)
            except Exception as e:
                logger.error("Failed to load {}: {}", path, e)

    logger.info("Loaded {} documents from {}", len(documents), directory)
    return documents
