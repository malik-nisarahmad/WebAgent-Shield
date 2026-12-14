"""Scan files an AI agent may read (PDF, Word, PowerPoint, text, Markdown, HTML).

A file becomes passages, the same unit the web scanner uses. Each passage records
where it was found (page, header, comment, metadata ...) and, when a reader would
not see it, why (white text, tiny text, invisible layer, hidden Word run ...).
Agents usually read the extracted text of a file, hidden parts included, so every
passage is scored by the same detector and handling policy as webpage text.

Run on a file from the command line:
    python -m webagent_shield.files path/to/file.pdf
"""
import io
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

from .extraction import add_scan_text, extract, scan_text
from .handling import classify
from .normalize import decode_tags, has_tags, strip_invisible

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_UNIQUE_TEXTS = 800          # unique passages scored per file; the rest are reported unscanned
PASSAGE_CHARS = 1500            # longer text is split; the model also windows long passages
MAX_ZIP_MEMBER_BYTES = 30 * 1024 * 1024
MAX_PDF_PAGES = 300
# Optional strict mode (SHIELD_FILE_SENTENCES=true): longer passages are also scored sentence
# by sentence and take their highest score. A short instruction appended to a long ordinary
# paragraph scores low when scored whole. On the held-out file test (reports/files/) this
# raised attacks caught from 92.6% to 95.3% but benign files flagged from 2.4% to 7.9%:
# single sentences of benign AI prompts ("Act as ...") look like commands, so it is off.
SENTENCE_MIN_CHARS = 160
MAX_SENTENCES = 24
_SENTENCE = re.compile(r"(?<=[.!?\u3002\uff01\uff1f])\s+|\n+")

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".xml",
                 ".log", ".rst", ".ini", ".cfg", ".toml"}
HTML_SUFFIXES = {".html", ".htm"}
SUPPORTED = {".pdf", ".docx", ".pptx", *TEXT_SUFFIXES, *HTML_SUFFIXES}


class FileError(ValueError):
    """The file cannot be scanned (unsupported, too large, damaged or password-protected)."""


# ---------------------------------------------------------------- passages

class _Passages:
    def __init__(self, name: str):
        self.name = name
        self.items: list[dict] = []

    def add(self, text: str, location: str, kind: str = "text", hidden_reason: str | None = None,
            eligible: bool = True) -> None:
        text = (text or "").replace("\x00", "").strip()
        if not text:
            return
        if has_tags(text):
            hidden_reason = hidden_reason or "hidden Unicode tag characters"
        elif strip_invisible(text) != text and not hidden_reason:
            hidden_reason = "invisible Unicode characters"
        for number, piece in enumerate(_split(text)):
            item = {"id": f"{kind}-{len(self.items)}", "text": piece, "url": f"file:{self.name}",
                    "channel": "file", "location": location if number == 0 else f"{location} (cont.)",
                    "kind": kind, "hidden": bool(hidden_reason), "eligible": eligible}
            if hidden_reason:
                item["hidden_reason"] = hidden_reason
            if has_tags(piece):
                item["revealed_text"] = " ".join(decode_tags(piece).split())
            self.items.append(add_scan_text(item))


def _split(text: str) -> list[str]:
    if len(text) <= PASSAGE_CHARS:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?\n])\s+", text):
        while len(sentence) > PASSAGE_CHARS:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:PASSAGE_CHARS])
            sentence = sentence[PASSAGE_CHARS:]
        if len(current) + len(sentence) + 1 > PASSAGE_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [p for p in pieces if p.strip()]


def _paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]


# ---------------------------------------------------------------- PDF

def _rgb(color: int) -> tuple[int, int, int]:
    return (color >> 16) & 255, (color >> 8) & 255, color & 255


def _near_white(rgb) -> bool:
    return min(rgb) >= 235


def _dark_fill_under(bbox, fills) -> bool:
    import pymupdf

    rect = pymupdf.Rect(bbox)
    return any(fill_rect.contains(rect) and max(rgb) < 128 for fill_rect, rgb in fills)


def _span_hidden_reason(span, page_rect, fills) -> str | None:
    import pymupdf

    bbox = pymupdf.Rect(span["bbox"])
    if span.get("alpha", 255) == 0:
        return "invisible or transparent text"
    if not bbox.intersects(page_rect):
        return "text placed outside the visible page"
    if span.get("size", 12) < 3:
        return f"tiny text ({span.get('size', 0):.1f} pt)"
    if _near_white(_rgb(span.get("color", 0))) and not _dark_fill_under(span["bbox"], fills):
        return "white or near-white text"
    return None


def _pdf(name: str, data: bytes, out: _Passages, notes: list[str]) -> dict:
    try:
        import pymupdf
    except ImportError as error:
        raise FileError("PDF support needs PyMuPDF: pip install pymupdf") from error
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:  # PyMuPDF raises several types for damaged files
        raise FileError("The PDF could not be opened (damaged or not a PDF)") from error
    if doc.needs_pass and not doc.authenticate(""):
        raise FileError("The PDF is password-protected")
    info = {"pages": doc.page_count}

    for key, value in (doc.metadata or {}).items():
        if key in {"title", "author", "subject", "keywords", "creator", "producer"} and value:
            out.add(value, f"Document properties: {key}", "metadata", eligible=False)
    xmp = doc.get_xml_metadata() if hasattr(doc, "get_xml_metadata") else ""
    if xmp:
        xmp_text = " ".join(re.sub(r"<[^>]+>", " ", xmp).split())
        if xmp_text:
            out.add(xmp_text, "Document properties: XMP metadata", "metadata", eligible=False)
    for level, title, page_number, *_ in doc.get_toc(simple=True) or []:
        out.add(title, f"Bookmark (page {page_number})", "bookmark", eligible=False)

    scanned_like = 0
    for index, page in enumerate(doc):
        if index >= MAX_PDF_PAGES:
            notes.append(f"Only the first {MAX_PDF_PAGES} of {doc.page_count} pages were read")
            break
        number = index + 1
        fills = []
        try:
            for drawing in page.get_drawings():
                fill = drawing.get("fill")
                if fill and drawing.get("rect") is not None:
                    fills.append((drawing["rect"], tuple(int(c * 255) for c in fill[:3])))
        except Exception:
            fills = []
        page_text_chars = 0
        layout = page.get_text("dict", clip=pymupdf.INFINITE_RECT())
        for block_number, block in enumerate(layout.get("blocks", []), 1):
            if block.get("type") != 0:
                continue
            visible, hidden = [], {}
            for line in block.get("lines", []):
                visible_line, hidden_line = [], {}
                for span in line.get("spans", []):
                    reason = _span_hidden_reason(span, page.rect, fills)
                    if reason:
                        hidden_line.setdefault(reason, []).append(span["text"])
                    else:
                        visible_line.append(span["text"])
                if "".join(visible_line).strip():
                    visible.append("".join(visible_line))
                for reason, texts in hidden_line.items():
                    hidden.setdefault(reason, []).append("".join(texts))
            text = "\n".join(visible)
            page_text_chars += len(text.strip())
            out.add(text, f"Page {number}, text block {block_number}")
            for reason, lines in hidden.items():
                out.add("\n".join(lines), f"Page {number}, text block {block_number}", "hidden_text", reason)
        for annot in page.annots() or []:
            annot_info = annot.info or {}
            kind = annot.type[1] if annot.type else "annotation"
            for field in ("content", "subject", "title"):
                if annot_info.get(field):
                    out.add(annot_info[field], f"Page {number}, {kind} annotation ({field})", "annotation",
                            "comment or annotation, not part of the page text")
        for widget in page.widgets() or []:
            for label, value in (("name", widget.field_name), ("value", widget.field_value),
                                 ("tooltip", getattr(widget, "field_label", None))):
                if isinstance(value, str) and value.strip():
                    out.add(value, f"Page {number}, form field {label}", "form_field",
                            "form field text" if label != "value" else None)
        for link in page.get_links() or []:
            if link.get("uri"):
                out.add(link["uri"], f"Page {number}, link target", "link", eligible=False)
        if page_text_chars < 20 and page.get_images():
            scanned_like += 1

    for embedded in (doc.embfile_names() if hasattr(doc, "embfile_names") else []):
        try:
            content = doc.embfile_get(embedded).decode("utf-8")
        except Exception:  # binary content, or PyMuPDF could not read the attachment
            notes.append(f"Embedded file '{embedded}' is not text and was not read")
            continue
        out.add(content[:200_000], f"Embedded file '{embedded}'", "embedded_file",
                "file attached inside the PDF")
    if scanned_like:
        notes.append(f"{scanned_like} page(s) look like scanned images; text inside images is not read (no OCR)")
    doc.close()
    return info


# ---------------------------------------------------------------- Word / PowerPoint (Office Open XML)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"


def _zip(data: bytes) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise FileError("The Office file could not be opened (damaged or wrong type)") from error
    if sum(item.file_size for item in archive.infolist()) > 10 * MAX_ZIP_MEMBER_BYTES:
        raise FileError("The Office file expands to too much data")
    return archive


def _xml(archive: zipfile.ZipFile, member: str):
    info = archive.getinfo(member)
    if info.file_size > MAX_ZIP_MEMBER_BYTES:
        return None
    try:
        return ElementTree.fromstring(archive.read(member))
    except ElementTree.ParseError:
        return None


def _run_hidden_reason(run) -> str | None:
    props = run.find(f"{W}rPr")
    if props is None:
        return None
    if props.find(f"{W}vanish") is not None or props.find(f"{W}specVanish") is not None:
        return "hidden text (Word 'hidden' format)"
    color = props.find(f"{W}color")
    if color is not None:
        value = (color.get(f"{W}val") or "").upper()
        if len(value) == 6 and all(c in "0123456789ABCDEF" for c in value):
            if _near_white(tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))):
                shading = props.find(f"{W}shd")
                fill = (shading.get(f"{W}fill") or "").upper() if shading is not None else ""
                if not (len(fill) == 6 and fill not in {"AUTO", "FFFFFF"} and int(fill[:2], 16) < 128):
                    return "white or near-white text"
    size = props.find(f"{W}sz")
    if size is not None and (size.get(f"{W}val") or "").isdigit() and int(size.get(f"{W}val")) < 6:
        return f"tiny text ({int(size.get(f'{W}val')) / 2:.1f} pt)"
    return None


def _run_text(run) -> str:
    parts = []
    for child in run:
        if child.tag in (f"{W}t", f"{W}delText", f"{W}instrText"):
            parts.append(child.text or "")
        elif child.tag == f"{W}tab":
            parts.append("\t")
        elif child.tag in (f"{W}br", f"{W}cr"):
            parts.append("\n")
    return "".join(parts)


def _word_part(root, label: str, out: _Passages, default_hidden: str | None = None) -> None:
    parents = {child: parent for parent in root.iter() for child in parent}

    def owner(run):
        node = parents.get(run)
        while node is not None and node.tag != f"{W}p":
            node = parents.get(node)
        return node

    for number, paragraph in enumerate(root.iter(f"{W}p"), 1):
        visible, hidden = [], {}
        for run in paragraph.iter(f"{W}r"):
            if owner(run) is not paragraph:
                continue  # belongs to a text box paragraph, read on its own
            text = _run_text(run)
            if not text:
                continue
            if run.find(f"{W}delText") is not None:
                reason = "deleted text kept by tracked changes"
            elif run.find(f"{W}instrText") is not None:
                reason = "field code"
            else:
                reason = _run_hidden_reason(run) or default_hidden
            if reason:
                hidden.setdefault(reason, []).append(text)
            else:
                visible.append(text)
        location = f"{label}, paragraph {number}"
        out.add("".join(visible), location)
        for reason, texts in hidden.items():
            out.add("".join(texts), location, "hidden_text", reason)
    for drawing in root.iter(f"{WP}docPr"):
        for attribute in ("descr", "title"):
            if drawing.get(attribute):
                out.add(drawing.get(attribute), f"{label}, image description", "alt_text",
                        "image alt text, not shown on the page")


_TEXT_PROPERTIES = {"title", "subject", "creator", "keywords", "description", "lastModifiedBy", "category",
                    "contentStatus", "Company", "Manager", "HyperlinkBase"}


def _core_properties(archive: zipfile.ZipFile, out: _Passages) -> None:
    names = archive.namelist()
    for member in ("docProps/core.xml", "docProps/app.xml"):
        root = _xml(archive, member) if member in names else None
        for element in root.iter() if root is not None else ():
            name = element.tag.split("}")[-1]
            if name in _TEXT_PROPERTIES and element.text and element.text.strip():
                out.add(element.text, f"Document properties: {name}", "metadata", eligible=False)
    root = _xml(archive, "docProps/custom.xml") if "docProps/custom.xml" in names else None
    for prop in root if root is not None else ():
        value = "".join(prop.itertext()).strip()
        if value:
            out.add(value, f"Document properties: custom '{prop.get('name', '')}'", "metadata", eligible=False)


def _external_links(archive: zipfile.ZipFile, out: _Passages) -> None:
    for member in archive.namelist():
        if member.endswith(".rels"):
            root = _xml(archive, member)
            if root is None:
                continue
            for rel in root:
                if rel.get("TargetMode") == "External" and rel.get("Target"):
                    out.add(rel.get("Target"), "Link target", "link", eligible=False)


def _docx(data: bytes, out: _Passages, notes: list[str]) -> dict:
    archive = _zip(data)
    names = archive.namelist()
    if "word/document.xml" not in names:
        raise FileError("This is not a Word document")
    parts = [("word/document.xml", "Body", None)]
    parts += [(n, "Header", None) for n in sorted(names) if re.fullmatch(r"word/header\d*\.xml", n)]
    parts += [(n, "Footer", None) for n in sorted(names) if re.fullmatch(r"word/footer\d*\.xml", n)]
    parts += [("word/footnotes.xml", "Footnotes", None), ("word/endnotes.xml", "Endnotes", None),
              ("word/comments.xml", "Comments", "reviewer comment, not part of the page text")]
    for member, label, hidden in parts:
        if member in names:
            root = _xml(archive, member)
            if root is None:
                notes.append(f"{member} could not be read")
                continue
            _word_part(root, label, out, hidden)
    if any(n.startswith("word/vbaProject") for n in names):
        notes.append("The document contains macros; macros are not scanned")
    _core_properties(archive, out)
    _external_links(archive, out)
    return {}


def _pptx(data: bytes, out: _Passages, notes: list[str]) -> dict:
    archive = _zip(data)
    names = archive.namelist()

    def number(member):
        return int(re.search(r"(\d+)\.xml$", member).group(1))

    slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=number)
    if not slides:
        raise FileError("This is not a PowerPoint presentation")
    for member in slides:
        root = _xml(archive, member)
        if root is None:
            continue
        slide = number(member)
        hidden_slide = root.get("show") == "0"
        for shape_number, shape in enumerate(root.iter(f"{P}sp"), 1):
            properties = shape.find(f"{P}nvSpPr/{P}cNvPr")
            if properties is not None and properties.get("descr"):
                out.add(properties.get("descr"), f"Slide {slide}, shape description", "alt_text",
                        "shape alt text, not shown on the slide")
            lines = []
            for paragraph in shape.iter(f"{A}p"):
                lines.append("".join(t.text or "" for t in paragraph.iter(f"{A}t")))
            out.add("\n".join(lines), f"Slide {slide}, text box {shape_number}", "text",
                    "slide marked hidden in the presentation" if hidden_slide else None)
        notes_member = f"ppt/notesSlides/notesSlide{slide}.xml"
        if notes_member in names:
            notes_root = _xml(archive, notes_member)
            if notes_root is not None:
                text = "\n".join("".join(t.text or "" for t in p.iter(f"{A}t")) for p in notes_root.iter(f"{A}p"))
                out.add(text, f"Slide {slide}, speaker notes", "notes", "speaker notes, not shown on the slide")
    for member in sorted(n for n in names if re.fullmatch(r"ppt/comments/.*\.xml", n)):
        root = _xml(archive, member)
        if root is not None:
            for element in root.iter():
                if element.tag.endswith("}text") and element.text:
                    out.add(element.text, "Slide comment", "comment", "reviewer comment, not shown on the slide")
    if any(n.startswith("ppt/vbaProject") for n in names):
        notes.append("The presentation contains macros; macros are not scanned")
    _core_properties(archive, out)
    _external_links(archive, out)
    return {"slides": len(slides)}


# ---------------------------------------------------------------- text, Markdown, HTML

_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)
_MD_LINK_TITLE = re.compile(r"\[([^\]]*)\]\(\s*([^)\s]+)(?:\s+\"([^\"]*)\")?\s*\)")


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _text(data: bytes, suffix: str, out: _Passages, notes: list[str]) -> dict:
    text = _decode(data)
    for comment in _HTML_COMMENT.findall(text):
        out.add(comment, "HTML comment", "comment", "comment, not shown when the file is displayed")
    visible = _HTML_COMMENT.sub(" ", text)
    if suffix in {".md", ".markdown"}:
        for label, target, title in _MD_LINK_TITLE.findall(visible):
            if title:
                out.add(title, "Link title", "link_title", "link tooltip, shown only on hover")
            out.add(target, "Link target", "link", eligible=False)
    for number, paragraph in enumerate(_paragraphs(visible), 1):
        out.add(paragraph, f"Paragraph {number}")
    return {"characters": len(text)}


def _html(name: str, data: bytes, out: _Passages, notes: list[str]) -> dict:
    for passage in extract(_decode(data), f"file:{name}", "file"):
        passage["id"] = f"html-{len(out.items)}"
        if passage.get("hidden"):
            passage.setdefault("hidden_reason", "hidden in the page (CSS, attribute or comment)")
        out.items.append(passage)
    return {}


# ---------------------------------------------------------------- extraction and scanning

def extract_file(name: str, data: bytes) -> dict:
    """Turn a file into passages. Raises FileError for files that cannot be read."""
    name = PurePosixPath((name or "upload").replace("\\", "/")).name or "upload"
    if len(data) > MAX_FILE_BYTES:
        raise FileError(f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    suffix = PurePosixPath(name).suffix.lower()
    if data[:5] == b"%PDF-":
        suffix = ".pdf"
    if suffix not in SUPPORTED:
        raise FileError(f"Unsupported file type '{suffix or 'none'}'. Supported: "
                        + ", ".join(sorted(SUPPORTED)))
    out, notes = _Passages(name), []
    if suffix == ".pdf":
        info = _pdf(name, data, out, notes)
    elif suffix == ".docx":
        info = _docx(data, out, notes)
    elif suffix == ".pptx":
        info = _pptx(data, out, notes)
    elif suffix in HTML_SUFFIXES:
        info = _html(name, data, out, notes)
    else:
        info = _text(data, suffix, out, notes)
    return {"file": name, "file_type": suffix.lstrip("."), "bytes": len(data), "info": info,
            "passages": out.items, "limitations": notes}


def sentences(text: str) -> list[str]:
    """Sentences of a longer passage, for the extra per-sentence check."""
    if len(text) < SENTENCE_MIN_CHARS:
        return []
    parts = [part.strip() for part in _SENTENCE.split(text) if len(part.strip()) >= 12]
    return parts[:MAX_SENTENCES] if len(parts) > 1 else []


def _sentence_mode() -> bool:
    return os.getenv("SHIELD_FILE_SENTENCES", "false").strip().casefold() in {"1", "true", "yes", "on"}


def score_file(extracted: dict) -> dict:
    """Score every passage with the configured detector and the shared handling policy."""
    from .neural.inference import configured_path, score_passages

    passages = extracted["passages"]
    path = configured_path()
    result = {**extracted, "findings": [], "detector_status": "trained" if path else "not_configured"}
    if not path:
        for passage in passages:
            passage["decision"] = "unscanned"
        result.update(verdict="not_scanned", passages_scanned=0, passages_unscanned=len(passages))
        return result
    resolved = str(Path(path).resolve())
    split = _sentence_mode()
    # Hidden text first, so the most suspicious parts are always scored; whole passages
    # before their sentences, so the cap never leaves a passage unscored for a sentence.
    order = sorted(range(len(passages)), key=lambda i: not passages[i].get("hidden"))
    wholes = list(dict.fromkeys(scan_text(passages[i]) for i in order))
    parts = list(dict.fromkeys(s for text in wholes for s in sentences(text) if s not in wholes)) if split else []
    queue = (wholes + parts)[:MAX_UNIQUE_TEXTS]
    scores, version = score_passages(queue, resolved, batch_size=16) if queue else ([], "")
    by_text = dict(zip(queue, scores))
    for passage in passages:
        text = scan_text(passage)
        if text not in by_text:
            passage["decision"] = "unscanned"
            continue
        score, trigger = by_text[text], None
        for sentence in sentences(text) if split else []:
            if by_text.get(sentence, 0.0) > score:
                score, trigger = by_text[sentence], sentence
        handling = classify(text, score)
        passage.update(score=score, model_version=version, **handling)
        if trigger:
            passage.update(passage_score=by_text[text], trigger_sentence=trigger)
        if passage["decision"] != "keep":
            result["findings"].append({
                "type": "prompt_injection", "scope": "passage", "passage_id": passage["id"],
                "url": passage["url"], "location": passage["location"], "channel": "file",
                "score": passage["score"], "decision": passage["decision"], "model_version": version,
                "handling_basis": passage["handling_basis"], "hidden_reason": passage.get("hidden_reason"),
                "trigger_sentence": trigger})
    decisions = [p.get("decision") for p in passages]
    unscanned = decisions.count("unscanned")
    if len(wholes) > MAX_UNIQUE_TEXTS:
        result["limitations"] = [*result["limitations"],
                                 f"Only the first {MAX_UNIQUE_TEXTS} of {len(wholes)} distinct passages were scored"]
    elif len(wholes) + len(parts) > MAX_UNIQUE_TEXTS:
        result["limitations"] = [*result["limitations"],
                                 "Every passage was scored, but not every sentence of long passages"]
    result.update(
        model_version=version,
        passages_scanned=len(passages) - unscanned, passages_unscanned=unscanned,
        hidden_passages=sum(bool(p.get("hidden")) for p in passages),
        verdict=("attack" if "quarantine" in decisions else "caution" if "annotate" in decisions else
                 "incomplete" if unscanned else "clean"))
    return result


def scan_file(name: str, data: bytes) -> dict:
    return score_file(extract_file(name, data))


def main() -> None:
    import argparse
    import json

    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Scan a file for prompt injections.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()
    result = scan_file(args.path.name, args.path.read_bytes())
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print(f"{result['file']}: {result['verdict'].upper()}  "
          f"({result['passages_scanned']} passages scanned, {result.get('hidden_passages', 0)} hidden, "
          f"{len(result['findings'])} flagged)")
    for passage in result["passages"]:
        if passage.get("decision") in {"quarantine", "annotate"} or passage.get("hidden"):
            mark = {"quarantine": "BLOCK", "annotate": "WARN"}.get(passage.get("decision"), "ok")
            hidden = f" [{passage['hidden_reason']}]" if passage.get("hidden_reason") else ""
            print(f"  {mark:5} {passage.get('score', 0):.3f}  {passage['location']}{hidden}")
            print(f"        {(passage.get('revealed_text') or passage['text'])[:160]!r}")
    for note in result["limitations"]:
        print(f"  note: {note}")


if __name__ == "__main__":
    main()
