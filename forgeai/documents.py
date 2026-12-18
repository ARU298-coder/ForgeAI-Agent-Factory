from pathlib import Path
from pypdf import PdfReader
import pandas as pd


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


def extract_pdf(path):
    reader = PdfReader(path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text.strip(),
                "page": page_number
            })

    return pages


def extract_text_file(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")

    return [{
        "text": text,
        "page": None
    }]


def extract_csv(path):
    df = pd.read_csv(path)

    # Convert each row into searchable natural-language-like text.
    rows = []

    for index, row in df.iterrows():
        values = []

        for column, value in row.items():
            if pd.notna(value):
                values.append(f"{column}: {value}")

        rows.append({
            "text": " | ".join(values),
            "page": None,
            "row": index + 1
        })

    return rows


def load_document(path):
    path = Path(path)

    extension = path.suffix.lower()

    if extension == ".pdf":
        parts = extract_pdf(path)

    elif extension in {".txt", ".md"}:
        parts = extract_text_file(path)

    elif extension == ".csv":
        parts = extract_csv(path)

    else:
        raise ValueError(
            f"Unsupported document type: {extension}"
        )

    for part in parts:
        part["source"] = path.name

    return parts


def load_documents(paths):
    documents = []

    for path in paths:
        try:
            documents.extend(load_document(path))
        except Exception as error:
            print(f"Warning: could not load {path}: {error}")

    if not documents:
        raise ValueError(
            "No readable content was found in the uploaded documents."
        )

    return documents


def chunk_text(text, chunk_size=900, overlap=150):
    """
    Character-based chunking with overlap.

    We attempt to end chunks near whitespace so words aren't
    unnecessarily cut in half.
    """

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:
            boundary = text.rfind(" ", start, end)

            if boundary > start + int(chunk_size * 0.6):
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        new_start = max(0, end - overlap)

        # Safety against an infinite loop.
        if new_start <= start:
            new_start = end

        start = new_start

    return chunks


def build_chunks(
    documents,
    chunk_size=900,
    overlap=150
):
    chunks = []

    chunk_id = 0

    for document in documents:

        document_chunks = chunk_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for text in document_chunks:

            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "source": document["source"],
                "page": document.get("page"),
                "row": document.get("row")
            })

            chunk_id += 1

    if not chunks:
        raise ValueError("Document chunking produced no content.")

    return chunks


def document_summary(documents):
    """
    Creates a compact representation for the factory's
    requirements and groundability stages.
    """

    summaries = []

    for document in documents:

        location = ""

        if document.get("page"):
            location = f"Page {document['page']}"

        elif document.get("row"):
            location = f"Row {document['row']}"

        summaries.append(
            f"""
SOURCE: {document['source']}
LOCATION: {location or 'N/A'}
CONTENT:
{document['text'][:2500]}
"""
        )

    return "\n\n".join(summaries)