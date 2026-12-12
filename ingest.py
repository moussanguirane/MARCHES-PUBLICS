"""Indexation : PDF -> texte -> morceaux -> embeddings -> index FAISS."""
import json
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
INDEX_DIR = Path("index")
EMBED_MODEL = "intfloat/multilingual-e5-small"  # multilingue, bon en français
CHUNK_SIZE = 800     # caractères par morceau
CHUNK_OVERLAP = 150  # chevauchement entre morceaux


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Découpe un texte en morceaux qui se chevauchent légèrement."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def main():
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("Aucun PDF trouvé dans le dossier data/")

    records = []
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        count = 0
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk in split_text(text):
                if len(chunk) >= 50:
                    records.append({"source": pdf.name, "page": page_num, "text": chunk})
                    count += 1
        print(f"{pdf.name} : {len(reader.pages)} pages, {count} morceaux")

    print(f"Total : {len(records)} morceaux. Calcul des embeddings...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        [f"passage: {r['text']}" for r in records],
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])  # similarité cosinus
    index.add(np.asarray(embeddings, dtype="float32"))

    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )
    print("Index créé dans le dossier index/")


if __name__ == "__main__":
    main()
