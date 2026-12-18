"""Indexation : PDF -> texte -> morceaux par article -> embeddings -> index FAISS."""
import json
import re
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

# Une ligne qui ne contient que « Article premier » ou « Art. 44 » est un titre d'article
ARTICLE_RE = re.compile(r"^\s*(?:(Article\s+premier)|Art\.?\s*(\d+))\s*\.?\s*$", re.IGNORECASE)
# Les titres de section (Titre, Chapitre, Section...) précèdent l'article qu'ils annoncent
HEADING_RE = re.compile(r"^\s*(TITRE|Chapitre|Section|Sous-section)\b")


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


def article_number(line):
    """Renvoie le numéro d'article si la ligne est un titre d'article, sinon None."""
    m = ARTICLE_RE.match(line)
    if not m:
        return None
    return "1" if m.group(1) else m.group(2)


def split_trailing_headings(lines, start=0):
    """Sépare les titres de section qui terminent une liste de lignes (ils annoncent l'article suivant).
    `start` : les lignes avant cet indice appartiennent déjà à l'article en cours, on ne les touche pas."""
    for i in range(max(start, len(lines) - 4), len(lines)):
        if HEADING_RE.match(lines[i]):
            return lines[:i], lines[i:]
    return lines, []


def extract_records(pdf_path):
    """Lit un PDF et renvoie des morceaux étiquetés avec leur article et leur page."""
    reader = PdfReader(str(pdf_path))
    records, current = [], None  # current = article en cours (peut s'étendre sur plusieurs pages)
    carried = 0                  # nombre de lignes de titres déjà rattachées à l'article en cours

    def flush(lines, page):
        for chunk in split_text(" ".join(lines)):
            if len(chunk) >= 30:
                records.append({"source": pdf_path.name, "page": page,
                                "article": current, "text": chunk})

    for page_num, page in enumerate(reader.pages, start=1):
        lines, carried = [], 0
        for line in (page.extract_text() or "").splitlines():
            number = article_number(line)
            if number:                    # nouveau titre d'article : on ferme le précédent
                body, headings = split_trailing_headings(lines, carried)
                flush(body, page_num)
                lines, current = headings, number   # les titres de section passent à l'article suivant
                carried = len(headings)
            else:
                lines.append(line)
        flush(lines, page_num)
    return records, len(reader.pages)


def passage_for_embedding(record):
    label = f"Art. {record['article']}. " if record["article"] else ""
    return f"passage: {label}{record['text']}"


def main():
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("Aucun PDF trouvé dans le dossier data/")

    records = []
    for pdf in pdfs:
        recs, n_pages = extract_records(pdf)
        records.extend(recs)
        with_article = sum(1 for r in recs if r["article"])
        print(f"{pdf.name} : {n_pages} pages, {len(recs)} morceaux "
              f"({with_article} rattachés à un article)")

    print(f"Total : {len(records)} morceaux. Calcul des embeddings...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        [passage_for_embedding(r) for r in records],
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
