"""Moteur RAG : recherche FAISS + génération avec Llama (API compatible OpenAI)."""
import json
import os
from pathlib import Path

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path("index")
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 4

# Par défaut : Llama en local via Ollama. Pour utiliser une API (ex. Groq),
# changez ces variables d'environnement, sans toucher au code.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")

SYSTEM_PROMPT = (
    "Tu es un assistant spécialisé dans la commande publique (marchés publics) "
    "au Sénégal, destiné à aider les PME. "
    "Réponds uniquement à partir des extraits fournis. "
    "Si la réponse ne s'y trouve pas, dis-le clairement au lieu d'inventer. "
    "Cite tes sources sous la forme [nom_du_fichier, p. X]. "
    "Réponds en français, de manière claire et structurée. "
    "Rappelle si nécessaire que l'information est indicative et ne remplace "
    "pas un avis juridique."
)


class MarchesPublicsRAG:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL)
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))

    def retrieve(self, question, k=TOP_K):
        q = self.model.encode([f"query: {question}"], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [
            {**self.chunks[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]

    def answer(self, question):
        hits = self.retrieve(question)
        context = "\n\n".join(
            f"[{h['source']}, p. {h['page']}]\n{h['text']}" for h in hits
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Extraits :\n{context}\n\nQuestion : {question}"},
        ]
        response = requests.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            json={"model": LLM_MODEL, "messages": messages, "temperature": 0.1},
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"], hits


if __name__ == "__main__":
    rag = MarchesPublicsRAG()
    while True:
        q = input("\nQuestion (vide pour quitter) : ").strip()
        if not q:
            break
        reponse, sources = rag.answer(q)
        print("\n" + reponse)
        print("\nSources :", ", ".join(f"{s['source']} p.{s['page']}" for s in sources))
