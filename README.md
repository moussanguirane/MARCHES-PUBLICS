# Assistant Marchés Publics Sénégal (RAG avec FAISS + Llama)

Un assistant qui répond en français aux questions des PME sur la commande
publique au Sénégal, **en citant l'article du texte officiel** sur lequel
s'appuie la réponse.

Projet réalisé pour le **Bootcamp AI for All** (IndabaX Sénégal 2026).

**Auteur :** Serigne Moussa Sy Nguirane, Data Analyst & Analytics Engineer, Dakar.

## Démo

Question sur le délai de dépôt des offres :

![Démo 1](docs/demo1.jpg)

Question sur la garantie de soumission :

![Démo 2](docs/demo2.jpg)

Les réponses sont conçues pour rester concises (60 mots maximum). Un bouton
« Afficher les sources » permet de consulter les articles, pages et extraits
officiels uniquement lorsque l'utilisateur le souhaite.

## Problème

Répondre à un appel d'offres demande de comprendre un code des marchés publics
long et technique. Les PME perdent du temps à chercher les bonnes règles
(délais, garanties, pièces à fournir, recours) dans un texte de plus de
150 articles.

## Solution

Un système RAG (Retrieval-Augmented Generation) :
1. le texte officiel est découpé en morceaux et indexé avec **FAISS** ;
2. à chaque question, les passages les plus proches sont retrouvés ;
3. un modèle **Llama** répond à partir du texte local et cite l'article ;
4. si le texte local ne suffit pas, **Tavily** cherche des extraits sur des sites
   officiels autorisés, puis la réponse cite les liens web consultés.

## Architecture

```
PDF officiel -> extraction (pypdf) -> découpage en morceaux
             -> embeddings (multilingual-e5-small) -> index FAISS

Question -> embedding -> recherche FAISS (top 4) -> prompt + extraits
         -> Llama (Ollama en local ou API)
         -> si insuffisant : Tavily (ARCOP, domaines gouv.sn et portail officiel)
         -> Llama -> réponse avec sources locales et/ou liens web
```

| Brique | Outil | Rôle |
|---|---|---|
| Recherche vectorielle | **FAISS** (Meta) | retrouver les passages pertinents |
| Génération | **Llama 3.2 3B** (Meta) via Ollama | rédiger la réponse |
| Embeddings | multilingual-e5-small | représenter le texte en vecteurs |
| Interface | Streamlit | chat avec sources |

## Document utilisé

- Code des marchés publics du Sénégal, décret n° 2022-2295 du 28 décembre 2022.
- Il s'agit d'une **copie de travail** qui contient quelques erreurs de
  transcription (mots anglais mélangés au français, un passage répété).
  À remplacer par l'exemplaire officiel (Journal officiel, site de l'ARCOP)
  pour un usage réel.
- Le PDF n'est pas inclus dans ce dépôt : placez-le dans le dossier `data/`.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer le projet

1. Installer [Ollama](https://ollama.com) puis télécharger le modèle :
   `ollama pull llama3.2:3b`
2. Placer le PDF dans `data/`
3. Construire l'index : `python ingest.py`
4. Pour un endpoint de modèle qui nécessite une authentification, configurer
   `LLM_API_KEY` dans l'environnement (la clé n'est pas stockée dans le dépôt) :
   ```powershell
   $env:LLM_API_KEY = "<votre clé fournisseur>"
   ```
5. (Facultatif) Configurer `MODEL_API_KEY` pour dicter une question ou joindre
   une image/un PDF via Meta Model API :
   ```powershell
   $env:MODEL_API_KEY = "<votre clé Meta Model API>"
   ```
6. (Facultatif) Configurer une clé Tavily pour activer la recherche web de secours :
   ```powershell
   $env:TAVILY_API_KEY = "<votre clé Tavily>"
   ```
7. Lancer l'interface : `streamlit run app.py`

La recherche web est appelée uniquement si le modèle estime que le document local
ne répond pas à la question. Elle est restreinte à `arcop.sn`, `gouv.sn` et
`achatspublics.sn`. Les extraits sont utilisés pour la réponse courante et ne
sont pas enregistrés dans l'index. Ne placez pas la clé Tavily dans le dépôt.

Les questions audio sont transcrites par Muse Voice Transcribe. Les images et PDF
sont analysés par Muse Spark pour en extraire du contexte factuel, puis la réponse
juridique est générée à partir du Code et cite ses sources. Ces fichiers sont
transmis à Meta Model API uniquement lorsque l'utilisateur les envoie ; ils ne
sont pas conservés dans l'historique de l'application. Configurez `MODEL_API_KEY`
sans la committer.

Test en ligne de commande : `python rag.py`

### Utiliser une API plutôt qu'Ollama (ex. Groq)

```bash
export LLM_BASE_URL="https://api.groq.com/openai/v1"
export LLM_MODEL="<nom d'un modèle Llama listé par le fournisseur>"
export LLM_API_KEY="<votre clé>"
```

## Évaluation

Petit jeu de questions dont la réponse est connue dans le texte.
Le test a été fait à la main, sans mesure automatique.

| # | Question | Réponse attendue | Résultat |
|---|---|---|---|
| 1 | Délai minimal de dépôt des offres pour un appel d'offres ouvert national ? | 30 jours calendaires (art. 64) | Correct, article 64 cité |
| 2 | Montant de la garantie de soumission ? | Entre 1 % et 3 % de la valeur estimée (art. 114) | Correct, article 114 cité |
| 3 | Plafond de l'avance forfaitaire de démarrage ? | 20 % (art. 97) | À compléter |
| 4 | Délai de paiement du titulaire ? | 45 jours (art. 107) | À compléter |
| 5 | Délai du recours gracieux ? | 5 jours francs et ouvrés (art. 89) | À compléter |
| 6 | Question hors document (ex. taux de TVA) | Doit indiquer que l'information ne figure pas dans le texte | À compléter |

## Limites

- Information indicative : ne remplace pas un avis juridique.
- Tourne en local sur CPU, sans GPU : la réponse met plusieurs dizaines de
  secondes à s'afficher. Une API ou un GPU réduirait fortement ce délai.
- Un petit modèle (3B) peut parfois mal reformuler ou se tromper : toujours
  vérifier les sources affichées.
- Un seul document indexé, dont la copie n'est pas l'exemplaire officiel.
- Évaluation manuelle sur peu de questions, pas de mesure chiffrée.

## Améliorations prévues

- Jeu de test plus large avec une mesure automatique de la qualité
- Filtre de sécurité des entrées/sorties avec Llama Guard (Purple Llama)
- Ajout d'autres textes (arrêtés, manuels de procédures de l'ARCOP)
- Streaming de la réponse mot par mot pour une meilleure fluidité
- Interface web séparée (API FastAPI + front)
- Questions en wolof via les modèles Seamless
