"""Interface Streamlit de l'assistant Marchés Publics Sénégal."""
import html

import requests
import streamlit as st

from rag import MarchesPublicsRAG

st.set_page_config(
    layout="wide",
    page_title="Assistant Marchés Publics Sénégal",
    page_icon="⚖️",
)

st.markdown(
    """
    <style>
    :root {
        --legal-green: #006B3F;
        --legal-amber: #D97706;
        --legal-border: #E2E8F0;
        --legal-sidebar: #F8FAFC;
    }

    main {
        background: #FFFFFF;
    }

    section[aria-label="sidebar"] {
        background: var(--legal-sidebar);
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    .st-key-sidebar-shell {
        min-height: 100vh;
        padding: 1.25rem 1rem;
        background: var(--legal-sidebar);
    }

    .st-key-page-header {
        padding: 0.5rem 0 1rem;
        border-bottom: 1px solid var(--legal-border);
        margin-bottom: 1.25rem;
    }

    [class*="st-key-message-card-"] {
        border: 1px solid var(--legal-border);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        background: #FFFFFF;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    }

    [class*="st-key-source-card-"] {
        height: 100%;
        border: 1px solid var(--legal-border);
        border-radius: 12px;
        padding: 1rem;
        background: #FFFFFF;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    [class*="st-key-suggestion-"] button {
        min-height: 3.25rem;
        border: 1px solid #B7D7C8;
        border-radius: 10px;
        color: var(--legal-green);
        background: #F4FAF6;
        text-align: left;
        white-space: normal;
    }

    [class*="st-key-suggestion-"] button:hover {
        border-color: var(--legal-green);
        background: #EAF4EE;
        color: var(--legal-green);
    }

    .st-key-clear-history button {
        border-color: var(--legal-border);
        color: #475569;
    }

    .decree-badge,
    .article-badge,
    .web-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.01em;
    }

    .decree-badge,
    .web-badge {
        color: #FFFFFF;
        background: var(--legal-green);
    }

    .article-badge {
        color: #9A4D00;
        background: #FFF7ED;
        border: 1px solid var(--legal-amber);
    }

    .legal-note {
        padding: 0.75rem;
        border-left: 3px solid var(--legal-amber);
        border-radius: 6px;
        background: #FFFBEB;
        color: #475569;
        font-size: 0.85rem;
    }

    .source-title {
        margin: 0.55rem 0;
        color: #0F172A;
        font-weight: 650;
    }

    .source-excerpt {
        color: #334155;
        font-size: 0.9rem;
        line-height: 1.55;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

THEME_SUGGESTIONS = {
    "Toutes": [
        "Délai dépôt appel d’offres ?",
        "Montant garantie de soumission ?",
        "Délai de recours ?",
    ],
    "Délais": [
        "Quel est le délai minimal pour déposer une offre ?",
        "Quel est le délai de paiement du titulaire ?",
        "Quel est le délai du recours gracieux ?",
    ],
    "Garanties": [
        "Quel est le montant de la garantie de soumission ?",
        "Quel est le montant de la garantie de bonne exécution ?",
        "Quel est le plafond de l’avance forfaitaire de démarrage ?",
    ],
    "Recours": [
        "Quel est le délai du recours gracieux ?",
        "Comment saisir le Comité de règlement des différends ?",
        "Le recours suspend-il l’exécution du marché ?",
    ],
}
THEME_KEYS = {
    "Toutes": "toutes",
    "Délais": "delais",
    "Garanties": "garanties",
    "Recours": "recours",
}


@st.cache_resource
def load_rag():
    return MarchesPublicsRAG()


def poser_question_rag(question, attachments=None):
    """Point de raccordement pour le moteur RAG."""
    return load_rag().answer(question, attachments=attachments)


def transcrire_audio(audio):
    return MarchesPublicsRAG.transcribe_audio(audio)


def prefill_question(question):
    st.session_state.question_input = question


def clear_history():
    st.session_state.history = []
    st.session_state.question_input = ""


def render_source_cards(sources, message_index):
    with st.expander(f"Afficher les sources ({len(sources)})", expanded=False):
        st.markdown("#### Sources officielles citées")
        for start in range(0, len(sources), 2):
            columns = st.columns(2, gap="medium")
            for offset, source in enumerate(sources[start : start + 2]):
                source_index = start + offset
                with columns[offset]:
                    with st.container(key=f"source-card-{message_index}-{source_index}"):
                        if source.get("kind") == "web":
                            title = html.escape(str(source.get("title", "Source officielle")))
                            st.markdown(
                                f'<span class="web-badge">Source web officielle</span>'
                                f'<div class="source-title">{title}</div>',
                                unsafe_allow_html=True,
                            )
                            st.link_button(
                                "Ouvrir la source",
                                source["url"],
                                key=f"source-link-{message_index}-{source_index}",
                                type="tertiary",
                            )
                        else:
                            article = source.get("article")
                            if article:
                                article_label = html.escape(str(article))
                                st.markdown(
                                    f'<span class="article-badge">Article {article_label}</span>',
                                    unsafe_allow_html=True,
                                )
                            st.caption(
                                f"{source.get('source', 'Code des marchés publics')} "
                                f"· page {source.get('page', '—')}"
                            )

                        excerpt = html.escape(str(source.get("text", "")))
                        st.markdown(
                            f'<div class="source-excerpt">{excerpt}</div>',
                            unsafe_allow_html=True,
                        )


def render_message(message, message_index):
    with st.chat_message(message["role"]):
        with st.container(key=f"message-card-{message_index}"):
            st.markdown(message["content"])
            if message.get("attachments"):
                st.text("Pièces jointes : " + ", ".join(message["attachments"]))
            if message.get("sources"):
                render_source_cards(message["sources"], message_index)


if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    with st.container(key="sidebar-shell"):
        st.markdown("### Assistant juridique")
        st.markdown(
            '<span class="decree-badge">Décret n° 2022-2295</span>',
            unsafe_allow_html=True,
        )
        st.selectbox(
            "Filtrer par thématique",
            list(THEME_SUGGESTIONS),
            key="theme_filter",
        )
        st.markdown(
            '<div class="legal-note">Information indicative : cette réponse ne '
            'remplace pas un avis juridique. Le PDF local est une copie de travail.</div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Effacer l’historique",
            key="clear-history",
            icon=":material/delete_sweep:",
            on_click=clear_history,
            width="stretch",
        )

with st.container(key="page-header"):
    st.caption("COMMANDE PUBLIQUE · SÉNÉGAL")
    st.title("Assistant Marchés Publics Sénégal")
    st.caption(
        "Des réponses fondées sur le Code des marchés publics, avec les références "
        "et les sources consultées."
    )

st.subheader("Questions suggérées", anchor=False)
theme = st.session_state.get("theme_filter", "Toutes")
suggestions = THEME_SUGGESTIONS.get(theme, THEME_SUGGESTIONS["Toutes"])
columns = st.columns(3, gap="medium")
for index, (column, suggestion) in enumerate(zip(columns, suggestions)):
    with column:
        st.button(
            suggestion,
            key=f"suggestion-{THEME_KEYS[theme]}-{index}",
            on_click=prefill_question,
            args=(suggestion,),
            type="secondary",
            width="stretch",
        )

for message_index, message in enumerate(st.session_state.history):
    if theme == "Toutes" or message.get("theme") == theme:
        render_message(message, message_index)

st.caption(
    "Les fichiers audio, images et PDF sont transmis à Meta Model API pour transcription ou analyse."
)
submission = st.chat_input(
    "Posez ou dictez votre question; joignez une image ou un PDF...",
    key="question_input",
    accept_file="multiple",
    file_type=["jpg", "jpeg", "png", "webp", "pdf"],
    max_upload_size=10,
    accept_audio=True,
    audio_sample_rate=16000,
    submit_mode="disable",
)
if submission:
    typed_question = (getattr(submission, "text", submission) or "").strip()
    attachments = list(getattr(submission, "files", []) or [])
    audio = getattr(submission, "audio", None)
    transcript = ""

    try:
        if audio:
            with st.spinner("Transcription de la question audio..."):
                transcript = transcrire_audio(audio)
    except (
        requests.exceptions.RequestException,
        RuntimeError,
        ValueError,
    ) as error:
        st.error(f"Impossible de transcrire l’audio : {error}")
    else:
        question_parts = [part for part in (typed_question, transcript) if part]
        question = "\n".join(question_parts)
        if not question:
            st.error("Écrivez ou dictez une question pour analyser les pièces jointes.")
        else:
            display_parts = [typed_question] if typed_question else []
            if transcript:
                display_parts.append(f"Transcription audio : {transcript}")

            selected_theme = st.session_state.get("theme_filter", "Toutes")
            user_index = len(st.session_state.history)
            user_message = {
                "role": "user",
                "content": "\n\n".join(display_parts),
                "attachments": [getattr(file, "name", "Fichier joint") for file in attachments],
                "theme": selected_theme,
            }
            st.session_state.history.append(user_message)
            render_message(user_message, user_index)

            assistant_index = len(st.session_state.history)
            with st.chat_message("assistant"):
                with st.container(key=f"message-card-{assistant_index}"):
                    with st.spinner("Recherche dans le Code et préparation de la réponse..."):
                        try:
                            reponse, sources = poser_question_rag(question, attachments)
                        except (
                            requests.exceptions.RequestException,
                            RuntimeError,
                            ValueError,
                        ) as error:
                            reponse, sources = f"Impossible de répondre : {error}", []
                    st.markdown(reponse)
                    if sources:
                        render_source_cards(sources, assistant_index)

            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": reponse,
                    "sources": sources,
                    "theme": selected_theme,
                }
            )
