"""Interface Streamlit de l'assistant Marchés Publics Sénégal."""
import streamlit as st

from rag import MarchesPublicsRAG

st.set_page_config(page_title="Assistant Marchés Publics", page_icon="📄")
st.title("📄 Assistant Marchés Publics Sénégal")
st.caption(
    "Posez vos questions sur la commande publique. Information indicative, "
    "ne remplace pas un avis juridique."
)


@st.cache_resource
def load_rag():
    return MarchesPublicsRAG()


rag = load_rag()

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources utilisées"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}, p. {s['page']}**")
                    st.caption(s["text"])

question = st.chat_input("Ex. : Quels documents fournir pour répondre à un appel d'offres ?")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et rédaction de la réponse..."):
            try:
                reponse, sources = rag.answer(question)
            except Exception as e:
                reponse, sources = f"Erreur lors de l'appel au modèle : {e}", []
        st.markdown(reponse)
        if sources:
            with st.expander("Sources utilisées"):
                for s in sources:
                    st.markdown(f"**{s['source']}, p. {s['page']}**")
                    st.caption(s["text"])
    st.session_state.history.append(
        {"role": "assistant", "content": reponse, "sources": sources}
    )
