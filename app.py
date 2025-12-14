import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Analyse intelligente des appels clients",
    page_icon="📞",
    layout="wide"
)

# ---------------- DATA ----------------
calls_df = pd.read_pickle("notebook/calls_df.pkl")

embedding_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# ---------------- STYLE ----------------
st.markdown("""
<style>
body {background-color: #0e1117;}
.card {
    background-color: #1e222a;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
}
.sentiment-1 {color:#ff4b4b;}
.sentiment-2 {color:#ff914d;}
.sentiment-3 {color:#f9c74f;}
.sentiment-4 {color:#90dbf4;}
.sentiment-5 {color:#43aa8b;}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("📞 Analyse intelligente des appels de support client")
st.caption("Transcription • Sentiment • Entités • Recherche sémantique")

# ---------------- KPI ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("📞 Total appels", len(calls_df))

with col2:
    st.metric("😡 Appels négatifs", (calls_df["sentiment"].isin(["1 star", "2 stars"])).sum())

with col3:
    st.metric("🙂 Appels positifs", (calls_df["sentiment"].isin(["4 stars", "5 stars"])).sum())

# ---------------- SEARCH ----------------
query = st.text_input("🔍 Rechercher un problème client (ex: facture, carte bloquée)")

if query:
    query_emb = embedding_model.encode(query, convert_to_tensor=True)
    calls_df["similarity"] = [
        float(util.cos_sim(query_emb, emb)) for emb in calls_df["embedding"]
    ]
    results = calls_df.sort_values("similarity", ascending=False).head(5)
else:
    results = calls_df.head(5)

# ---------------- RESULTS ----------------
for _, row in results.iterrows():
    stars = row["sentiment"][0]
    st.markdown(f"""
    <div class="card">
        <h4>🎧 {row['file_name']}</h4>
        <p>{row['transcribed_text']}</p>
        <p class="sentiment-{stars}">⭐ Sentiment : {row['sentiment']}</p>
        <p>🏷️ Entités : {row['entities']}</p>
    </div>
    """, unsafe_allow_html=True)

    audio_path = f"data/raw/audio_calls/{row['file_name']}"
    st.audio(audio_path)

# ---------------- FOOTER ----------------
st.caption("Projet NLP Premium – Analyse des appels clients")
