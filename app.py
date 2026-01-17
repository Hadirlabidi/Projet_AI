"""
TuniHeritage AI - Assistant IA Patrimoine Archéologique
"""

import streamlit as st
from rag import RAGPipeline

st.set_page_config(
    page_title="TuniHeritage AI",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Questions suggérées
SUGGESTIONS = [
    {"icon": "🏛️", "title": "Carthage", "desc": "Parlez-moi de l'ancienne ville de..."},
    {"icon": "🏟️", "title": "El Jem", "desc": "Qu'est-ce qui rend l'amphithéâtre..."},
    {"icon": "📍", "title": "Dougga", "desc": "Décrivez le site archéologique de..."},
    {"icon": "🎨", "title": "Mosaïques Romaines", "desc": "Quelles sont les célèbres mosaïque..."},
]

# CSS thème sombre comme l'image
st.markdown("""
<style>
    /* Background clair */
    .stApp {
        background: linear-gradient(180deg, #f8f9fa 0%, #ffffff 100%);
    }
    
    /* Header */
    .header {
        text-align: center;
        padding: 40px 0 20px 0;
    }
    
    /* Logo robot */
    .logo-container {
        display: inline-block;
        background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 50%, #3b82f6 100%);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 20px;
        position: relative;
    }
    .logo-icon {
        font-size: 3rem;
        filter: brightness(0) invert(1);
    }
    .sparkle {
        position: absolute;
        top: -5px;
        right: -5px;
        font-size: 1.2rem;
    }
    
    /* Titre */
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1a1a2e;
        margin: 15px 0;
    }
    
    /* Sous-titre */
    .subtitle {
        color: #6b7280;
        font-size: 1.1rem;
        margin: 10px 0;
    }
    .powered-by {
        color: #9ca3af;
        font-size: 0.9rem;
        margin: 15px 0 30px 0;
    }
    
    /* Section suggestions */
    .section-title {
        color: #4b5563;
        text-align: center;
        margin: 30px 0 20px 0;
    }
    
    /* Cards suggestions */
    .suggestion-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        cursor: pointer;
        transition: all 0.2s;
    }
    .suggestion-card:hover {
        border-color: #6366f1;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.15);
    }
    .card-icon {
        font-size: 1.5rem;
        margin-right: 12px;
        color: #60a5fa;
    }
    .card-title {
        color: #1f2937;
        font-weight: 600;
        font-size: 1rem;
    }
    .card-desc {
        color: #6b7280;
        font-size: 0.85rem;
        margin-top: 4px;
    }
    
    /* Chat input bar */
    .chat-bar {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 25px;
        padding: 5px;
        margin: 30px auto;
        max-width: 700px;
        display: flex;
        align-items: center;
    }
    
    /* Response */
    .response-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        color: #334155;
    }
    .source-item {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 10px 15px;
        margin: 5px 0;
        color: #475569;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Custom text input */
    .stTextInput > div > div > input {
        background: white !important;
        border: 1px solid #e5e7eb !important;
        color: #1f2937 !important;
        border-radius: 20px !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6, #6c5ce7) !important;
        color: white !important;
        border: none !important;
        border-radius: 20px !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    try:
        return RAGPipeline(
            db_path="./chroma_db",
            model_name="llama3",
            top_k=5,
            relevance_threshold=0.3,
            use_llm=False
        )
    except:
        return None


def main():
    # Header avec logo
    st.markdown("""
    <div class="header">
        <div style="font-size: 4rem; margin-bottom: 15px;">🏛️</div>
        <div class="main-title">TuniHeritage AI</div>
        <div style="display: flex; justify-content: center; gap: 15px; margin-top: 20px;">
            <span style="background: linear-gradient(135deg, #00b894, #00cec9); color: white; padding: 10px 25px; border-radius: 25px; font-size: 0.95rem;">🔒 100 % hors ligne</span>
            <span style="background: linear-gradient(135deg, #a29bfe, #6c5ce7); color: white; padding: 10px 25px; border-radius: 25px; font-size: 0.95rem;">🌐 Assistant IA Local</span>
        </div>
        <div class="subtitle" style="margin-top: 25px;">
            Votre guide expert sur les sites archéologiques tunisiens,<br>
            les artefacts et l'histoire ancienne.
        </div>
        <div class="powered-by">
            Propulsé par IA • Carthage • Dougga • El Jem • Bulla Regia
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Pipeline
    pipeline = load_pipeline()
    if not pipeline:
        st.error("⚠️ Base non initialisée! Exécutez: `python ingest.py`")
        return
    
    # Suggestions
    st.markdown('<div class="section-title">Essayez de demander :</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🏛️ Carthage\n\nParlez-moi de l'ancienne ville de...", key="btn1", use_container_width=True):
            st.session_state.question = "Parlez-moi de l'ancienne ville de Carthage"
        if st.button("📍 Dougga\n\nDécrivez le site archéologique de...", key="btn2", use_container_width=True):
            st.session_state.question = "Décrivez le site archéologique de Dougga"
    
    with col2:
        if st.button("🏟️ El Jem\n\nQu'est-ce qui rend l'amphithéâtre...", key="btn3", use_container_width=True):
            st.session_state.question = "Qu'est-ce qui rend l'amphithéâtre d'El Jem unique?"
        if st.button("🎨 Mosaïques Romaines\n\nQuelles sont les célèbres mosaïque...", key="btn4", use_container_width=True):
            st.session_state.question = "Quelles sont les célèbres mosaïques romaines de Tunisie?"
    
    st.markdown("---")
    
    # Barre de chat
    col1, col2, col3 = st.columns([7, 1, 1])
    
    with col1:
        user_input = st.text_input("", placeholder="💬 Chat - Posez votre question...", label_visibility="collapsed")
    with col2:
        voice_btn = st.button("🎤", key="voice")
    with col3:
        send_btn = st.button("➤", key="send")
    
    # Déterminer la question
    question = None
    if send_btn and user_input:
        question = user_input
    elif "question" in st.session_state:
        question = st.session_state.question
        del st.session_state.question
    
    # Afficher réponse
    if question:
        st.markdown(f"**🙋 Vous:** {question}")
        
        with st.spinner("🔄 Recherche en cours..."):
            result = pipeline.query(question)
        
        st.markdown(f'<div class="response-box"><strong>🏛️ TuniHeritage:</strong><br><br>{result["response"]}</div>', unsafe_allow_html=True)
        
        if result["sources"]:
            st.markdown("**📚 Sources:**")
            for src in result["sources"]:
                score = src['score']
                st.markdown(f'<div class="source-item">📄 {src["document"]} | 📍 {src["site"] or "N/A"} | Score: {score:.0%}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
