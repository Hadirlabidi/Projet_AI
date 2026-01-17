# 🏛️ Chatbot RAG - Patrimoine Archéologique de Tunisie

Chatbot intelligent utilisant une architecture RAG (Retrieval-Augmented Generation) pour répondre aux questions sur les sites archéologiques tunisiens.

## 📋 Fonctionnalités

- **Recherche vectorielle** dans ChromaDB avec embeddings (all-MiniLM-L6-v2)
- **Génération de réponses** via LLM local (Llama 3 / Ollama)
- **Interface utilisateur** Streamlit interactive
- **Sources citées** avec scores de pertinence
- **Support multilingue** français/arabe

## 🏗️ Architecture

```
Documents (PDF, TXT, JSON)
        ↓
Nettoyage & Structuration
        ↓
Découpage en chunks (300-500 tokens)
        ↓
Embedding (all-MiniLM-L6-v2)
        ↓
ChromaDB (collection persistante)
        ↓
Question utilisateur → Embedding → Recherche k-NN
        ↓
Top-k chunks + métadonnées
        ↓
Prompt enrichi (Question + Contexte + Instructions)
        ↓
LLM local (Llama 3 via Ollama)
        ↓
Réponse structurée + Sources
```

## 🚀 Installation

### Prérequis
- Python 3.9-3.12 (recommandé: 3.11) - Python 3.13+ non supporté
- Ollama avec Llama 3

### Étapes

```bash
# 1. Cloner le projet
git clone <repo-url>
cd patrimoine-tunisie-rag

# 2. Créer environnement virtuel (avec Python 3.11 recommandé)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Installer Ollama et Llama 3
# Télécharger Ollama: https://ollama.ai
ollama pull llama3

# 5. Ingérer les données dans ChromaDB
python ingest.py

# 6. Tester le pipeline RAG
python rag.py

# 7. Lancer l'interface Streamlit
streamlit run app.py
```

### Note sur Python
Ce projet nécessite Python 3.9-3.12. Si vous avez Python 3.13+, installez une version compatible:
- Windows: https://www.python.org/downloads/release/python-3119/
- Ou utilisez pyenv/conda pour gérer plusieurs versions

## 📁 Structure du Projet

```
├── data/                   # Corpus de documents
│   ├── carthage.txt
│   ├── dougga.txt
│   ├── el_jem.txt
│   └── ...
├── chroma_db/             # Base vectorielle (générée)
├── requirements.txt       # Dépendances Python
├── ingest.py             # Ingestion et indexation
├── rag.py                # Pipeline RAG
├── app.py                # Interface Streamlit
└── README.md
```

## 📚 Sites Couverts

- **Carthage** - Capitale punique et romaine (UNESCO 1979)
- **Dougga** - Ville romaine la mieux conservée (UNESCO 1997)
- **El Jem** - Amphithéâtre romain (UNESCO 1979)
- **Kerkouane** - Unique cité punique préservée (UNESCO 1985)
- **Sbeitla** - Cité byzantine
- **Bulla Regia** - Maisons souterraines
- **Kairouan** - Ville sainte islamique (UNESCO 1988)
- **Thuburbo Majus** - Cité romaine du Tell
- **Utique** - Plus ancienne cité phénicienne
- **Chemtou** - Carrières de marbre numide

## 🔧 Utilisation

### Ingestion de nouveaux documents

Placez vos fichiers `.txt` ou `.json` dans le dossier `data/`, puis:

```bash
python ingest.py
```

### Test du pipeline RAG

```bash
python rag.py
```

### Lancement de l'interface

```bash
streamlit run app.py
```

## 📊 Évaluation

Le système est évalué sur 10 questions types:
- Questions factuelles
- Questions de comparaison
- Questions de synthèse
- Questions hors contexte (robustesse)

Critères:
- Pertinence des sources (score > 0.7)
- Absence d'hallucinations
- Réponse "Je ne dispose pas d'information" si hors contexte

## 🛠️ Technologies

- **ChromaDB** - Base de données vectorielle
- **Sentence-Transformers** - Embeddings (all-MiniLM-L6-v2)
- **Ollama** - Serveur LLM local
- **Llama 3** - Modèle de langage
- **Streamlit** - Interface utilisateur
- **LangChain** - Découpage de texte

## 📝 Licence

Projet éducatif - Mini-projet IA Générative
