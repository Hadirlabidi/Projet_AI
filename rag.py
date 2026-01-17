"""
Module RAG (Retrieval-Augmented Generation) pour le chatbot patrimoine tunisien.
Gère la recherche vectorielle et la génération de réponses via Ollama/Llama 3.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Optional
import ollama
import re


class VectorSearcher:
    """Recherche vectorielle dans ChromaDB."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        try:
            self.collection = self.client.get_collection("patrimoine_tunisie")
        except Exception:
            raise ValueError("Collection non trouvée. Exécutez d'abord ingest.py")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Recherche les chunks les plus pertinents pour une question.
        
        Args:
            query: Question de l'utilisateur
            top_k: Nombre de résultats à retourner
            
        Returns:
            Liste de dictionnaires avec text, metadata, score
        """
        # Générer embedding de la question
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Recherche dans ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Formater les résultats
        formatted = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                # Convertir distance L2 en score de similarité
                distance = results["distances"][0][i] if results["distances"] else 0
                # Distance L2: plus petite = plus similaire, typiquement entre 0 et 2
                similarity = max(0, 1 - (distance / 2))
                
                formatted.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": round(similarity, 3),
                    "distance": distance
                })
        
        return formatted
    
    def filter_by_relevance(self, results: List[Dict], threshold: float = 0.3) -> List[Dict]:
        """Filtre les résultats par score de pertinence."""
        return [r for r in results if r["score"] >= threshold]


class PromptBuilder:
    """Construit les prompts pour le LLM."""
    
    SYSTEM_PROMPT = """Tu es un expert en patrimoine archéologique tunisien. Tu réponds aux questions en te basant UNIQUEMENT sur le contexte fourni.

Règles STRICTES:
1. Réponds en français de manière claire et précise
2. Cite TOUJOURS tes sources entre parenthèses (nom du document, site)
3. Si le contexte ne contient PAS l'information demandée, tu DOIS répondre: "Je ne dispose pas d'information fiable sur ce point."
4. Ne JAMAIS inventer ou halluciner des informations
5. Structure ta réponse clairement

Format de réponse OBLIGATOIRE:
**Réponse**: [ta réponse basée uniquement sur le contexte]

**Sources**:
- [Titre document 1] (Site: X)
- [Titre document 2] (Site: Y)
"""
    
    def build_prompt(self, question: str, contexts: List[Dict]) -> str:
        """
        Construit le prompt enrichi avec le contexte.
        
        Args:
            question: Question de l'utilisateur
            contexts: Liste des chunks pertinents
            
        Returns:
            Prompt formaté pour le LLM
        """
        # Construire le contexte
        context_parts = []
        for i, ctx in enumerate(contexts, 1):
            source = ctx["metadata"].get("source", "Source inconnue")
            site = ctx["metadata"].get("site", "")
            score = ctx.get("score", 0)
            
            context_parts.append(
                f"[Document {i}] (Source: {source}, Site: {site}, Pertinence: {score:.2f})\n{ctx['text']}"
            )
        
        context_text = "\n\n".join(context_parts)
        
        prompt = f"""Contexte documentaire:
{context_text}

Question: {question}

Réponds en te basant uniquement sur le contexte ci-dessus."""
        
        return prompt
    
    def build_no_context_response(self) -> str:
        """Réponse quand aucun contexte pertinent n'est trouvé (score < 0.7)."""
        return """**Réponse**: Je ne dispose pas d'information fiable sur ce point dans ma base de connaissances sur le patrimoine archéologique tunisien.

**Sources**: Aucune source pertinente trouvée (score de similarité < 70%)."""


class LLMGenerator:
    """Génère les réponses via Ollama/Llama 3."""
    
    def __init__(self, model_name: str = "llama3"):
        self.model_name = model_name
        self.prompt_builder = PromptBuilder()
    
    def generate(self, question: str, contexts: List[Dict]) -> str:
        """
        Génère une réponse basée sur la question et le contexte.
        
        Args:
            question: Question de l'utilisateur
            contexts: Contextes pertinents de la recherche
            
        Returns:
            Réponse générée par le LLM
        """
        if not contexts:
            return self.prompt_builder.build_no_context_response()
        
        prompt = self.prompt_builder.build_prompt(question, contexts)
        
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.prompt_builder.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                options={
                    "temperature": 0.1,  # Plus déterministe = plus rapide
                    "top_p": 0.8,
                    "num_predict": 512,  # Limiter la longueur
                    "num_ctx": 2048,     # Contexte réduit
                }
            )
            return response["message"]["content"]
        except Exception as e:
            return f"Erreur de génération: {str(e)}\n\nAssurez-vous qu'Ollama est installé et que le modèle {self.model_name} est disponible."
    
    def generate_streaming(self, question: str, contexts: List[Dict]):
        """Génère une réponse en streaming."""
        if not contexts:
            yield self.prompt_builder.build_no_context_response()
            return
        
        prompt = self.prompt_builder.build_prompt(question, contexts)
        
        try:
            stream = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.prompt_builder.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                stream=True,
                options={"temperature": 0.3, "num_predict": 1024}
            )
            for chunk in stream:
                yield chunk["message"]["content"]
        except Exception as e:
            yield f"Erreur: {str(e)}"



class RAGPipeline:
    """Pipeline RAG complet: recherche + génération."""
    
    def __init__(
        self,
        db_path: str = "./chroma_db",
        model_name: str = "llama3",
        top_k: int = 5,
        relevance_threshold: float = 0.3,
        use_llm: bool = True
    ):
        self.searcher = VectorSearcher(db_path)
        self.generator = LLMGenerator(model_name)
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.use_llm = use_llm
    
    def _build_direct_response(self, question: str, contexts: List[Dict]) -> str:
        """Construit une réponse directe sans LLM à partir des contextes."""
        if not contexts:
            return "**Réponse**: Je ne dispose pas d'information fiable sur ce point dans ma base de connaissances sur le patrimoine archéologique tunisien.\n\n**Sources**: Aucune source pertinente trouvée (score < 70%)."
        
        # Vérifier si au moins une source a un score > 0.7
        high_score_contexts = [c for c in contexts if c.get("score", 0) >= 0.7]
        
        if not high_score_contexts:
            # Utiliser les contextes disponibles mais avertir
            response_parts = ["**Réponse** (sources de pertinence moyenne):\n"]
        else:
            response_parts = ["**Réponse**:\n"]
            contexts = high_score_contexts
        
        sources_set = set()
        
        for ctx in contexts[:3]:  # Top 3 contextes
            text = ctx["text"].strip()
            source = ctx["metadata"].get("source", "Source inconnue")
            site = ctx["metadata"].get("site", "")
            sources_set.add(f"{source} ({site})" if site else source)
            response_parts.append(f"{text}\n")
        
        response_parts.append("\n**Sources**:")
        for src in sources_set:
            response_parts.append(f"\n- {src}")
        
        return "\n".join(response_parts)
    
    def query(self, question: str) -> Dict:
        """
        Exécute le pipeline RAG complet.
        
        Args:
            question: Question de l'utilisateur
            
        Returns:
            Dict avec réponse, sources et métadonnées
        """
        # 1. Recherche vectorielle
        results = self.searcher.search(question, self.top_k)
        
        # 2. Filtrer par pertinence (seuil bas pour ne pas perdre de résultats)
        relevant = self.searcher.filter_by_relevance(results, self.relevance_threshold)
        
        # Si aucun résultat pertinent, prendre les top résultats quand même
        if not relevant and results:
            relevant = results[:3]
        
        # 3. Générer la réponse
        if self.use_llm:
            response = self.generator.generate(question, relevant)
        else:
            response = self._build_direct_response(question, relevant)
        
        # 4. Extraire les sources
        sources = self._extract_sources(relevant)
        
        return {
            "question": question,
            "response": response,
            "sources": sources,
            "num_contexts": len(relevant),
            "contexts": relevant
        }
    
    def query_streaming(self, question: str):
        """Exécute le pipeline avec streaming de la réponse."""
        results = self.searcher.search(question, self.top_k)
        relevant = self.searcher.filter_by_relevance(results, self.relevance_threshold)
        sources = self._extract_sources(relevant)
        
        return {
            "sources": sources,
            "stream": self.generator.generate_streaming(question, relevant),
            "contexts": relevant
        }
    
    def _extract_sources(self, contexts: List[Dict]) -> List[Dict]:
        """Extrait les informations de source des contextes."""
        sources = []
        seen = set()
        
        for ctx in contexts:
            meta = ctx.get("metadata", {})
            source_key = (meta.get("source", ""), meta.get("site", ""))
            
            if source_key not in seen:
                seen.add(source_key)
                sources.append({
                    "document": meta.get("source", "Source inconnue"),
                    "site": meta.get("site", ""),
                    "periode": meta.get("periode", ""),
                    "score": ctx.get("score", 0)
                })
        
        return sources


# Questions d'évaluation pour tester le système
EVALUATION_QUESTIONS = [
    # Questions factuelles
    "Quelle est la capacité de l'amphithéâtre d'El Jem?",
    "Quand Carthage a-t-elle été fondée?",
    "Quelle est la hauteur du Capitole de Dougga?",
    
    # Questions de comparaison
    "Quelles sont les différences entre les périodes punique et romaine à Carthage?",
    "Comparez les théâtres de Dougga et l'amphithéâtre d'El Jem.",
    
    # Questions de synthèse
    "Quels sont les principaux monuments de Carthage?",
    "Décrivez l'importance historique de Dougga.",
    
    # Questions sur les inscriptions UNESCO
    "Quels sites tunisiens sont inscrits au patrimoine mondial?",
    "Pourquoi Dougga est-elle inscrite à l'UNESCO?",
    
    # Question hors contexte (test de robustesse)
    "Quelle est la population actuelle de Tunis?"
]


def evaluate_rag(pipeline: RAGPipeline) -> List[Dict]:
    """Évalue le système RAG avec les questions de test."""
    results = []
    
    for question in EVALUATION_QUESTIONS:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        print("-" * 60)
        
        result = pipeline.query(question)
        
        print(f"Sources trouvées: {len(result['sources'])}")
        for src in result['sources']:
            print(f"  - {src['document']} ({src['site']}) - Score: {src['score']:.2f}")
        
        print(f"\nRéponse:\n{result['response'][:500]}...")
        
        results.append({
            "question": question,
            "num_sources": len(result['sources']),
            "avg_score": sum(s['score'] for s in result['sources']) / len(result['sources']) if result['sources'] else 0,
            "response_length": len(result['response'])
        })
    
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("TEST DU PIPELINE RAG - PATRIMOINE TUNISIEN")
    print("=" * 60)
    
    try:
        pipeline = RAGPipeline()
        
        # Test simple
        question = "Quelles sont les particularités du théâtre romain de Dougga?"
        print(f"\nQuestion: {question}\n")
        
        result = pipeline.query(question)
        
        print("Sources:")
        for src in result['sources']:
            print(f"  - {src['document']} ({src['site']}) - Pertinence: {src['score']:.2f}")
        
        print(f"\nRéponse:\n{result['response']}")
        
    except ValueError as e:
        print(f"\n⚠️  {e}")
        print("Exécutez d'abord: python ingest.py")
