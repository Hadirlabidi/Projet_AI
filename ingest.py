"""
Module d'ingestion et d'indexation des documents sur le patrimoine tunisien.
Gère le nettoyage, le découpage en chunks et l'embedding dans ChromaDB.
"""

import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib


class DocumentProcessor:
    """Traite et nettoie les documents sources."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,  # ~300-500 tokens
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def clean_text(self, text: str) -> str:
        """Nettoie le texte: supprime caractères spéciaux, normalise espaces."""
        # Normaliser les espaces et sauts de ligne
        text = re.sub(r'\s+', ' ', text)
        # Supprimer caractères de contrôle
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        # Garder ponctuation arabe et française
        text = text.strip()
        return text
    
    def extract_metadata(self, text: str, filename: str) -> Dict[str, Any]:
        """Extrait les métadonnées du document."""
        metadata = {
            "source": filename,
            "site": self._detect_site(text, filename),
            "periode": self._detect_period(text),
            "langue": self._detect_language(text)
        }
        return metadata
    
    def _detect_site(self, text: str, filename: str) -> str:
        """Détecte le site archéologique mentionné."""
        sites = [
            "Carthage", "Dougga", "El Jem", "Sbeitla", "Kerkouane",
            "Bulla Regia", "Thuburbo Majus", "Utique", "Chemtou",
            "Kairouan", "Sousse", "Mahdia", "Monastir", "Bizerte"
        ]
        text_lower = (text + " " + filename).lower()
        for site in sites:
            if site.lower() in text_lower:
                return site
        return "Général"
    
    def _detect_period(self, text: str) -> str:
        """Détecte la période historique."""
        text_lower = text.lower()
        if any(w in text_lower for w in ["punique", "phénicien", "carthaginois"]):
            return "Punique"
        elif any(w in text_lower for w in ["romain", "rome", "empire"]):
            return "Romaine"
        elif any(w in text_lower for w in ["byzantin", "chrétien"]):
            return "Byzantine"
        elif any(w in text_lower for w in ["arabe", "islamique", "aghlabide"]):
            return "Islamique"
        return "Mixte"
    
    def _detect_language(self, text: str) -> str:
        """Détecte la langue du texte."""
        arabic_pattern = re.compile(r'[\u0600-\u06FF]')
        if arabic_pattern.search(text):
            return "ar" if len(arabic_pattern.findall(text)) > len(text) * 0.3 else "fr-ar"
        return "fr"
    
    def chunk_document(self, text: str, metadata: Dict) -> List[Dict]:
        """Découpe le document en chunks avec métadonnées."""
        chunks = self.text_splitter.split_text(text)
        result = []
        for i, chunk in enumerate(chunks):
            chunk_meta = metadata.copy()
            chunk_meta["chunk_id"] = i
            chunk_meta["total_chunks"] = len(chunks)
            result.append({
                "text": chunk,
                "metadata": chunk_meta
            })
        return result


class ChromaDBIndexer:
    """Gère l'indexation dans ChromaDB."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialiser ChromaDB avec persistance
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="patrimoine_tunisie",
            metadata={"description": "Documents sur le patrimoine archéologique tunisien"}
        )
    
    def generate_id(self, text: str, source: str) -> str:
        """Génère un ID unique pour chaque chunk."""
        content = f"{source}:{text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def index_chunks(self, chunks: List[Dict]) -> int:
        """Indexe les chunks dans ChromaDB."""
        if not chunks:
            return 0
        
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [self.generate_id(c["text"], c["metadata"]["source"]) for c in chunks]
        
        # Générer embeddings
        embeddings = self.embedding_model.encode(texts).tolist()
        
        # Ajouter à la collection
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        return len(chunks)
    
    def get_stats(self) -> Dict:
        """Retourne les statistiques de la collection."""
        return {
            "total_documents": self.collection.count(),
            "persist_directory": self.persist_directory
        }



class DataIngester:
    """Orchestre l'ingestion complète des données."""
    
    def __init__(self, data_dir: str = "./data", db_dir: str = "./chroma_db"):
        self.data_dir = Path(data_dir)
        self.processor = DocumentProcessor()
        self.indexer = ChromaDBIndexer(db_dir)
    
    def load_txt_file(self, filepath: Path) -> str:
        """Charge un fichier texte."""
        encodings = ['utf-8', 'latin-1', 'cp1252']
        for enc in encodings:
            try:
                return filepath.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        return ""
    
    def load_json_file(self, filepath: Path) -> List[Dict]:
        """Charge un fichier JSON contenant des documents."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return [data]
    
    def ingest_all(self) -> Dict:
        """Ingère tous les documents du dossier data."""
        stats = {"files_processed": 0, "chunks_indexed": 0, "errors": []}
        
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True)
            print(f"Dossier {self.data_dir} créé. Ajoutez vos documents.")
            return stats
        
        # Traiter fichiers TXT
        for filepath in self.data_dir.glob("**/*.txt"):
            try:
                text = self.load_txt_file(filepath)
                if text:
                    text = self.processor.clean_text(text)
                    metadata = self.processor.extract_metadata(text, filepath.name)
                    chunks = self.processor.chunk_document(text, metadata)
                    indexed = self.indexer.index_chunks(chunks)
                    stats["chunks_indexed"] += indexed
                    stats["files_processed"] += 1
                    print(f"✓ {filepath.name}: {indexed} chunks")
            except Exception as e:
                stats["errors"].append(f"{filepath.name}: {str(e)}")
        
        # Traiter fichiers JSON
        for filepath in self.data_dir.glob("**/*.json"):
            try:
                docs = self.load_json_file(filepath)
                for doc in docs:
                    text = doc.get("content", doc.get("text", ""))
                    if text:
                        text = self.processor.clean_text(text)
                        metadata = doc.get("metadata", {})
                        metadata["source"] = doc.get("source", filepath.name)
                        if "site" not in metadata:
                            metadata.update(self.processor.extract_metadata(text, filepath.name))
                        chunks = self.processor.chunk_document(text, metadata)
                        indexed = self.indexer.index_chunks(chunks)
                        stats["chunks_indexed"] += indexed
                stats["files_processed"] += 1
                print(f"✓ {filepath.name}: documents JSON traités")
            except Exception as e:
                stats["errors"].append(f"{filepath.name}: {str(e)}")
        
        return stats


def create_sample_data():
    """Crée des données d'exemple sur le patrimoine tunisien."""
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    
    # Documents sur les principaux sites archéologiques
    documents = [
        {
            "filename": "carthage.txt",
            "content": """Carthage - Site Archéologique UNESCO

Carthage, située sur la côte nord-est de la Tunisie, près de Tunis, est l'un des sites archéologiques les plus importants de la Méditerranée. Fondée par les Phéniciens au IXe siècle av. J.-C., elle devint la capitale d'un puissant empire maritime.

Histoire et Fondation
Selon la légende, Carthage fut fondée en 814 av. J.-C. par la reine Didon (Élyssa), princesse tyrienne. Le nom phénicien "Qart Hadasht" signifie "Ville Nouvelle". La cité se développa rapidement grâce à sa position stratégique contrôlant les routes commerciales méditerranéennes.

Période Punique (814-146 av. J.-C.)
Carthage établit un vaste empire commercial couvrant l'Afrique du Nord, l'Espagne, la Sardaigne et la Sicile. Les Carthaginois excellaient dans la navigation, le commerce et l'agriculture. Le port punique, avec ses bassins circulaire (militaire) et rectangulaire (commercial), témoigne de leur maîtrise maritime.

Les Guerres Puniques
Trois guerres opposèrent Carthage à Rome:
- Première Guerre Punique (264-241 av. J.-C.): perte de la Sicile
- Deuxième Guerre Punique (218-201 av. J.-C.): campagne d'Hannibal en Italie
- Troisième Guerre Punique (149-146 av. J.-C.): destruction totale de Carthage

Période Romaine (146 av. J.-C. - 439 ap. J.-C.)
Jules César ordonna la reconstruction de Carthage en 46 av. J.-C. La ville devint la capitale de la province d'Afrique et l'une des plus grandes cités de l'Empire romain, avec près de 500 000 habitants.

Monuments Principaux
- Thermes d'Antonin: parmi les plus grands de l'Empire romain
- Amphithéâtre: pouvait accueillir 30 000 spectateurs
- Tophet: sanctuaire punique dédié aux divinités Tanit et Baal Hammon
- Ports puniques: témoignage unique de l'ingénierie navale carthaginoise
- Villas romaines: mosaïques exceptionnelles
- Basiliques chrétiennes: témoins de l'importance du christianisme africain

Le Musée National de Carthage
Situé sur la colline de Byrsa, le musée abrite une collection exceptionnelle d'objets puniques et romains: stèles votives, sarcophages, bijoux, céramiques et la célèbre statue du "Jeune homme de Byrsa".

Inscription UNESCO
Carthage est inscrite au patrimoine mondial de l'UNESCO depuis 1979, reconnaissant son importance historique exceptionnelle comme témoin de la civilisation punique et de l'urbanisme romain."""
        },
        {
            "filename": "dougga.txt", 
            "content": """Dougga (Thugga) - La Rome Africaine

Dougga, l'antique Thugga, est considérée comme la ville romaine la mieux conservée d'Afrique du Nord. Située à 110 km au sud-ouest de Tunis, elle offre un panorama exceptionnel sur la vallée de l'oued Khalled.

Histoire
Le site fut d'abord une capitale numide avant de devenir une cité romaine prospère. Son histoire s'étend sur plus de 17 siècles, des origines numides (IVe siècle av. J.-C.) à la période byzantine (VIe siècle ap. J.-C.).

Le Capitole
Le Capitole de Dougga, construit en 166-167 ap. J.-C., est le monument le mieux préservé. Dédié à Jupiter, Junon et Minerve, il présente un portique corinthien de six colonnes de 8 mètres de hauteur. Son fronton triangulaire représente l'apothéose de l'empereur Antonin le Pieux.

Le Théâtre Romain
Construit en 168-169 ap. J.-C., le théâtre pouvait accueillir 3 500 spectateurs. Adossé à la colline, il offre une acoustique remarquable. La cavea (gradins) est divisée en trois sections. Le festival de Dougga y organise chaque été des représentations.

Le Mausolée Libyco-Punique
Ce monument funéraire du IIe siècle av. J.-C. est unique en son genre. Haut de 21 mètres, il combine influences puniques, grecques et égyptiennes. L'inscription bilingue (libyque et punique) a permis de déchiffrer l'alphabet libyque.

Autres Monuments
- Temple de Saturne: sur l'emplacement d'un sanctuaire de Baal
- Temple de Junon Caelestis: dédié à Tanit romanisée
- Thermes des Cyclopes: complexe thermal avec mosaïques
- Arc de Septime Sévère: entrée monumentale de la ville
- Maison du Trifolium: villa avec péristyle et mosaïques
- Forum: centre de la vie publique

Mosaïques
Dougga possède des mosaïques exceptionnelles, notamment celle d'Ulysse et les Sirènes, et celle des Cyclopes dans les thermes. Ces œuvres témoignent du raffinement artistique de l'Afrique romaine.

Inscription UNESCO
Inscrite au patrimoine mondial en 1997, Dougga représente le meilleur exemple d'une ville de l'Afrique romaine, illustrant la fusion des cultures numide, punique et romaine."""
        },
        {
            "filename": "el_jem.txt",
            "content": """El Jem - L'Amphithéâtre de Thysdrus

L'amphithéâtre d'El Jem, l'antique Thysdrus, est le plus grand amphithéâtre romain d'Afrique et le troisième du monde après le Colisée de Rome et celui de Capoue.

Dimensions et Architecture
- Hauteur: 36 mètres (trois niveaux d'arcades)
- Dimensions: 148 mètres x 122 mètres
- Capacité: 35 000 spectateurs
- Construction: entre 230 et 238 ap. J.-C.

L'amphithéâtre présente trois niveaux d'arcades superposées avec colonnes engagées: corinthiennes au premier niveau, composites aux niveaux supérieurs. La façade extérieure, remarquablement conservée, montre 64 arcades par niveau.

Histoire de Thysdrus
Thysdrus devint prospère grâce à la culture de l'olivier et au commerce de l'huile d'olive. Au IIIe siècle, c'était l'une des villes les plus riches de l'Afrique romaine. En 238, la révolte contre l'empereur Maximin le Thrace y éclata, proclamant Gordien Ier empereur.

L'Arène
L'arène centrale (65 x 39 mètres) était le lieu des combats de gladiateurs et des venationes (chasses). Les souterrains (hypogée) abritaient les cages des fauves, les équipements et les gladiateurs. Un système de monte-charge permettait de faire surgir animaux et décors.

Conservation
L'amphithéâtre servit de forteresse au VIIe siècle lors de la résistance berbère à la conquête arabe. Une brèche fut ouverte en 1695 pour déloger des rebelles. Malgré ces dommages, il reste le monument romain le mieux conservé d'Afrique.

Le Musée d'El Jem
Le musée archéologique présente une collection exceptionnelle de mosaïques provenant des villas de Thysdrus, notamment:
- La mosaïque de Dionysos
- Les Travaux d'Hercule
- Les Saisons
- Scènes de chasse et de la vie quotidienne

Autres Vestiges
- Petit amphithéâtre: plus ancien, partiellement excavé
- Villas romaines: avec mosaïques in situ
- Maison d'Africa: célèbre mosaïque personnifiant l'Afrique

Inscription UNESCO
Inscrit au patrimoine mondial en 1979, l'amphithéâtre d'El Jem témoigne de la grandeur de l'Empire romain en Afrique et de la prospérité de Thysdrus."""
        }
    ]
    
    # Écrire les fichiers
    for doc in documents:
        filepath = data_dir / doc["filename"]
        filepath.write_text(doc["content"], encoding='utf-8')
        print(f"✓ Créé: {filepath}")
    
    return len(documents)


if __name__ == "__main__":
    print("=" * 60)
    print("INGESTION DES DONNÉES - PATRIMOINE TUNISIEN")
    print("=" * 60)
    
    # Créer données d'exemple si le dossier est vide
    data_dir = Path("./data")
    if not data_dir.exists() or not list(data_dir.glob("*")):
        print("\n📁 Création des données d'exemple...")
        create_sample_data()
    
    # Lancer l'ingestion
    print("\n📥 Ingestion des documents...")
    ingester = DataIngester()
    stats = ingester.ingest_all()
    
    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)
    print(f"Fichiers traités: {stats['files_processed']}")
    print(f"Chunks indexés: {stats['chunks_indexed']}")
    if stats['errors']:
        print(f"Erreurs: {len(stats['errors'])}")
        for err in stats['errors']:
            print(f"  - {err}")
    
    # Afficher stats de la base
    db_stats = ingester.indexer.get_stats()
    print(f"\n📊 Base ChromaDB: {db_stats['total_documents']} documents")
    print(f"📂 Persisté dans: {db_stats['persist_directory']}")
