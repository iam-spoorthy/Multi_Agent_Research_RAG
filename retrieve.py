import os
import pickle
import sys
from typing import List, Dict, Any

# sentence-transformers and models import chestunnam matching calculation kosam
from sentence_transformers import SentenceTransformer, CrossEncoder
# ChromaDB connection setups
import chromadb

# Constants import chestunnam ingest settings match cheyadaniki
CHROMA_PATH = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
CHUNKS_PATH = "chunks.pkl"
TEXT_COLLECTION_NAME = "doc_text_chunks"
IMAGE_COLLECTION_NAME = "doc_image_chunks"

TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "clip-ViT-B-32"
# Cross-Encoder vadi dense and sparse candidates ni dynamic ga rerank chesi relevant ones paina pedatham
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# RRF hyperparameter k constant - standard ga 60 vadutunnam rank weights control cheyadaniki
RRF_K = 60

class HybridRetriever:
    def __init__(self):
        """
        Retriever configuration load and models initiate chestundi.
        """
        # Dense vector store models load
        print("Models load chestunnam...")
        self.text_model = SentenceTransformer(TEXT_MODEL_NAME)
        self.clip_model = SentenceTransformer(CLIP_MODEL_NAME)
        
        # Cross encoder init cheyadam candidates scores adjust matching accuracy kosam
        self.rerank_model = CrossEncoder(RERANK_MODEL_NAME)
        print("Models base loading complete!")

        # Chroma DB Client setup
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        
        # BM25 details reading (Ingest outputs deserialize cheyadam)
        if not os.path.exists(BM25_INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
            print("WARNING: BM25 index or chunks list data file dorakaledu! First ingest.py run cheyandi.")
            self.bm25 = None
            self.chunks_with_meta = []
        else:
            print("Ingested BM25 and chunk metadata loading...")
            with open(BM25_INDEX_PATH, "rb") as f:
                self.bm25 = pickle.load(f)
            with open(CHUNKS_PATH, "rb") as f:
                self.chunks_with_meta = pickle.load(f)

    def dense_search(self, query: str, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Query embeddings matching documents database index search chestundi.
        ChromaDB vector DB to connect ayyi cosine distance top matches teesukostundi.
        """
        try:
            collection = self.chroma_client.get_collection(TEXT_COLLECTION_NAME)
        except Exception:
            print("Text collection dorakaledu vector database lo.")
            return []

        # Vector generation query strings nundi
        query_vector = self.text_model.encode(query).tolist()
        
        # Query ChromaDB collection
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=top_n
        )
        
        dense_hits = []
        if results and results["documents"] and len(results["documents"][0]) > 0:
            for idx in range(len(results["documents"][0])):
                doc_text = results["documents"][0][idx]
                meta = results["metadatas"][0][idx]
                doc_id = results["ids"][0][idx]
                distance = results["distances"][0][idx] if "distances" in results else 0.5
                # Distance scale conversion matching confidence matrix mapping
                score = 1.0 - distance # Cosine similarity score converting
                
                dense_hits.append({
                    "id": doc_id,
                    "content": doc_text,
                    "metadata": meta,
                    "score": score
                })
        return dense_hits

    def sparse_search(self, query: str, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Exact keyword match search kosam BM25 algorithm vadutunnam.
        Query string tokens logic extract chesi match cases verify chestundi.
        """
        if not self.bm25 or not self.chunks_with_meta:
            return []

        # Tokenization query search items
        tokenized_query = query.lower().split(" ")
        
        # BM25 scores logic matching corpus documents
        scores = self.bm25.get_scores(tokenized_query)
        
        # Sort indices and scores logic
        hits = []
        for doc_idx, score in enumerate(scores):
            if score > 0: # minimal score validation check
                chunk_data = self.chunks_with_meta[doc_idx]
                hits.append({
                    "id": chunk_data["id"],
                    "content": chunk_data["content"],
                    "metadata": chunk_data["metadata"],
                    "score": float(score),
                    "original_index": doc_idx
                })
                
        # Sort documents dynamically by score descending
        hits = sorted(hits, key=lambda x: x["score"], reverse=True)
        return hits[:top_n]

    def reciprocal_rank_fusion(self, dense_hits: List[Dict[str, Any]], sparse_hits: List[Dict[str, Any]], top_n: int = 15) -> List[Dict[str, Any]]:
        """
        Dense and Sparse search lists items dynamic ga combine chestunnam.
        RRF formulation valla multi retrieval schemes dynamic rank score evaluate avvuddi.
        """
        # Document scores mapping keys set
        rrf_scores = {}
        doc_details = {}

        # 1. RRF processing dense matches rank tracking
        for rank, hit in enumerate(dense_hits):
            doc_id = hit["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (RRF_K + (rank + 1)))
            doc_details[doc_id] = hit

        # 2. RRF processing sparse matches rank tracking
        for rank, hit in enumerate(sparse_hits):
            doc_id = hit["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (RRF_K + (rank + 1)))
            # Content details backup lekapothe mapping structure register chestundi
            if doc_id not in doc_details:
                doc_details[doc_id] = hit

        # Sorting fused candidate keys by RRF output value
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        fused_hits = []
        for doc_id, rrf_score in sorted_docs[:top_n]:
            item = doc_details[doc_id]
            # Copy details score update
            fused_item = item.copy()
            fused_item["rrf_score"] = rrf_score
            fused_hits.append(fused_item)
            
        return fused_hits

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Reciprocal rank combined items list nundi best matches filters cross encoder model.
        Query sentence matches dynamic token structure check cross matching verify chestundi.
        """
        if not candidates:
            return []

        # Cross encoder format list creation: [[query, doc1_text], [query, doc2_text], ...]
        pairs = [[query, item["content"]] for item in candidates]
        
        # Computing relevance scores
        scores = self.rerank_model.predict(pairs)
        
        # Mapping reranking output scores
        reranked_list = []
        for idx, score in enumerate(scores):
            item = candidates[idx].copy()
            item["rerank_score"] = float(score)
            reranked_list.append(item)
            
        # Sorting results according to model output scores descending
        reranked_list = sorted(reranked_list, key=lambda x: x["rerank_score"], reverse=True)
        return reranked_list[:top_k]

    def search_images(self, query: str, top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Cross-modal query execution: Text query matches relevant documents images and charts.
        CLIP text encoder converts text string and queries image vector store database.
        """
        try:
            collection = self.chroma_client.get_collection(IMAGE_COLLECTION_NAME)
        except Exception:
            # Collection ready ga lekapothe empty list return chestunnam
            return []
            
        # CLIP model checks text query conversion matching image embeddings
        query_emb = self.clip_model.encode(query).tolist()
        
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=top_n
        )
        
        image_hits = []
        if results and results["documents"] and len(results["documents"][0]) > 0:
            for idx in range(len(results["documents"][0])):
                doc_text = results["documents"][0][idx]
                meta = results["metadatas"][0][idx]
                doc_id = results["ids"][0][idx]
                distance = results["distances"][0][idx] if "distances" in results else 0.5
                score = 1.0 - distance
                
                image_hits.append({
                    "id": doc_id,
                    "image_path": meta.get("file_path"),
                    "image_name": meta.get("source"),
                    "description": doc_text,
                    "score": score
                })
        return image_hits

    def retrieve(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Complete hybrid pipeline trigger chesi text and images return chestundi.
        """
        # Dense extraction step
        dense_hits = self.dense_search(query, top_n=15)
        # Sparse extraction step
        sparse_hits = self.sparse_search(query, top_n=15)
        
        # Rank fusion combining algorithm
        fused = self.reciprocal_rank_fusion(dense_hits, sparse_hits, top_n=15)
        
        # Neural Reranking execution step
        reranked = self.rerank(query, fused, top_k=top_k)
        
        # Visual retrieval matching search execution step
        image_matches = self.search_images(query, top_n=2)
        
        return {
            "text_results": reranked,
            "image_results": image_matches
        }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage error: python retrieve.py \"nee question ikkada adugu\"")
        sys.exit(1)
        
    query_text = sys.argv[1]
    print(f"Executing Query: '{query_text}'")
    
    retriever = HybridRetriever()
    results = retriever.retrieve(query_text)
    
    print("\n=== TOP TEXT MATCHES (HYBRID SEARCH & RERANKED) ===")
    for idx, doc in enumerate(results["text_results"]):
        print(f"\n[{idx + 1}] Source: {doc['metadata']['source']} (Score: {doc['rerank_score']:.4f})")
        print(f"Content: {doc['content'][:250]}...")
        
    if results["image_results"]:
        print("\n=== TOP IMAGE/CHART MATCHES ===")
        for idx, img in enumerate(results["image_results"]):
            print(f"\n[{idx + 1}] Image: {img['image_name']} (Similarity Score: {img['score']:.4f})")
            print(f"Path: {img['image_path']}")
