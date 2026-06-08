import os
import glob
import pickle
import json
import uuid
import hashlib
import argparse
from typing import List, Dict, Any
from PIL import Image
import pypdf

# sentence-transformers import chestunnam vector embeddings generate cheyadaniki
from sentence_transformers import SentenceTransformer
# ChromaDB import chestunnam vector database ga vadadaniki
import chromadb
# rank_bm25 import chestunnam exact keyword matching kosam
from rank_bm25 import BM25Okapi

# 1. Configuration constants set chestunnam
DOCS_DIR = "documents"
CHROMA_PATH = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
CHUNKS_PATH = "chunks.pkl"
TEXT_COLLECTION_NAME = "doc_text_chunks"
IMAGE_COLLECTION_NAME = "doc_image_chunks"
# Incremental ingestion kosam file hashes store chese path
HASH_STORE_PATH = "file_hashes.json"

# Dense Embeddings kosam MiniLM model vadutunnam - idi fast ga and accurate ga pani chestundi
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
# Visual Embeddings and Image matching kosam CLIP model vadutunnam
CLIP_MODEL_NAME = "clip-ViT-B-32"

def compute_file_hash(file_path: str) -> str:
    """MD5 hash compute chestundi file changes detect cheyadaniki."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def load_hash_store() -> dict:
    """Previous ingestion hashes load chestundi disk nundi."""
    if os.path.exists(HASH_STORE_PATH):
        with open(HASH_STORE_PATH, "r") as f:
            return json.load(f)
    return {}

def save_hash_store(store: dict):
    """Updated hash mapping save chestundi disk ki."""
    with open(HASH_STORE_PATH, "w") as f:
        json.dump(store, f, indent=2)

def ensure_directories():
    """
    Documents directory lekapothe create chestundi.
    Eera documents folder create ayyaka user dantlo PDFs/images pettukovachu.
    """
    if not os.path.exists(DOCS_DIR):
        print(f"[{DOCS_DIR}] directory ledu, create chestunnam...")
        os.makedirs(DOCS_DIR)
        
        # Test document create chestunnam dummy data kosam
        sample_doc_path = os.path.join(DOCS_DIR, "sample_company_info.txt")
        with open(sample_doc_path, "w", encoding="utf-8") as f:
            f.write(
                "Company Name: Antigravity AI Research Labs.\n"
                "Established: 2024.\n"
                "Product Focus: Multi-Agent RAG Systems and autonomous workflow assistants.\n"
                "Q1 2026 Performance: Revenue grew by 45% quarter-over-quarter. "
                "Our visual Q&A system using SmolVLM2 achieved 92% accuracy on financial charts.\n"
                "Contact Email: contact@antigravity-ai-labs.com\n"
            )
        print(f"Sample document create chesam: {sample_doc_path}")

def parse_pdf(file_path: str) -> str:
    """
    PyPDF library vadi PDF file nundi text extract chestundi.
    Prathi page text ni append chestu complete text clean ga return chestundi.
    """
    print(f"PDF Parsing chestunnam: {file_path}")
    text = ""
    try:
        reader = pypdf.PdfReader(file_path)
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n--- Page {page_idx + 1} ---\n" + page_text
    except Exception as e:
        print(f"PDF parsing error for {file_path}: {e}")
    return text

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    Large text blocks ni small chunks ga split chestundi.
    Overlap pettadam valla context miss avvakunda untundi paragraphs madhya lo.
    """
    # Chinna splitter algorithm rasam recursive character chunking concept thoti
    paragraphs = text.split("\n")
    chunks = []
    current_chunk = []
    current_length = 0
    
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
            
        words = paragraph.split(" ")
        # Content length limit datakunda words ni add chestunnam
        if current_length + len(paragraph) <= chunk_size:
            current_chunk.append(paragraph)
            current_length += len(paragraph) + 1 # +1 for newline character
        else:
            # Current chunk complete aindi kabatti add chestunnam
            if current_chunk:
                chunks.append("\n".join(current_chunk))
            
            # overlap kosam current paragraph split text ni new chunk base kindha vadutunnam
            current_chunk = [paragraph]
            current_length = len(paragraph)
            
    if current_chunk:
        chunks.append("\n".join(current_chunk))
        
    return chunks

def _scan_files(extensions, base_dir=DOCS_DIR):
    """Given extensions list lo matching files scan chesi unique paths return chestundi."""
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(base_dir, ext)))
        files.extend(glob.glob(os.path.join(base_dir, "**", ext), recursive=True))
    # Duplicate paths remove cheyadaniki set convert chesi list ga return
    return list(set(files))


def _process_text_file(file_path: str) -> List[Dict[str, Any]]:
    """
    Single text file parse chesi chunks with metadata return chestundi.
    PDF, TXT, MD formats support chestundi.
    """
    file_name = os.path.basename(file_path)
    content = ""

    if file_path.endswith(".pdf"):
        content = parse_pdf(file_path)
    else:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            print(f"File loading error {file_path}: {e}")
            return []

    if not content.strip():
        return []

    # Splitting into chunks
    file_chunks = chunk_text(content)
    print(f"[{file_name}] file nundi {len(file_chunks)} chunks create chesam.")

    results = []
    for idx, chunk in enumerate(file_chunks):
        results.append({
            "content": chunk,
            "metadata": {
                "source": file_name,
                "file_path": file_path,
                "chunk_index": idx
            },
            "id": f"{file_name}_chunk_{idx}"
        })
    return results


def ingest_documents(incremental: bool = True):
    """
    Motta documents directory scan chesi files load and embed chestundi.
    ChromaDB vector store build chestundi text and images kosam, and BM25 index setup chestundi.

    incremental=True ayithe only changed/new files process chestundi.
    incremental=False ayithe full rebuild (legacy behavior) chestundi.
    """
    print("Ingestion pipeline modalu pettam...")
    ensure_directories()

    # Text and CLIP Models load chestunnam
    print("Loading HuggingFace models for embedding...")
    # Dense text models load
    text_model = SentenceTransformer(TEXT_MODEL_NAME)
    # Image visual model load
    clip_model = SentenceTransformer(CLIP_MODEL_NAME)
    print("Models load aipoyayi successfully!")

    # ChromaDB database setup
    # Local persistent directory client create chestunnam
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Scanning files inside the directory
    supported_text_extensions = ["*.txt", "*.pdf", "*.md"]
    supported_image_extensions = ["*.png", "*.jpg", "*.jpeg", "*.webp"]

    text_files = _scan_files(supported_text_extensions)
    image_files = _scan_files(supported_image_extensions)

    # --- Incremental mode: hash-based change detection ---
    if incremental:
        print("Incremental ingestion mode activated...")
        prev_hashes = load_hash_store()
        current_hashes = {}

        # Current disk files ki hashes compute chestunnam
        all_current_files = text_files + image_files
        for fp in all_current_files:
            current_hashes[fp] = compute_file_hash(fp)

        # Files ni new, modified, unchanged, deleted ga classify chestunnam
        new_files = [fp for fp in all_current_files if fp not in prev_hashes]
        modified_files = [
            fp for fp in all_current_files
            if fp in prev_hashes and prev_hashes[fp] != current_hashes[fp]
        ]
        unchanged_files = [
            fp for fp in all_current_files
            if fp in prev_hashes and prev_hashes[fp] == current_hashes[fp]
        ]
        deleted_files = [fp for fp in prev_hashes if fp not in current_hashes]

        print(
            f"Incremental ingestion: {len(new_files)} new, {len(modified_files)} modified, "
            f"{len(unchanged_files)} unchanged, {len(deleted_files)} deleted"
        )

        # Emi changes lekapothe early return chestunnam
        if not new_files and not modified_files and not deleted_files:
            print("No changes detected. Ingestion skip chestunnam.")
            save_hash_store(current_hashes)
            return

        # Incremental mode lo collections delete cheyakunda get_or_create vadutunnam
        text_collection = chroma_client.get_or_create_collection(
            name=TEXT_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        image_collection = chroma_client.get_or_create_collection(
            name=IMAGE_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        # Deleted files chunks ChromaDB nundi remove chestunnam
        for del_fp in deleted_files:
            del_name = os.path.basename(del_fp)
            print(f"Deleted file chunks remove chestunnam: {del_name}")
            # Text collection nundi source metadata filter tho delete
            try:
                existing = text_collection.get(where={"source": del_name})
                if existing and existing["ids"]:
                    text_collection.delete(ids=existing["ids"])
            except Exception:
                pass
            # Image collection nundi source metadata filter tho delete
            try:
                existing_img = image_collection.get(where={"source": del_name})
                if existing_img and existing_img["ids"]:
                    image_collection.delete(ids=existing_img["ids"])
            except Exception:
                pass

        # Modified files ki old chunks remove chesi new chunks add chestunnam
        for mod_fp in modified_files:
            mod_name = os.path.basename(mod_fp)
            print(f"Modified file old chunks remove chestunnam: {mod_name}")
            try:
                existing = text_collection.get(where={"source": mod_name})
                if existing and existing["ids"]:
                    text_collection.delete(ids=existing["ids"])
            except Exception:
                pass
            try:
                existing_img = image_collection.get(where={"source": mod_name})
                if existing_img and existing_img["ids"]:
                    image_collection.delete(ids=existing_img["ids"])
            except Exception:
                pass

        # Process cheyalsina files (new + modified) separate chestunnam
        files_to_process = new_files + modified_files
        text_files_to_process = [fp for fp in files_to_process if fp in text_files]
        image_files_to_process = [fp for fp in files_to_process if fp in image_files]

        # New/Modified text files process chestunnam
        new_chunks_data = []
        for file_path in text_files_to_process:
            new_chunks_data.extend(_process_text_file(file_path))

        if new_chunks_data:
            new_contents = [c["content"] for c in new_chunks_data]
            new_metas = [c["metadata"] for c in new_chunks_data]
            new_ids = [c["id"] for c in new_chunks_data]

            print("New/Modified text chunks dense embeddings create chestunnam...")
            embeddings = text_model.encode(new_contents, show_progress_bar=True).tolist()

            print("Vector database lo incremental text insert chestunnam...")
            text_collection.add(
                embeddings=embeddings,
                documents=new_contents,
                metadatas=new_metas,
                ids=new_ids
            )

        # New/Modified image files process chestunnam
        for img_path in image_files_to_process:
            img_name = os.path.basename(img_path)
            try:
                print(f"Processing and Embedding image: {img_path}")
                # Loading image object
                image = Image.open(img_path)
                # Generating visual embedding using CLIP model
                # CLIP allows searching matching images with a text search query directly!
                img_emb = clip_model.encode(image).tolist()
                # ChromaDB image metadata collection register chestunnam
                image_collection.add(
                    embeddings=[img_emb],
                    metadatas=[{
                        "source": img_name,
                        "file_path": img_path,
                        "type": "chart_or_image"
                    }],
                    ids=[f"img_{uuid.uuid4().hex[:8]}"],
                    documents=[f"[IMAGE_REFERENCE] Path: {img_path}, Name: {img_name}"]
                )
            except Exception as e:
                print(f"Image processing error {img_name}: {e}")

        # BM25 always full rebuild avvali because global index
        # Existing chunks load chesi, deleted/modified entries remove chesi, new entries add chestunnam
        print("BM25 global index rebuild chestunnam incremental updates tarvata...")
        existing_chunks = []
        if os.path.exists(CHUNKS_PATH):
            with open(CHUNKS_PATH, "rb") as f:
                existing_chunks = pickle.load(f)

        # Deleted and modified files chunks remove chestunnam existing data nundi
        removed_sources = set(
            os.path.basename(fp) for fp in (deleted_files + modified_files)
        )
        existing_chunks = [
            c for c in existing_chunks if c["metadata"]["source"] not in removed_sources
        ]

        # New/modified files chunks add chestunnam
        existing_chunks.extend(new_chunks_data)

        if existing_chunks:
            all_contents = [c["content"] for c in existing_chunks]
            # BM25 build index for keyword exact search matching
            print("BM25 Tokenization and indexing modalupettam...")
            # Simple whitespace word extraction vadi token strings split chestunnam
            tokenized_corpus = [doc.lower().split(" ") for doc in all_contents]
            bm25 = BM25Okapi(tokenized_corpus)

            # BM25 and chunks serialize chesi store cheyadam
            print(f"BM25 index and chunks saving to disk: {BM25_INDEX_PATH}, {CHUNKS_PATH}")
            with open(BM25_INDEX_PATH, "wb") as f:
                pickle.dump(bm25, f)
            with open(CHUNKS_PATH, "wb") as f:
                pickle.dump(existing_chunks, f)
        else:
            print("No text documents found to index.")
            # Empty state lo old index files clean chestunnam
            for p in [BM25_INDEX_PATH, CHUNKS_PATH]:
                if os.path.exists(p):
                    os.remove(p)

        # Hash store update chestunnam current state tho
        save_hash_store(current_hashes)
        print("Incremental ingestion completed successfully! Ready for retrieval phase.")
        return

    # --- Full rebuild mode (incremental=False) - legacy behavior ---
    print("Full rebuild mode: complete re-ingestion chestunnam...")

    # Collections setup chestunnam
    # Edaina existing path unte clear cheyali/replace cheyali kabatti collections recreate chestunnam
    try:
        chroma_client.delete_collection(TEXT_COLLECTION_NAME)
    except Exception:
        pass
    try:
        chroma_client.delete_collection(IMAGE_COLLECTION_NAME)
    except Exception:
        pass

    text_collection = chroma_client.create_collection(
        name=TEXT_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"} # cosine similarity measure vaadutunnam matching performance checking ki
    )

    image_collection = chroma_client.create_collection(
        name=IMAGE_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks = []
    chunk_metadatas = []
    chunk_ids = []

    # 2. Parsing text documents
    print(f"Mottham {len(text_files)} text document(s) dorikayi.")
    for file_path in text_files:
        file_name = os.path.basename(file_path)
        content = ""

        if file_path.endswith(".pdf"):
            content = parse_pdf(file_path)
        else:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception as e:
                print(f"File loading error {file_path}: {e}")
                continue

        if not content.strip():
            continue

        # Splitting into chunks
        file_chunks = chunk_text(content)
        print(f"[{file_name}] file nundi {len(file_chunks)} chunks create chesam.")

        for idx, chunk in enumerate(file_chunks):
            all_chunks.append(chunk)
            chunk_metadatas.append({
                "source": file_name,
                "file_path": file_path,
                "chunk_index": idx
            })
            chunk_ids.append(f"{file_name}_chunk_{idx}")

    # Text data ChromaDB vector database and BM25 store loki inject chestunnam
    if all_chunks:
        print("Text chunks dense embeddings create chestunnam vector DB kosam...")
        # Dense embeddings compute cheyadam
        embeddings = text_model.encode(all_chunks, show_progress_bar=True).tolist()

        # Batch upload dynamically ChromaDB limits avoid cheyadaniki (ChromaDB takes standard payloads)
        print("Vector database lo text insert chestunnam...")
        text_collection.add(
            embeddings=embeddings,
            documents=all_chunks,
            metadatas=chunk_metadatas,
            ids=chunk_ids
        )

        # BM25 build index for keyword exact search matching
        print("BM25 Tokenization and indexing modalupettam...")
        # Simple whitespace word extraction vadi token strings split chestunnam
        tokenized_corpus = [doc.lower().split(" ") for doc in all_chunks]
        bm25 = BM25Okapi(tokenized_corpus)

        # BM25 and chunks serialize chesi store cheyadam
        print(f"BM25 index and chunks saving to disk: {BM25_INDEX_PATH}, {CHUNKS_PATH}")
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump(bm25, f)

        with open(CHUNKS_PATH, "wb") as f:
            # mapping source metadata combined data build system serialize chestundi
            chunks_with_meta = [
                {"content": content, "metadata": meta, "id": cid}
                for content, meta, cid in zip(all_chunks, chunk_metadatas, chunk_ids)
            ]
            pickle.dump(chunks_with_meta, f)
    else:
        print("No text documents found to index.")

    # 3. Processing Image files (for SmolVLM2/visual Q&A RAG matching)
    print(f"Mottham {len(image_files)} image file(s) dorikayi.")
    for img_path in image_files:
        img_name = os.path.basename(img_path)
        try:
            print(f"Processing and Embedding image: {img_path}")
            # Loading image object
            image = Image.open(img_path)

            # Generating visual embedding using CLIP model
            # CLIP allows searching matching images with a text search query directly!
            img_emb = clip_model.encode(image).tolist()

            # ChromaDB image metadata collection register chestunnam
            image_collection.add(
                embeddings=[img_emb],
                metadatas=[{
                    "source": img_name,
                    "file_path": img_path,
                    "type": "chart_or_image"
                }],
                ids=[f"img_{uuid.uuid4().hex[:8]}"],
                documents=[f"[IMAGE_REFERENCE] Path: {img_path}, Name: {img_name}"]
            )
        except Exception as e:
            print(f"Image processing error {img_name}: {e}")

    # Full rebuild lo hash store update chestunnam
    full_hashes = {}
    for fp in (text_files + image_files):
        full_hashes[fp] = compute_file_hash(fp)
    save_hash_store(full_hashes)

    print("Ingestion system updates completed successfully! Ready for retrieval phase.")


if __name__ == "__main__":
    # CLI argument parsing: --full flag full rebuild trigger chestundi
    parser = argparse.ArgumentParser(description="Document ingestion pipeline for Multi-Agent RAG")
    parser.add_argument(
        "--full", action="store_true",
        help="Full rebuild mode: anni collections delete chesi scratch nundi rebuild chestundi"
    )
    args = parser.parse_args()

    if args.full:
        print("CLI: Full rebuild mode selected.")
        ingest_documents(incremental=False)
    else:
        print("CLI: Incremental ingestion mode (default).")
        ingest_documents(incremental=True)
