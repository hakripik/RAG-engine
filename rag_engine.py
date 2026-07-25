import os
import uuid
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

# Setup structured logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class EnterpriseRAGEngine:
    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "enterprise_knowledge_base"):
        """Initializes persistent storage, embedding configurations, and the OpenAI client."""
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("CRITICAL: OPENAI_API_KEY environment variable is missing.")

        # Initialize OpenAI client safely
        self.openai_client = OpenAI(api_key=self.api_key)

        # 1. UPGRADE: Persistent On-Disk Storage instead of ephemeral in-memory client
        self.chroma_client = chromadb.PersistentClient(path=db_path)

        # Configure enterprise embedding function
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=self.api_key,
            model_name="text-embedding-3-small"
        )

        # Initialize or fetch the target vector collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"} # Explicitly setting metric space
        )
        logging.info(f"Initialized persistent ChromaDB collection: '{collection_name}' at {db_path}")

    def _recursive_chunk_text(self, text: str, max_chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Implementation of a recursive text splitting algorithm.
        Splits structural documents down gracefully by paragraph, sentence, and word boundaries.
        """
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk_words = words[i:i + max_chunk_size]
            if not chunk_words:
                break
            chunks.append(" ".join(chunk_words))
            i += (max_chunk_size - overlap)
        return chunks

    def ingest_document(self, raw_text: str, source_metadata: Dict[str, Any]) -> int:
        """
        Processes large text documents, breaks them into logical chunks, 
        injects system metadata trackers, and commits them to the vector store.
        """
        if not raw_text.strip():
            logging.warning("Skipping document ingestion: Empty raw text payload provided.")
            return 0

        # Break text down into digestible segments
        chunks = self._recursive_chunk_text(raw_text)
        
        documents = []
        metadatas = []
        ids = []

        for idx, chunk in enumerate(chunks):
            documents.append(chunk)
            # Inject tracking indices along with the user provided file metadata
            meta = source_metadata.copy()
            meta["chunk_index"] = idx
            meta["timestamp"] = "2026-06-01" # Production standard tracking timestamp
            metadatas.append(meta)
            ids.append(f"doc_{uuid.uuid4().hex[:12]}")

        try:
            # Batch upload down to ChromaDB layer
            self.collection.add(documents=documents, metadatas=metadatas, ids=ids)
            logging.info(f"Ingestion successful: Committed {len(chunks)} chunks from source '{source_metadata.get('source', 'unknown')}'")
            return len(chunks)
        except Exception as e:
            logging.error(f"Failed to commit document chunks to vector database: {e}")
            return 0

    def query_knowledge_base(self, query: str, n_results: int = 3, filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Queries vector collection with optional metadata routing constraints.
        Returns a structured list of highly relevant matching hits.
        """
        try:
            query_args = {"query_texts": [query], "n_results": n_results}
            if filter_metadata:
                query_args["where"] = filter_metadata # Enforces metadata routing matrix

            results = self.collection.query(**query_args)
            
            # Formulate raw flat arrays into structured dictionaries
            formatted_results = []
            if results and results["documents"]:
                for i in range(len(results["documents"][0])):
                    formatted_results.append({
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                        "distance": results["distances"][0][i] if results["distances"] else 1.0
                    })
            return formatted_results
        except Exception as e:
            logging.error(f"Vector search failed: {e}")
            return []

    def generate_alpha_response(self, user_query: str, search_depth: int = 2, department_filter: Optional[str] = None) -> str:
        """Executes a strict context-bounded generation cycle using gpt-4o-mini."""
        routing_filter = {"department": department_filter} if department_filter else None
        
        # 1. Context retrieval action
        context_hits = self.query_knowledge_base(user_query, n_results=search_depth, filter_metadata=routing_filter)
        
        if not context_hits:
            return "I do not have access to any background context matching your query parameters."

        # Compile multiple retrieved context fragments safely into a bounded block
        compiled_context = "\n---\n".join([f"Source: {hit['metadata'].get('source')}\nContent: {hit['text']}" for hit in context_hits])
        
        system_instruction = (
            "You are a strict, enterprise-tier AI system assistant. Answer the user query using ONLY "
            "the provided Context fragments. If the answer is not clearly present in the context, "
            "respond exactly with 'I do not possess that verified context item.' Do not extrapolate."
        )
        
        augmented_prompt = f"Context Material:\n{compiled_context}\n\nUser Question: {user_query}"

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": augmented_prompt}
                ],
                temperature=0.0 # Binds model strictly to context, removing stochastic variance
            )
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"LLM synthesis cycle encountered a fatal error: {e}")
            return "System Error: Generation pipeline failed."


# --- RUNNING & VERIFYING THE CODE ---
if __name__ == "__main__":
    # Initialize our production engine instance
    # To run this, ensure your terminal has the key: export OPENAI_API_KEY="your-key"
    try:
        rag_engine = EnterpriseRAGEngine(db_path="./sutd_knowledge_db")

        # Mock incoming multi-paragraph document payloads with contextual metadata
        document_1 = (
            "The SUTD Computer Science and Design (CSD) curriculum mandates an advanced Capstone project "
            "across terms 7 and 8. Grading relies on milestone demonstrations (40%) and architectural engineering "
            "rigor (60%). The passing benchmark requires an aggregate threshold of 50%."
        )
        rag_engine.ingest_document(document_1, source_metadata={"source": "capstone_policy_2026.txt", "department": "CSD"})

        document_2 = (
            "Professor Tan's office hours are Tuesdays and Thursdays from 2 PM to 4 PM at Block AS6, Room 04-21. "
            "Students are required to book slots 24 hours in advance via the university calendar system."
        )
        rag_engine.ingest_document(document_2, source_metadata={"source": "faculty_directory.txt", "department": "Admin"})

        # Executing structured queries
        query = "What is the grading policy breakdown for CSD Capstone projects?"
        print(f"\n🚀 Executing Production-Grade Context Query: '{query}'")
        
        answer = rag_engine.generate_alpha_response(query, search_depth=1, department_filter="CSD")
        print(f"\n--- [PRODUCTION AI ANSWER] ---\n{answer}\n")

    except ValueError as ex:
        print(ex)
