from typing import List, Dict, Any, Optional
from pymilvus import MilvusClient, DataType
from app.config.config import settings

class VectorStoreConnection:
    def __init__(self):
        # Initializes MilvusClient. Support Milvus Lite (local file) or Standalone Server
        self.collection_name = settings.MILVUS_COLLECTION_NAME
        try:
            self.client = MilvusClient(
                uri=settings.MILVUS_ADDRESS,
                token=settings.MILVUS_TOKEN
            )
            self.create_collection_if_not_exists()
            print(f"Milvus client connected to {settings.MILVUS_ADDRESS}.")
        except Exception as e:
            print(f"[Warning] Failed to connect to Milvus: {e}")
            self.client = None

    def create_collection_if_not_exists(self, vector_dim: int = 384):
        """Creates the candidate collection with index and schema configuration."""
        if not self.client:
            return

        try:
            if self.client.has_collection(self.collection_name):
                try:
                    self.client.load_collection(self.collection_name)
                except Exception:
                    pass
                return

            # 1. Create Milvus Schema structure
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, max_length=128, is_primary=True)
            schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=vector_dim)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="candidate_id", datatype=DataType.VARCHAR, max_length=128)
            schema.add_field(field_name="doc_type", datatype=DataType.VARCHAR, max_length=64)
            schema.add_field(field_name="experience", datatype=DataType.FLOAT)
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=128)
            schema.add_field(field_name="parent_text", datatype=DataType.VARCHAR, max_length=65535)

            # 2. Configure Index parameters (HNSW is optimized for local queries)
            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200}
            )

            # 3. Build the collection
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params
            )
            self.client.load_collection(self.collection_name)
            print(f"Milvus collection '{self.collection_name}' successfully created and loaded.")
        except Exception as e:
            print(f"Error initializing Milvus collection: {e}")

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Upserts embedded chunks into Milvus collection."""
        if not self.client or not chunks or not embeddings:
            return

        try:
            data = []
            for chunk, vector in zip(chunks, embeddings):
                # Ensure fields conform to Milvus schema requirements
                data.append({
                    "id": chunk["chunk_id"],
                    "embedding": vector,
                    "text": chunk["content"],
                    "candidate_id": str(chunk["metadata"].get("candidate_id", "unknown")),
                    "doc_type": chunk["metadata"].get("doc_type", "resume"),
                    "experience": float(chunk["metadata"].get("experience", 0.0)),
                    "parent_id": str(chunk["metadata"].get("parent_id", "")),
                    "parent_text": str(chunk["metadata"].get("parent_text", ""))
                })

            self.client.insert(
                collection_name=self.collection_name,
                data=data
            )
            self.client.load_collection(self.collection_name)
        except Exception as e:
            print(f"Error inserting chunks into Milvus: {e}")

    def search(self, query_vector: List[float], limit: int = 20, filter_expr: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Performs similarity vector search on Milvus.
        Optionally accepts a boolean filter expression (e.g. "experience > 2 and doc_type == 'resume'").
        """
        if not self.client:
            return []

        try:
            self.client.load_collection(self.collection_name)
            # Query Milvus collection
            res = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=limit,
                output_fields=["text", "candidate_id", "doc_type", "experience", "parent_id", "parent_text"],
                filter=filter_expr
            )

            output = []
            if res and len(res) > 0:
                for hit in res[0]:
                    entity = hit.get("entity", {})
                    output.append({
                        "score": hit.get("distance", 0.0),
                        "id": hit.get("id"),
                        "content": entity.get("text", ""),
                        "metadata": {
                            "candidate_id": entity.get("candidate_id"),
                            "doc_type": entity.get("doc_type"),
                            "experience": entity.get("experience"),
                            "parent_id": entity.get("parent_id", ""),
                            "parent_text": entity.get("parent_text", "")
                        }
                    })
            return output
        except Exception as e:
            print(f"Error performing Milvus similarity search: {e}")
            return []

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Queries database entries to list distinct candidate ids and document types indexed."""
        if not self.client:
            return []

        try:
            res = self.client.query(
                collection_name=self.collection_name,
                filter="id != ''",
                output_fields=["candidate_id", "doc_type"],
                limit=100
            )
            # Find unique candidate_id combinations
            seen = set()
            docs = []
            for item in res:
                cid = item.get("candidate_id")
                dtype = item.get("doc_type")
                key = f"{cid}:{dtype}"
                if key not in seen:
                    seen.add(key)
                    docs.append({
                        "candidate_id": cid,
                        "doc_type": dtype
                    })
            return docs
        except Exception as e:
            print(f"Error querying Milvus: {e}")
            return []
