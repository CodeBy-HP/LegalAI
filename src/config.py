import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "adaptive-rag-chatbot/1.0")


@dataclass
class Settings:
    azure_openai_api_key: str
    azure_openai_endpoint: str
    azure_openai_api_version: str
    azure_chat_deployment: str
    embedding_model: str
    retrieval_k: int
    chunk_size: int
    chunk_overlap: int
    max_rewrites: int
    max_regens: int
    legal_pdf_dir: str
    index_map_path: str
    force_reingest: bool
    pinecone_index_prefix: str
    pinecone_api_key: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_dimension: int
    pinecone_metric: str
    pinecone_namespace: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            azure_openai_api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            azure_openai_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            azure_chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            retrieval_k=int(os.getenv("RETRIEVAL_K", "4")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            max_rewrites=int(os.getenv("MAX_REWRITES", "2")),
            max_regens=int(os.getenv("MAX_REGENS", "2")),
            legal_pdf_dir=os.getenv("LEGAL_PDF_DIR", "data/legal_pdfs"),
            index_map_path=os.getenv("INDEX_MAP_PATH", "data/legal_index_map.json"),
            force_reingest=os.getenv("FORCE_REINGEST", "false").lower()
            in {"1", "true", "yes"},
            pinecone_index_prefix=os.getenv("PINECONE_INDEX_PREFIX", "legal"),
            pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
            pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
            pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
            pinecone_dimension=int(os.getenv("PINECONE_DIMENSION", "384")),
            pinecone_metric=os.getenv("PINECONE_METRIC", "cosine"),
            pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "default"),
        )

    def validate(self) -> None:
        missing = []
        if not self.azure_openai_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.azure_openai_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_openai_api_version:
            missing.append("AZURE_OPENAI_API_VERSION")
        if not self.azure_chat_deployment:
            missing.append("AZURE_OPENAI_CHAT_DEPLOYMENT")
        if not self.pinecone_api_key:
            missing.append("PINECONE_API_KEY")
        if missing:
            raise ValueError(f"Missing environment variables: {', '.join(missing)}")
