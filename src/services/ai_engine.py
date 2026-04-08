import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Raiz do repositório (src/services -> parents[2])
_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env", override=True)


def _google_api_key() -> str:
    raw = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    return raw.strip().strip('"').strip("'")


class AIEngine:
    def __init__(self):
        api_key = _google_api_key()

        if not api_key:
            raise ValueError(
                "❌ GOOGLE_API_KEY (ou GEMINI_API_KEY) ausente em "
                f"{_ROOT / '.env'} ou vazia após trim."
            )

        embedding_model = os.getenv(
            "GOOGLE_GENAI_EMBEDDING_MODEL", "models/gemini-embedding-001"
        ).strip()
        # Documento (gravar) vs consulta (buscar): misturar task_type degrada similaridade L2.
        self._embeddings_document = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=api_key,
            task_type="retrieval_document",
        )
        self._embeddings_query = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=api_key,
            task_type="retrieval_query",
        )

        # Free tier quotas vary by model/region; 429 RESOURCE_EXHAUSTED → troque no .env.
        chat_model = os.getenv("GOOGLE_GENAI_CHAT_MODEL", "gemini-2.5-flash").strip()
        self.llm = ChatGoogleGenerativeAI(
            model=chat_model, google_api_key=api_key, temperature=0
        )

    # ESTE MÉTODO PRECISA ESTAR IDENTADO AQUI (DENTRO DA CLASSE)
    def get_embedding(self, text: str, *, for_query: bool = False) -> List[float]:
        """for_query=True para buscas; False ao indexar memórias (alinhado ao Gemini retrieval_*)."""
        engine = self._embeddings_query if for_query else self._embeddings_document
        try:
            vector = engine.embed_query(text)
            return vector[:768]
        except Exception as e:
            print(f"❌ Erro ao gerar embedding: {e}")
            return []
