import os
from typing import List
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()


class AIEngine:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError("❌ GOOGLE_API_KEY não encontrada no .env")

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
            task_type="retrieval_document",
        )

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash", google_api_key=api_key, temperature=0
        )

    # ESTE MÉTODO PRECISA ESTAR IDENTADO AQUI (DENTRO DA CLASSE)
    def get_embedding(self, text: str) -> List[float]:
        try:
            vector = self.embeddings.embed_query(text)
            # Garante que o vetor caiba no campo Vector(768) do Postgres
            return vector[:768]
        except Exception as e:
            print(f"❌ Erro ao gerar embedding: {e}")
            return []
