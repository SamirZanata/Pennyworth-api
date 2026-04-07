import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip().strip(
    '"'
).strip("'")

if not api_key:
    raise SystemExit("❌ Defina GOOGLE_API_KEY (ou GEMINI_API_KEY) no .env da raiz do projeto.")

client = genai.Client(api_key=api_key)

print("--- Todos os Modelos Visíveis na sua Chave ---")
try:
    for model in client.models.list():
        # Listamos apenas o nome e o display_name para evitar erros de atributo
        print(f"✅ {model.name}")
except Exception as e:
    print(f"❌ Erro crítico: {e}")
