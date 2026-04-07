import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ Erro: GOOGLE_API_KEY não está no seu .env")
else:
    try:
        genai.configure(api_key=api_key)
        print("--- Modelos de Embedding Disponíveis ---")
        for m in genai.list_models():
            if "embedContent" in m.supported_generation_methods:
                print(f"✅ {m.name}")
    except Exception as e:
        print(f"❌ Erro na API: {e}")
