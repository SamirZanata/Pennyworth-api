from src.services.ai_engine import AIEngine


def test():
    engine = AIEngine()
    text = "Lembrar de comprar pão amanhã"
    vector = engine.get_embedding(text)

    print(f"Texto: {text}")
    print(f"Tamanho do vetor: {len(vector)}")

    if len(vector) == 768:
        print("✅ Sucesso! O vetor tem o tamanho correto para o banco de dados.")
    else:
        print(f"❌ Erro! Esperado 768, mas recebido {len(vector)}.")


if __name__ == "__main__":
    test()
