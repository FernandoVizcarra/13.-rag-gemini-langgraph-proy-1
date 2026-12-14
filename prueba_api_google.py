import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# 1. Verificar que el .env se leyó correctamente
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("ERROR: No se encontró GOOGLE_API_KEY en el archivo .env")
    raise SystemExit(1)

print(f"API Key detectada: {api_key[:6]}...{api_key[-4:]} (longitud: {len(api_key)})")

# 2. Probar la conexión enviando un "Hola"
try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
    )
    print("Enviando 'Hola' a Gemini API...")
    respuesta = llm.invoke("Hola")
    print("\nConexión exitosa. Respuesta de Gemini:")
    print(respuesta.content)
except Exception as e:
    print(f"\nFALLO EN LA CONEXIÓN ({type(e).__name__}):")
    print(e)