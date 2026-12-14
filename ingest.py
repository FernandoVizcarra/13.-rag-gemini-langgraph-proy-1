from pathlib import Path
import time
import shutil

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"

BATCH_SIZE = 80       # Debajo del límite gratuito de 100/minuto
PAUSE_SECONDS = 65    # Espera entre lotes para reiniciar la ventana de 1 minuto

def main():
    print(f"1. Cargando PDFs desde {DOCS_DIR}...")
    loader = DirectoryLoader(str(DOCS_DIR), glob="**/*.pdf", loader_cls=PyPDFLoader)
    documentos = loader.load()

    if not documentos:
        print(f"No se encontraron PDFs en {DOCS_DIR}. Agrega al menos uno.")
        return

    print(f"   Páginas cargadas: {len(documentos)}")

    print("2. Dividiendo texto en chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documentos)
    total = len(chunks)
    print(f"   Chunks generados: {len(chunks)}")

    # limpia cualquier índice anterior o incompleto
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)


    print("3. Generando embeddings y guardando en ChromaDB...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    vectorstore = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
    )

    total_lotes = (total + BATCH_SIZE - 1) // BATCH_SIZE

    for idx, inicio in enumerate(range(0, total, BATCH_SIZE), start=1):
        lote = chunks[inicio : inicio + BATCH_SIZE]

        while True:
            try:
                vectorstore.add_documents(lote)
                guardados = min(inicio + BATCH_SIZE, total)
                print(f"   Lote {idx}/{total_lotes} guardado ({guardados}/{total} chunks)")
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print(f"   Límite de cuota alcanzado. Esperando {PAUSE_SECONDS}s para reintentar...")
                    time.sleep(PAUSE_SECONDS)
                else:
                    raise

        if idx < total_lotes:
            print(f"   Pausando {PAUSE_SECONDS}s antes del siguiente lote...")
            time.sleep(PAUSE_SECONDS)

    print(f"\nListo. {vectorstore._collection.count()} chunks guardados en {DB_DIR}")


if __name__ == "__main__":
    main()