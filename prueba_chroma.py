from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_DIR = BASE_DIR / "chroma_db"

if not DB_DIR.exists():
    print(f"ERROR: No existe la carpeta {DB_DIR}. Ejecuta primero ingest.py.")
    raise SystemExit(1)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = Chroma(
    persist_directory=str(DB_DIR),
    embedding_function=embeddings,
)

# 1. Conteo total de chunks guardados
total_chunks = vectorstore._collection.count()
print(f"Total de chunks en ChromaDB: {total_chunks}")

if total_chunks == 0:
    print("La base vectorial está vacía. Revisa si tus PDFs tienen texto seleccionable.")
    raise SystemExit(1)

# 2. Verificar que estén ambos PDFs y cuántos chunks aportó cada uno
metadatas = vectorstore.get(include=["metadatas"])["metadatas"]
conteo_por_archivo = Counter(
    Path(m.get("source", "desconocido")).name for m in metadatas
)
print("\nChunks indexados por archivo:")
for archivo, cantidad in conteo_por_archivo.items():
    print(f"  - {archivo}: {cantidad} chunks")

# 3. Verificar que existan vectores numéricos reales y texto legible
muestra = vectorstore.get(limit=1, include=["embeddings", "documents", "metadatas"])
vector = muestra["embeddings"][0]
texto = muestra["documents"][0]

print(f"\nDimensión del vector (embedding): {len(vector)}")
print(f"Primeros 5 valores del vector: {[round(float(v), 4) for v in vector[:5]]}")
print(f"Muestra de texto del primer chunk:\n  {texto[:200]!r}...")

# 4. Prueba de búsqueda semántica directa (sin usar el LLM de chat)
consulta = input("\nEscribe una palabra o pregunta de prueba sobre tus PDFs: ").strip()
if consulta:
    resultados = vectorstore.similarity_search_with_score(consulta, k=3)
    print(f"\nTop {len(resultados)} resultados encontrados:")
    for i, (doc, score) in enumerate(resultados, 1):
        fuente = Path(doc.metadata.get("source", "?")).name
        pagina = doc.metadata.get("page", "?")
        print(f"\n[{i}] {fuente} (pág. {pagina}) | distancia: {score:.4f}")
        print(f"    {doc.page_content[:200]}...")