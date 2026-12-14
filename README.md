# Agente RAG con Gemini + LangGraph + ChromaDB

Asistente de consola que responde preguntas sobre tus propios PDFs. Indexa los documentos de la carpeta `docs/` en una base vectorial local (ChromaDB) usando embeddings de Gemini, y un agente de LangChain/LangGraph decide cuándo buscar en ellos para responder citando fuente y página.

```
docs/*.pdf ──► ingest.py ──► chroma_db/ ──► agent.py (Gemini + herramienta RAG + memoria)
```

## Características

- **RAG con herramienta**: el agente usa `buscar_en_documentos` solo cuando la pregunta trata sobre tus archivos; para saludos o preguntas generales responde directo.
- **Citas**: cada fragmento recuperado incluye nombre del PDF y número de página.
- **Memoria conversacional** dentro de la sesión (`InMemorySaver` de LangGraph).
- **Ingesta respetando la cuota gratuita** de la API de Gemini: lotes de 80 chunks con pausas y reintento automático ante errores `429 / RESOURCE_EXHAUSTED`.
- Responde en español y dice claramente cuando la información no está en los documentos.

## Estructura

| Archivo | Para qué sirve |
|---|---|
| [ingest.py](ingest.py) | Carga los PDFs de `docs/`, los divide en chunks y genera la base vectorial en `chroma_db/` (la borra y recrea en cada ejecución). |
| [agent.py](agent.py) | Agente interactivo de chat que consulta la base vectorial. |
| [prueba_api_google.py](prueba_api_google.py) | Verifica que la API key se lee del `.env` y que Gemini responde. |
| [prueba_chroma.py](prueba_chroma.py) | Inspecciona la base vectorial: total de chunks, chunks por archivo, dimensión de los vectores y una búsqueda semántica de prueba. |
| `docs/` | Coloca aquí tus PDFs (se buscan de forma recursiva). |
| `chroma_db/` | Base vectorial generada por `ingest.py`. |

## Requisitos

- Python 3.10+
- Una API key de Google AI Studio: <https://aistudio.google.com/apikey>

## Instalación

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

[requirements.txt](requirements.txt) fija las versiones con las que se probó el proyecto.

Crea un archivo `.env` en la raíz del proyecto:

```env
GOOGLE_API_KEY=tu_api_key_aqui
```

> No subas el `.env` ni `chroma_db/` a un repositorio público.

## Uso

**1. Comprobar la conexión con Gemini** (opcional)

```bash
python prueba_api_google.py
```

**2. Añadir PDFs e indexarlos**

Copia tus PDFs en `docs/` y ejecuta:

```bash
python ingest.py
```

Con la cuota gratuita, cada lote de 80 chunks va seguido de una pausa de 65 s, así que documentos grandes pueden tardar varios minutos. Vuelve a ejecutarlo cada vez que agregues, cambies o borres PDFs.

**3. Verificar el índice** (opcional)

```bash
python prueba_chroma.py
```

**4. Chatear con tus documentos**

```bash
python agent.py
```

```
Agente RAG listo. Escribe 'salir' para terminar.

Tú: ¿Qué recomienda el autor sobre la diversificación?
  [Herramienta usada: buscar_en_documentos -> {'consulta': 'recomendaciones diversificación'}]

Agente: Según El-Inversor-Conservador-Carlos-Santiso.pdf (pág. 42), ...
```

Escribe `salir`, `exit` o `quit` para terminar. La memoria de la conversación se pierde al cerrar el programa.

## Configuración

| Parámetro | Dónde | Valor actual |
|---|---|---|
| Modelo de chat | `agent.py`, `prueba_api_google.py` | `gemini-3.5-flash-lite`, `temperature=0` |
| Modelo de embeddings | `ingest.py`, `agent.py`, `prueba_chroma.py` | `gemini-embedding-001` |
| Tamaño / solapamiento de chunk | `ingest.py` | `1000` / `200` caracteres |
| Fragmentos recuperados por consulta | `agent.py` (`search_kwargs`) | `k=4` |
| Lote y pausa de ingesta | `ingest.py` (`BATCH_SIZE`, `PAUSE_SECONDS`) | `80` chunks / `65` s |
| Prompt del sistema | `agent.py` (`system_prompt`) | Asistente técnico en español que cita fuentes |

Si cambias el modelo de embeddings, vuelve a ejecutar `ingest.py`: los vectores de modelos distintos no son compatibles.

## Solución de problemas

- **`No se encontró GOOGLE_API_KEY`**: revisa que `.env` esté en la raíz del proyecto y que la variable se llame exactamente `GOOGLE_API_KEY`.
- **`No se encontraron PDFs`**: asegúrate de que los archivos estén en `docs/` con extensión `.pdf`.
- **La base vectorial está vacía o las respuestas no encuentran nada**: el PDF probablemente es escaneado (imágenes sin texto). Pásalo antes por OCR.
- **Errores 429 / `RESOURCE_EXHAUSTED`**: `ingest.py` reintenta solo; si ocurre en `agent.py`, espera un minuto o reduce el uso.
- **El agente responde sin buscar en los documentos**: formula la pregunta mencionando explícitamente "mis documentos" o el tema del PDF.
