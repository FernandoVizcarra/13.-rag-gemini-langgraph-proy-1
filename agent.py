from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_DIR = BASE_DIR / "chroma_db"

# 1. Cargar la base vectorial creada con ingest.py
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = Chroma(
    persist_directory=str(DB_DIR),
    embedding_function=embeddings,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# 2. Definir la herramienta RAG
@tool
def buscar_en_documentos(consulta: str) -> str:
    """Busca información relevante en los documentos PDF cargados localmente.
    Úsala siempre que el usuario pregunte sobre el contenido de sus archivos.
    """
    docs = retriever.invoke(consulta)
    if not docs:
        return "No se encontró información relevante en los documentos."

    resultados = []
    for i, doc in enumerate(docs, 1):
        fuente = Path(doc.metadata.get("source", "desconocida")).name
        pagina = doc.metadata.get("page", "?")
        resultados.append(
            f"[Fragmento {i} | Fuente: {fuente}, pág. {pagina}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(resultados)


# 3. Configurar el modelo de Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
)

# 4. Crear el agente con memoria conversacional
agent = create_agent(
    model=llm,
    tools=[buscar_en_documentos],
    system_prompt=(
        "Eres un asistente técnico que responde en español. "
        "Si la pregunta trata sobre los documentos del usuario, usa la herramienta "
        "'buscar_en_documentos' y cita la fuente y página. "
        "Si la respuesta no está en los documentos, dilo claramente sin inventar. "
        "Para saludos o preguntas generales, responde directo sin usar la herramienta."
    ),
    checkpointer=InMemorySaver(),
)


def main():
    config = {"configurable": {"thread_id": "sesion-practica-1"}}
    print("Agente RAG listo. Escribe 'salir' para terminar.\n")

    while True:
        pregunta = input("Tú: ").strip()
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break
        if not pregunta:
            continue

        estado_previo = agent.get_state(config)
        prev_len = len(estado_previo.values.get("messages", [])) if estado_previo.values else 0

        resultado = agent.invoke(
            {"messages": [{"role": "user", "content": pregunta}]},
            config=config,
        )

        nuevos_mensajes = resultado["messages"][prev_len:]
        for msg in nuevos_mensajes:
            if getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    print(f"  [Herramienta usada: {call['name']} -> {call['args']}]")

        respuesta_final = resultado["messages"][-1]
        texto = getattr(respuesta_final, "text", respuesta_final.content)
        print(f"\nAgente: {texto}\n")


if __name__ == "__main__":
    main()