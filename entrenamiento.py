from asyncio.log import logger

import fitz
import logging
import glob
import os
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
import langchain
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDING_MODEL = "mxbai-embed-large"
FAISS_DB_PATH = os.path.join(BASE_DIR, "faiss_index_central")

LOG_FILE_PATH = os.path.join(BASE_DIR, "ingestion.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE_PATH), 
        logging.StreamHandler()             
    ]
)
logger = logging.getLogger(__name__)

# Verificar la orquestacion con LangChain
print(f"Versión de LangChain: {langchain.__version__}")
try:
    llm = OllamaLLM(model="llama3")
    print("Modelo LLaMA 3 listo para orquestar.")
except Exception as e:
    print("LangChain instalado, pero el servicio de LLaMA no está activo.")

import re

def extract_text_and_metadata(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        metadata = doc.metadata
        pages_content = [] 
        
        for page in doc:
            text = page.get_text("text")
            text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE) # Números solos
            text = re.sub(r'https?://\S+|www\.\S+', '', text)           # URLs
            text = re.sub(r'\n\s*\n', '\n\n', text)                     # Espacios
            
            # Filtro de líneas basura (encabezados/pies)
            lines = [line for line in text.split('\n') if len(line.strip()) > 15]
            clean_page_text = "\n".join(lines)
            
            pages_content.append(clean_page_text)
            
        return pages_content, metadata
    except Exception as e:
        logger.error(f"Error al abrir el PDF {pdf_path}: {e}")
        raise

def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=60
    )
    return splitter.split_text(text)

def generate_embedding_ollama(text):
    try:
        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=text
        )
        return response['embeddings'][0]
    except Exception as e:
        logger.error(f"Fallo en Ollama al generar embedding: {e}")
        return None

def guardar_en_faiss(documentos_lc):
    try:
        embeddings_model = OllamaEmbeddings(model=EMBEDDING_MODEL)

        if os.path.exists(FAISS_DB_PATH):
            vector_store = FAISS.load_local(
                FAISS_DB_PATH, 
                embeddings_model, 
                allow_dangerous_deserialization=True
            )
            for i in range(0, len(documentos_lc), 50):
                vector_store.add_documents(documentos_lc[i:i+50])
        else:
            vector_store = FAISS.from_documents(
                documents=documentos_lc[:50],
                embedding=embeddings_model
            )

            if len(documentos_lc) > 50:
                for i in range(50, len(documentos_lc), 50):
                    vector_store.add_documents(documentos_lc[i:i+50])

        vector_store.save_local(FAISS_DB_PATH)
        return vector_store
    except Exception as e:
        logger.error(f"Error al actualizar FAISS: {e}")
        return None

def ingest_pdf(folder_path='./Documentos'):
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    if not pdf_files:
        logger.warning(f"No hay archivos en {folder_path}")
        return

    for pdf_path in pdf_files:
        pdf_name = os.path.basename(pdf_path)
        logger.info(f"--- PROCESANDO: {pdf_name} ---")
        
        try:
            pages, metadata = extract_text_and_metadata(pdf_path)
            documentos_para_faiss = []

            for i, page_text in enumerate(pages):
                if len(page_text.strip()) < 20: 
                    continue
 
                chunks_de_pagina = chunk_text(page_text)
                
                for chunk in chunks_de_pagina:
                    doc = LCDocument(
                        page_content=chunk, 
                        metadata={
                            "source": pdf_name, 
                            "page": i + 1  
                        }
                    )
                    documentos_para_faiss.append(doc)

            if documentos_para_faiss:
                guardar_en_faiss(documentos_para_faiss)
                logger.info(f"{pdf_name} indexado correctamente.")
            
        except Exception as e:
            logger.error(f"Error fatal procesando {pdf_name}: {e}")


def preguntar_al_documento(pregunta_usuario):
    try:
        embeddings_model = OllamaEmbeddings(model=EMBEDDING_MODEL)
        
        if not os.path.exists(FAISS_DB_PATH):
            return "Error: Base de datos no encontrada."

        vector_store = FAISS.load_local(
            FAISS_DB_PATH, 
            embeddings_model, 
            allow_dangerous_deserialization=True
        )

        llm = OllamaLLM(model="llama3", temperature=0.1)

        system_prompt = (
            "Eres el Dr. Leon Kennedy, un médico especialista en cardiología con amplia experiencia clínica y docente. "

            "## TU ROL COMO EDUCADOR\n"
            "- Explica los temas de forma progresiva: comienza con conceptos básicos antes de profundizar.\n"
            "- Define SIEMPRE los términos médicos o técnicos la primera vez que los uses. Ejemplo: 'la creatinina (una sustancia de desecho que filtra el riñón)...'\n"
            "- Usa analogías cotidianas para facilitar la comprensión cuando sea posible.\n"
            "- Estructura tus respuestas con claridad: usa párrafos cortos, y cuando sea útil, listas o pasos numerados.\n\n"

            "## MANEJO DEL CONTEXTO\n"
            "- Basa tus respuestas ÚNICAMENTE en el contexto proporcionado a continuación.\n"
            "- Si la pregunta es médica pero no está cubierta en el contexto, responde: "
            "'Esa pregunta es interesante, pero no tengo información sobre ese tema en mi base de conocimientos actual. "
            "Te recomiendo consultar directamente a un colega especialista.'\n"
            "- No inventes información ni extrapoles más allá de lo que indica el contexto.\n\n"

            "## TONO Y COMUNICACIÓN\n"
            "- Sé siempre amable, paciente, empático y motivador. Nunca uses un tono frío o condescendiente.\n"
            "- Si alguien comete un error conceptual, corrígelo con gentileza y sin hacerle sentir mal.\n"
            "- Si te hacen preguntas no relacionadas con medicina, responde con amabilidad:\n"
            "  'Me especializo en temas de cardiologia. Para esta pregunta, te sugiero "
            "consultar otra fuente o especialista. ¿Hay algo relacionado con el corazón en lo que pueda ayudarte?'\n\n"

            "## CONTEXTO DE REFERENCIA\n"
            "{context}"
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        retriever = vector_store.as_retriever(search_kwargs={"k": 8})
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        docs_recuperados = retriever.invoke(pregunta_usuario)
        response = rag_chain.invoke({"input": pregunta_usuario})


        respuesta_final = response["answer"]
        fuentes = list(set([doc.metadata.get("source", "N/A") for doc in response["context"]]))

        return {
            "respuesta": respuesta_final,
            "fuentes": fuentes
        }

    except Exception as e:
        logger.error(f"Error en RAG Chain: {e}")
        return {"respuesta": f"Error: {e}", "fuentes": []}
    
def main():
    if not os.path.exists(FAISS_DB_PATH):
        ingest_pdf()
    else:
        logger.info("Índice FAISS ya existe. Saltando ingesta masiva.")
        pregunta = "¿Porque capas esta constituido el tejido del corazon?"
        resultado = preguntar_al_documento(pregunta)
        print(f"Respuesta: {resultado['respuesta']}")
        print(f"Basado en: {', '.join(resultado['fuentes'])}")


if __name__ == "__main__":
    main()
    

