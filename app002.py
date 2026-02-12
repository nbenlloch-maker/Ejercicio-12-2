import streamlit as st
import os
import tempfile
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough

# --- Configuración de la Página ---
st.set_page_config(page_title="RAG Asistente - Soporte al Cliente", page_icon="🤖")

st.title("🤖 Asistente de Soporte con RAG")
st.markdown("""
Sube un manual en PDF (ej. *safebank-manual.pdf*) y haz preguntas sobre él. 
Esta app usa Llama 3 via Groq y Embeddings de HuggingFace.
""")

# --- Sidebar: Configuración ---
with st.sidebar:
    st.header("Configuración")
    api_key = st.text_input("Introduce tu Groq API Key", type="password")
    
    # Selección de modelo (basado en tu notebook)
    model_option = st.selectbox(
        "Modelo LLM",
        ("llama-3.3-70b-versatile", "llama3-70b-8192", "mixtral-8x7b-32768")
    )
    
    temperature = st.slider("Temperatura", 0.0, 1.0, 0.7)
    
    st.divider()
    
    # Carga de Archivos
    uploaded_file = st.file_uploader("Sube tu documento PDF", type=["pdf"])

# --- Funciones Helper ---

@st.cache_resource
def get_embedding_model():
    """Carga el modelo de embeddings y lo guarda en caché para no recargarlo."""
    # Usamos el modelo definido en tu notebook
    model_name = "BAAI/bge-large-en-v1.5"
    return HuggingFaceEmbeddings(model_name=model_name)

def process_pdf(uploaded_file):
    """Procesa el PDF subido: lo guarda temp, carga, divide y vectoriza."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    loader = PyMuPDFLoader(tmp_file_path)
    docs = loader.load()
    
    # Limpieza del archivo temporal
    os.remove(tmp_file_path)
    
    # Splitter según tu notebook
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    
    return chunks

def create_vectorstore(chunks, embeddings):
    """Crea la base de datos vectorial FAISS."""
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def clean_response(text):
    """Limpia etiquetas de pensamiento si el modelo las genera (DeepSeek/R1 style)."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()

# --- Lógica Principal ---

if not api_key:
    st.warning("⚠️ Por favor, introduce tu API Key de Groq en la barra lateral para continuar.")
    st.stop()

# Inicializar estado de la sesión
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Procesar documento si se sube uno nuevo
if uploaded_file and st.session_state.vectorstore is None:
    with st.spinner("Procesando documento e indexando... (esto puede tardar un poco la primera vez)"):
        try:
            embeddings = get_embedding_model()
            chunks = process_pdf(uploaded_file)
            st.session_state.vectorstore = create_vectorstore(chunks, embeddings)
            st.success(f"Documento procesado: {len(chunks)} fragmentos generados.")
        except Exception as e:
            st.error(f"Error procesando el documento: {e}")

# Botón para limpiar chat y vectorstore
if st.sidebar.button("Reiniciar Chat y Documentos"):
    st.session_state.vectorstore = None
    st.session_state.messages = []
    st.rerun()

# --- Chat Interface ---

# Mostrar historial de chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input del usuario
if prompt := st.chat_input("Haz una pregunta sobre el documento..."):
    # Agregar mensaje del usuario al historial
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generar respuesta
    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            st.error("⚠️ Por favor sube un documento PDF primero para usar el modo RAG.")
            response_text = "Necesito un documento para responderte."
        else:
            message_placeholder = st.empty()
            
            # Configurar LLM
            llm = ChatGroq(
                groq_api_key=api_key,
                model_name=model_option,
                temperature=temperature
            )
            
            # Configurar Retriever
            retriever = st.session_state.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 6}
            )
            
            # Template mejorado (del final de tu notebook)
            system_prompt = """You are a helpful virtual assistant answering general questions about a company's services.
            Use the following bits of retrieved context to answer the question.
            If you don't know the answer, just say you don't know. Keep your answer concise. 
            
            Context: {context}"""
            
            qa_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    ("human", "Question: {input}"),
                ]
            )
            
            # Crear cadena
            chain = (
                {"context": retriever, "input": RunnablePassthrough()}
                | qa_prompt
                | llm
                | StrOutputParser()
            )
            
            try:
                full_response = chain.invoke(prompt)
                cleaned_response = clean_response(full_response)
                message_placeholder.markdown(cleaned_response)
                response_text = cleaned_response
            except Exception as e:
                st.error(f"Error al conectar con Groq: {e}")
                response_text = "Lo siento, hubo un error al generar la respuesta."

    # Guardar respuesta del asistente en el historial
    st.session_state.messages.append({"role": "assistant", "content": response_text})