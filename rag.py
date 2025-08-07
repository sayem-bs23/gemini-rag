import streamlit as st
from config.globals import SPEAKER_TYPES, initial_prompt
from langchain.prompts import PromptTemplate
from langchain.chains.question_answering import load_qa_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv
import PyPDF2
import os
import io

# Load environment variables
load_dotenv()

# Retrieve API key from environment variable
google_api_key = os.getenv("GOOGLE_API_KEY")

# Function to extract text from uploaded PDF
def extract_text_from_pdf(pdf):
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf))
    text = "\n\n".join(page.extract_text() for page in pdf_reader.pages)
    return text

# Function to initialize vector index from text
def initialize_vector_index(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=200)
    texts = text_splitter.split_text(text)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_index = Chroma.from_texts(texts, embeddings).as_retriever()
    return vector_index

# Function to get response from the model
def get_response(question):
    vector_index = st.session_state.vector_index
    docs = vector_index.get_relevant_documents(question)
    
    prompt_template = """
    Answer the question as detailed as possible from the provided context,
    make sure to provide all the details. If the answer is not in
    the provided context, just say, "The answer is not available in the context."
    Don't provide incorrect information.\n\n
    Context:\n {context}?\n
    Question:\n{question}\n
    Answer:
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=['context', 'question'])
    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3, api_key=google_api_key)
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    response = chain({"input_documents": docs, "question": question}, return_only_outputs=True)
    
    # Return both the answer and the retrieved context
    return {
        'answer': response['output_text'],
        'context': docs
    }

# Set up the Streamlit app configuration
st.set_page_config(
    page_title="RAG App",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state for chat history and PDF context
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = [initial_prompt]
if 'pdf_context' not in st.session_state:
    st.session_state.pdf_context = None

# Function to clear chat history
def clear_chat_history():
    st.session_state.chat_history = [initial_prompt]

# Sidebar configuration
with st.sidebar:
    st.title('🔍 Gemini RAG Chatbot')
    st.write('This chatbot uses the Gemini Pro API with RAG capabilities.')
    st.button('Clear Chat History', on_click=clear_chat_history, type='primary')
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"], help="Upload your PDF file here to start the analysis.")
    if uploaded_file is not None:
        st.success("PDF File Uploaded Successfully!")
        text = extract_text_from_pdf(uploaded_file.read())
        vector_index = initialize_vector_index(text)
        st.session_state.vector_index = vector_index
        st.session_state.pdf_context = text

# Main interface
st.header('Gemini Pro RAG Chatbot')
st.subheader('Upload a PDF and ask questions about its content!')

# Display the welcome prompt if chat history is only the initial prompt
if len(st.session_state.chat_history) == 1:
    with st.chat_message(SPEAKER_TYPES.BOT, avatar="🔍"):
        st.write(initial_prompt['content'])

# Get user input
prompt = st.chat_input("Ask a question about the PDF content:", key="user_input")

# Handle the user prompt and generate response
if prompt:
    # Add user prompt to chat history
    st.session_state.chat_history.append({'role': SPEAKER_TYPES.USER, 'content': prompt})
    
    # Display chat messages from the chat history
    for message in st.session_state.chat_history[1:]:
        with st.chat_message(message["role"], avatar="👤" if message['role'] == SPEAKER_TYPES.USER else "🔍"):
            st.write(message["content"])
    
    # Get the response using the QA pipeline
    with st.spinner(text='Generating response...'):
        response_data = get_response(prompt)
        response_text = response_data['answer']
        retrieved_context = response_data['context']
        st.session_state.chat_history.append({'role': SPEAKER_TYPES.BOT, 'content': response_text})
    
    # Display the bot response
    with st.chat_message(SPEAKER_TYPES.BOT, avatar="🔍"):
        st.write(response_text)
        
        # Display the retrieved context
        if retrieved_context:
            with st.expander("📄 View Retrieved Context", expanded=False):
                st.write("**Context used to generate this answer:**")
                for i, doc in enumerate(retrieved_context, 1):
                    st.markdown(f"**Document {i}:**")
                    st.text_area(
                        f"Context {i}",
                        value=doc.page_content,
                        height=150,
                        key=f"context_{i}_{len(st.session_state.chat_history)}",
                        disabled=True
                    )
                    if hasattr(doc, 'metadata') and doc.metadata:
                        st.caption(f"**Metadata:** {doc.metadata}")
                    st.divider()

# Add footer for additional information or credits
st.markdown("""
<hr>
<div style="text-align: center;">
    <small>Developed by Sayem Pasha</small>
</div>
""", unsafe_allow_html=True)
