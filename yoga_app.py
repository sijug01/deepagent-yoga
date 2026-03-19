import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from tavily import TavilyClient
from typing import Literal
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent
from PyPDF2 import PdfReader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY", "")

st.set_page_config(
    page_title="Yoga AI Teacher",
    page_icon="🧘",
    layout="centered",
)

st.title("🧘 Yoga AI Teacher")
st.caption("Ask me anything about yoga poses, techniques, and benefits.")


def create_vectorstore(file_path: str):
    """Read a PDF and build a FAISS vector store from its text."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_text(text)
    embeddings = OpenAIEmbeddings()
    return FAISS.from_texts(texts, embeddings)


def get_agent(vectorstore=None):
    """Build the deep agent, optionally with a vector_search tool."""
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    def web_search(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "sports", "news", "finance"] = "general",
        include_raw_content: bool = False,
    ):
        """Search the web for up-to-date yoga information."""
        return tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )

    tools = []

    if vectorstore is not None:
        def vector_search(query: str, top_k: int = 5):
            """Search the uploaded yoga document for relevant information. Use this first for yoga-related questions."""
            docs = vectorstore.similarity_search(query, k=top_k)
            return "\n\n".join(doc.page_content for doc in docs)

        tools.append(vector_search)

    tools.append(web_search)

    system_prompt = (
        "Act as a Yoga teacher and answer the user's questions about Yoga. "
    )
    if vectorstore is not None:
        system_prompt += (
            "You have access to an uploaded yoga document via the vector_search tool. "
            "Always use vector_search first for yoga-related questions. "
            "Only use web_search if the vector store results are insufficient or the question is not covered. "
        )
    else:
        system_prompt += (
            "Use the web_search tool to find up-to-date information on Yoga poses, techniques, and benefits. "
        )
    system_prompt += "Always provide accurate and helpful information to assist the user in their Yoga practice."

    model = init_chat_model("gpt-4o")
    return create_deep_agent(model=model, tools=tools, system_prompt=system_prompt)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None

# Render existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Determine prompt source: typed input or sidebar suggestion
typed_input = st.chat_input("Ask your yoga question...")
prompt = typed_input or st.session_state.pop("pending_prompt", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    agent_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                agent = get_agent(vectorstore=st.session_state.vectorstore)
                result = agent.invoke({"messages": agent_messages})
                response = result["messages"][-1].content
            except Exception as e:
                response = f"Sorry, I encountered an error: {e}"

        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar controls
with st.sidebar:
    st.header("Options")

    # PDF upload
    st.subheader("Yoga Document")
    uploaded_file = st.file_uploader("Upload a yoga PDF", type=["pdf"])
    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.uploaded_file_name:
            with st.spinner("Building vector store..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                st.session_state.vectorstore = create_vectorstore(tmp_path)
                st.session_state.uploaded_file_name = uploaded_file.name
                os.unlink(tmp_path)
            st.success(f"Loaded: {uploaded_file.name}")
    elif st.session_state.vectorstore is not None:
        st.info(f"Active doc: {st.session_state.uploaded_file_name}")

    if st.session_state.vectorstore is not None:
        if st.button("Remove document", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.uploaded_file_name = None
            st.rerun()

    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Suggested questions:**")
    suggestions = [
        "What is Tadasana?",
        "How do I do Downward Dog correctly?",
        "What are the benefits of pranayama?",
        "Best poses for back pain relief?",
        "How to start a morning yoga routine?",
    ]
    for suggestion in suggestions:
        if st.button(suggestion, use_container_width=True, key=suggestion):
            st.session_state.pending_prompt = suggestion
            st.rerun()
