import os
from dotenv import load_dotenv
from tavily import TavilyClient
from typing import Literal
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent
from PyPDF2 import PdfReader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS


load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def pdf_reader(file_path: str):
    """Read a PDF file and return its text content"""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def create_vectorstore(file_path: str):
    
    """Search a PDF file for relevant information"""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_text(text)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts, embeddings)
    return vectorstore


def vector_search(vectorstore, query: str, top_k: int = 5):
    """Search a vector store for relevant information"""
    return vectorstore.similarity_search(query, k=top_k)


def web_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "yoga"] = "yoga",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )

# model = init_chat_model("groq:qwen/qwen3-32b")
model = init_chat_model("gpt-5")
deepagent = create_deep_agent(
    model=model,
    tools=[web_search],
    system_prompt="Act as a Yoga teacher and answer the user's questions about Yoga. Use the web search tool to find up-to-date information on Yoga poses, techniques, and benefits. Always provide accurate and helpful information to assist the user in their Yoga practice.",
)

result = deepagent.invoke(
    {"messages": [{"role": "user", "content": "What is Tadasana?"}]}
)

print(result["messages"][-1].content)
