import os
import streamlit as st
from dotenv import load_dotenv
from tavily import TavilyClient
from typing import Literal
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent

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


@st.cache_resource
def get_agent():
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    def web_search(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "sports", "news", "finance"] = "general",
        include_raw_content: bool = False,
    ):
        """Run a web search"""
        return tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )

    model = init_chat_model("gpt-4o")
    return create_deep_agent(
        model=model,
        tools=[web_search],
        system_prompt=(
            "Act as a Yoga teacher and answer the user's questions about Yoga. "
            "Use the web search tool to find up-to-date information on Yoga poses, "
            "techniques, and benefits. Always provide accurate and helpful information "
            "to assist the user in their Yoga practice."
        ),
    )


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Render existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Determine prompt source: typed input or sidebar suggestion
typed_input = st.chat_input("Ask your yoga question...")
prompt = typed_input or st.session_state.pop("pending_prompt", None)

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build full message history for the agent
    agent_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                agent = get_agent()
                result = agent.invoke({"messages": agent_messages})
                response = result["messages"][-1].content
            except Exception as e:
                response = f"Sorry, I encountered an error: {e}"

        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar controls
with st.sidebar:
    st.header("Options")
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
