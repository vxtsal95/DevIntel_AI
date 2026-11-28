import streamlit as st
import json
import uuid
import time
from datetime import datetime
from core import answer, warmup



# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DevIntel AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def initialize_resources():
    warmup()
    return True

with st.spinner("Initializing knowledge base..."):
    initialize_resources()



# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #212121;
    color: #ececec;
}

[data-testid="stSidebar"] {
    background-color: #171717;
    border-right: 1px solid #292929;
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stChatMessage"] {
    background-color: transparent;
    border: none;
    padding: 15px 5px;
    border-radius: 12px;
}

[data-testid="stChatInput"] {
    background-color: #303030;
    border-radius: 24px;
}

[data-testid="stBottomBlockContainer"] {
    background-color: #212121;
}

.stButton > button {
    border: 1px solid #424242;
    border-radius: 9px;
    background-color: #292929;
    color: #eeeeee;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #383838;
    border-color: #666666;
    color: white;
}

[data-testid="stExpander"] {
    border: 1px solid #414141;
    border-radius: 10px;
    background-color: #292929;
}

[data-testid="stMetricValue"] {
    font-size: 20px;
}

.hero {
    text-align: center;
    margin-top: 12vh;
    margin-bottom: 35px;
}

.hero-icon {
    font-size: 48px;
    margin-bottom: 15px;
}

.hero-title {
    font-size: 34px;
    font-weight: 600;
    color: #ffffff;
}

.hero-subtitle {
    font-size: 15px;
    color: #a1a1a1;
    margin-top: 10px;
}

.app-title {
    font-size: 25px;
    font-weight: 700;
    color: #ffffff;
}

.app-subtitle {
    font-size: 13px;
    color: #a1a1a1;
    margin-bottom: 20px;
}

.source-label {
    color: #10a37f;
    font-size: 13px;
    font-weight: 600;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

def create_chat():
    chat_id = str(uuid.uuid4())

    st.session_state.chats[chat_id] = {
        "title": "New conversation",
        "created_at": datetime.now().isoformat(),
        "messages": []
    }

    st.session_state.active_chat = chat_id


if "chats" not in st.session_state:
    st.session_state.chats = {}
    create_chat()

if "active_chat" not in st.session_state:
    create_chat()

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 🤖 DevIntel AI")
    st.caption("Technical Knowledge Assistant")

    if st.button(
        "＋ New chat",
        use_container_width=True
    ):
        create_chat()
        st.rerun()

    st.divider()

    st.caption("RECENT CHATS")

    for chat_id, chat in reversed(
        list(st.session_state.chats.items())
    ):

        active = (
            chat_id == st.session_state.active_chat
        )

        label = chat["title"]

        if active:
            label = "● " + label

        if st.button(
            label,
            key=f"chat_{chat_id}",
            use_container_width=True
        ):
            st.session_state.active_chat = chat_id
            st.rerun()

    st.divider()

    st.caption("RETRIEVAL SETTINGS")

    method = st.selectbox(
        "Retrieval method",
        options=["dense", "bm25"],
        format_func=lambda x: (
            "Dense (Semantic Search)"
            if x == "dense"
            else "BM25 (Keyword Search)"
        )
    )

    chunk_size = st.selectbox(
        "Chunk size",
        options=[120, 220],
        format_func=lambda x: f"{x} words"
    )

    use_cache = st.toggle(
        "Enable response cache",
        value=True
    )

    st.caption(
        "Default: Dense retrieval with 120-word chunks."
    )

    st.divider()

    current_chat = st.session_state.chats[
        st.session_state.active_chat
    ]

    st.download_button(
        label="↓ Export conversation",
        data=json.dumps(
            current_chat,
            indent=2,
            ensure_ascii=False
        ),
        file_name="devintel_conversation.json",
        mime="application/json",
        use_container_width=True
    )

    if st.button(
        "Clear current chat",
        use_container_width=True
    ):
        current_chat["messages"] = []
        current_chat["title"] = "New conversation"
        st.rerun()

    st.divider()

    st.caption("DEVINTEL AI • v1.0")
    st.caption("Evidence-based RAG System")


# ==================================================
# DISPLAY ASSISTANT RESPONSE
# ==================================================

def render_assistant(message):

    response = message.get("content", "")
    sources = message.get("sources", [])

    refused = (
        "insufficient evidence"
        in response.lower()
    )

    if refused:

        st.warning(
            "Insufficient evidence in the knowledge base."
        )

        st.caption(
            "Try asking a question related to the "
            "indexed Python or scikit-learn documentation."
        )

    else:
        st.markdown(response)

    # Supporting source citations

    if sources:

        st.markdown(
            f"**Supporting sources ({len(sources)})**"
        )

        for index, source in enumerate(sources, 1):

            if not isinstance(source, dict):
                st.write(source)
                continue

            number = source.get("number", index)
            url = source.get("url", "")
            passage = source.get("passage", "")
            title = source.get("title", "")

            if not title:
                title = url or "Supporting passage"

            with st.expander(
                f"[{number}] {title}"
            ):

                if url:
                    st.markdown(
                        f"[Open original documentation]({url})"
                    )

                if passage:
                    st.markdown("**Supporting passage**")
                    st.write(passage)

    # Response metadata

    metadata = []

    if message.get("method"):
        metadata.append(
            f"Retrieval: {message['method'].upper()}"
        )

    if message.get("chunk_size"):
        metadata.append(
            f"Chunk: {message['chunk_size']} words"
        )

    if message.get("cache"):
        metadata.append(
            f"Cache: {message['cache']}"
        )

    if message.get("elapsed") is not None:
        metadata.append(
            f"{message['elapsed']:.2f}s"
        )

    if metadata:
        st.caption("  ·  ".join(metadata))


# ==================================================
# MAIN HEADER
# ==================================================

st.markdown(
    '<div class="app-title">DevIntel AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="app-subtitle">'
    'Evidence-based technical knowledge assistant'
    '</div>',
    unsafe_allow_html=True
)


# ==================================================
# CURRENT CONVERSATION
# ==================================================

chat = st.session_state.chats[
    st.session_state.active_chat
]

messages = chat["messages"]


# ==================================================
# WELCOME SCREEN
# ==================================================

if not messages:

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">✳</div>
        <div class="hero-title">
            What can I help you with?
        </div>
        <div class="hero-subtitle">
            Ask questions about Python, Machine Learning,
            and technical documentation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    suggestions = [
        "What is Python?",
        "Explain logistic regression",
        "What is cross-validation?",
        "Explain Python inheritance"
    ]

    col1, col2 = st.columns(2)

    for i, question in enumerate(suggestions):

        column = col1 if i % 2 == 0 else col2

        with column:

            if st.button(
                question,
                key=f"suggestion_{i}",
                use_container_width=True
            ):
                st.session_state.pending_question = question


# ==================================================
# DISPLAY CHAT HISTORY
# ==================================================

for message in messages:

    role = message["role"]

    with st.chat_message(
        role,
        avatar="👤" if role == "user" else "🤖"
    ):

        if role == "user":
            st.markdown(message["content"])

        else:
            render_assistant(message)


# ==================================================
# CHAT INPUT
# ==================================================

question = st.chat_input(
    "Ask a technical question..."
)

if st.session_state.pending_question:

    question = st.session_state.pending_question
    st.session_state.pending_question = None


# ==================================================
# PROCESS QUESTION
# ==================================================

if question and question.strip():

    question = question.strip()

    if not messages:

        chat["title"] = (
            question[:32] + "..."
            if len(question) > 32
            else question
        )

    messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):

        start_time = time.perf_counter()

        try:

            with st.spinner(
                "Searching documentation and generating answer..."
            ):

                result = answer(
                    question,
                    chunk_size,
                    method,
                    use_cache
                )

            elapsed = time.perf_counter() - start_time

            assistant_message = {
                "role": "assistant",
                "content": result.get(
                    "answer",
                    "Insufficient evidence in the knowledge base."
                ),
                "sources": result.get("sources", []),
                "cache": result.get("cache", "unknown"),
                "method": method,
                "chunk_size": chunk_size,
                "elapsed": elapsed
            }

            messages.append(assistant_message)

            render_assistant(assistant_message)

        except Exception as error:

            error_message = {
                "role": "assistant",
                "content": (
                    "Unable to process the question. "
                    "Please check the backend and try again."
                ),
                "sources": []
            }

            messages.append(error_message)

            st.error(error_message["content"])

            with st.expander("Technical error details"):
                st.code(str(error))

    st.rerun()
