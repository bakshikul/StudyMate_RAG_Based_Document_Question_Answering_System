import hashlib
import html
import re
import tempfile
from datetime import date
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit import config as st_config

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEmbeddings,
    HuggingFacePipeline,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

APP_NAME = "StudyMate"
NOT_FOUND = "I could not find the answer in the given document."
CONTEXT_LIMIT = 4500  # keeps the prompt inside TinyLlama's small context window

# Light theme for built-in widgets (replaces .streamlit/config.toml)
THEME = {
    "theme.base": "light",
    "theme.primaryColor": "#1FA87F",
    "theme.backgroundColor": "#DDF3EA",
    "theme.secondaryBackgroundColor": "#FFFFFF",
    "theme.textColor": "#14201C",
}

if any(st_config.get_option(key) != value for key, value in THEME.items()):
    for key, value in THEME.items():
        st_config.set_option(key, value)
    st.rerun()

st.set_page_config(page_title=APP_NAME, page_icon="📗", layout="wide")


# ---------------- Styles ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #E3F6EC 0%, #9EDFCB 45%, #7DD3C0 65%, #EAF5F3 100%);
    background-attachment: fixed;
}
.stApp, .stApp p, .stApp input, .stApp textarea, .stApp button, .stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Inter', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], #MainMenu, footer, [data-testid="stToolbar"] { display: none; }

/* Outer glass panel */
.stMainBlockContainer {
    max-width: 1040px;
    margin: 3rem auto;
    padding: 1.5rem 2.2rem 2.2rem;
    background: rgba(255, 255, 255, .50);
    border: 1px solid rgba(255, 255, 255, .8);
    border-radius: 18px;
    box-shadow: 0 20px 50px rgba(20, 90, 70, .16);
    backdrop-filter: blur(14px);
}

/* Navigation bar */
.st-key-navbar [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-navbar { border-bottom: 1px solid rgba(20, 60, 50, .12); padding-bottom: .8rem; }
.brand { display: flex; align-items: center; gap: .6rem; font-size: 1.35rem; font-weight: 700; }
.logo {
    display: inline-flex; flex-direction: column; justify-content: center; gap: 3px;
    width: 28px; height: 28px; padding: 6px; border-radius: 7px; background: #A9E8CB;
}
.logo i { display: block; height: 2.5px; border-radius: 2px; background: #10382C; }
.st-key-navbar .stButton button {
    background: transparent; border: none; color: #4A5C56; white-space: nowrap;
}
.st-key-navbar .stButton button[kind="primary"] {
    background: rgba(31, 168, 127, .16); color: #10221C; font-weight: 600;
}
.user { display: flex; justify-content: flex-end; align-items: center; gap: .5rem; }
.avatar {
    width: 32px; height: 32px; border-radius: 50%; background: #1F6F5B; color: #fff;
    display: flex; align-items: center; justify-content: center; font-weight: 600;
}
.user div.name { font-size: .82rem; line-height: 1.15; }

.title { font-size: 1.2rem; font-weight: 700; margin-top: .4rem; }

/* Search bar and mode buttons */
.st-key-searchbar {
    border: 1px solid #5FE0BC; border-radius: 12px; padding: .45rem;
    background: rgba(255, 255, 255, .35); box-shadow: 0 0 16px rgba(60, 220, 170, .28);
}
.st-key-searchbar [data-testid="stChatInput"] > div {
    background: #fff; border: 1px solid #6BE3C0; border-radius: 9px; min-height: 58px;
    align-items: center; box-shadow: 0 0 10px rgba(60, 220, 170, .25);
}
.st-key-searchbar [data-testid="stChatInput"] textarea { background: #fff; }
.st-key-searchbar .stButton button {
    height: 60px; width: 100%; padding: .25rem; border-radius: 9px;
    background: rgba(255, 255, 255, .55); border: 1px solid rgba(20, 60, 50, .10); color: #14201C;
}
.st-key-searchbar .stButton button[kind="primary"] {
    background: #C5F1E0; border: 1.5px solid #1FA87F;
}
.st-key-searchbar .stElementContainer, .st-key-searchbar .stButton,
.st-key-searchbar .stButton span, .st-key-searchbar .stButton button div { width: 100% !important; }
.st-key-searchbar .stButton [data-testid="stMarkdownContainer"] { overflow: visible; }
.st-key-searchbar .stButton button p {
    display: flex; flex-direction: column; align-items: center; gap: 2px;
    font-size: .68rem; font-weight: 500; line-height: 1.1; white-space: nowrap;
}
.st-key-searchbar .stButton button p span { font-size: 1.6rem !important; }

/* Cards */
[class*="st-key-card_"] {
    background: rgba(255, 255, 255, .58); border: 1px solid rgba(255, 255, 255, .9) !important;
    border-radius: 12px; padding: 1rem; box-shadow: 0 8px 22px rgba(20, 90, 70, .09);
}
[class*="st-key-card_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.card-title { font-size: 1.02rem; font-weight: 700; }
[class*="st-key-card_"] [data-testid="stPopover"] button {
    border: none; background: transparent; min-height: 1.6rem; padding: 0 .3rem;
}
[class*="st-key-card_"] [data-testid="stPopover"] button [data-testid="stIconMaterial"] { display: none; }

.row, .ref { display: flex; align-items: center; gap: .65rem; font-size: .86rem; }
.row { padding: .4rem 0; border-bottom: 1px solid rgba(20, 60, 50, .10); }
.row .grow, .ref .grow { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.row .grow { white-space: nowrap; }
.row .date { color: #52645E; font-size: .76rem; white-space: nowrap; }
.ref { padding: .4rem 0; line-height: 1.35; }
.ref a { color: #1565C0; }
.icon {
    flex: 0 0 28px; height: 28px; border-radius: 7px; display: flex;
    align-items: center; justify-content: center; font-size: .56rem; font-weight: 700;
}
.pdf { background: #FBD9D6; color: #B3261E; }
.doc { background: #D6E6FB; color: #1555B3; }
.txt { background: #D3F1DD; color: #17703F; }
.url { background: #D6E6FB; color: #1555B3; font-size: .9rem; }

.chunk {
    background: rgba(255, 255, 255, .7); border: 1px solid rgba(20, 60, 50, .08);
    border-radius: 8px; padding: .55rem .7rem; margin-bottom: .5rem; font-size: .8rem;
}
.chunk small { display: block; color: #52645E; margin-top: .25rem; }
.muted { color: #52645E; font-size: .86rem; }

@media (max-width: 768px) {
    .stMainBlockContainer { margin: 0; padding: 3rem 1rem; border-radius: 0; }
    .user { display: none; }
}
</style>
""", unsafe_allow_html=True)


# ---------------- Models and retrieval ----------------

@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings()


@st.cache_resource(show_spinner="Loading TinyLlama model...")
def load_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 512,
            "do_sample": False,
            "repetition_penalty": 1.03,
            "return_full_text": False,
        },
    )
    return ChatHuggingFace(llm=llm)


def load_chunks(name, data):
    """Read one uploaded file and split it into chunks."""
    suffix = Path(name).suffix.lower()
    loaders = {".pdf": PyPDFLoader, ".docx": Docx2txtLoader, ".txt": TextLoader}

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        if suffix == ".txt":
            documents = TextLoader(str(path), autodetect_encoding=True).load()
        else:
            documents = loaders[suffix](str(path)).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]

    for chunk in chunks:
        page = chunk.metadata.get("page")
        chunk.metadata = {"name": name, "page": page + 1 if page is not None else 0}

    return chunks


@st.cache_resource(show_spinner=False, max_entries=3)
def build_vector_store(library_key, _library):
    chunks = [chunk for item in _library.values() for chunk in item["chunks"]]
    return Chroma.from_documents(
        documents=chunks,
        embedding=load_embeddings(),
        collection_name=f"lib_{library_key[:32]}",
        ids=[str(i) for i in range(len(chunks))],
    )


def best_sentences(question, text, limit):
    """Deep Search: keep only the sentences closest in meaning to the question."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if len(text) <= limit or len(sentences) < 2:
        return text[:limit]

    embeddings = load_embeddings()
    query = embeddings.embed_query(question)
    vectors = embeddings.embed_documents(sentences)
    scores = [sum(a * b for a, b in zip(query, v)) for v in vectors]

    chosen, used = [], 0
    for i in sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True):
        if used + len(sentences[i]) <= limit:
            chosen.append(i)
            used += len(sentences[i]) + 1

    return " ".join(sentences[i] for i in sorted(chosen)) or text[:limit]


def search_web(question):
    from ddgs import DDGS

    results = DDGS().text(question, max_results=3)
    return [
        {"name": r["title"], "url": r["href"], "page": 0, "text": r["body"]}
        for r in results
        if r.get("href", "").startswith(("http://", "https://"))
    ]


def retrieve(vector_store, question, k, deep, web):
    passages = []

    if vector_store is not None:
        count = k + 4 if deep else k
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": count, "fetch_k": 30 if deep else 10, "lambda_mult": 0.5},
        )
        passages = [
            {"name": d.metadata["name"], "page": d.metadata["page"],
             "url": None, "text": d.page_content}
            for d in retriever.invoke(question)
        ]

    warning = None
    if web:
        try:
            # Web results go first so they are not crowded out of the context
            passages = search_web(question) + passages
        except Exception as error:
            warning = f"Web search failed: {error}"

    # Give every passage an equal share, so each one cited really reaches the model
    if passages:
        share = CONTEXT_LIMIT // len(passages)
        for p in passages:
            p["text"] = (best_sentences(question, p["text"], share)
                         if deep else p["text"][:share])

    return passages, warning


def generate(question, passages, thinking):
    system = (
        "You are an intelligent document assistant.\n"
        "Answer the user's question using ONLY the information in the provided context.\n"
        "Do not make up facts or use outside knowledge.\n"
        "If the answer is not available in the context, respond exactly with:\n"
        f"{NOT_FOUND}\n"
        "Keep your answers clear, accurate and well structured."
    )
    if thinking:
        system += ("\nFirst list the facts from the context that relate to the question, "
                   "then give your final answer based on those facts.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])
    context = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, 1))
    response = load_model().invoke(
        prompt.invoke({"context": context, "question": question})
    )
    return response.content.strip()


# ---------------- State ----------------

state = st.session_state
for key, value in {
    "page": "Dashboard", "library": {}, "history": [], "uploader": 0,
    "web": False, "thinking": False, "deep": False, "k": 4, "username": "Student",
}.items():
    state.setdefault(key, value)

# Keep settings alive while their widgets are not on screen
state.k = state.k
state.username = state.username


def go_to(page):
    state.page = page


def flip(mode):
    state[mode] = not state[mode]


def remove_document(file_hash):
    del state.library[file_hash]
    state.history = []


def clear_history():
    state.history = []


def add_uploads(files):
    added = False
    for file in files:
        data = file.getvalue()
        file_hash = hashlib.sha256(data).hexdigest()
        if file_hash in state.library:
            continue
        try:
            with st.spinner(f"Processing {file.name}..."):
                chunks = load_chunks(file.name, data)
            if not chunks:
                raise ValueError("No text found. Scanned PDFs require OCR.")
        except Exception as error:
            st.error(f"Unable to process {file.name}: {error}")
            continue
        state.library[file_hash] = {
            "name": file.name,
            "chunks": chunks,
            "added": date.today().strftime("%b %d, %Y"),
        }
        added = True

    if added:
        state.uploader += 1  # reset the uploader
        st.rerun()


def uploader():
    files = st.file_uploader(
        "Add PDF, Word (.docx) or text files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"files_{state.uploader}",
    )
    if files:
        add_uploads(files)


# ---------------- HTML helpers ----------------

def icon(name, url=None):
    if url:
        return '<span class="icon url">🔗</span>'
    kind = {".pdf": "pdf", ".docx": "doc"}.get(Path(name).suffix.lower(), "txt")
    return f'<span class="icon {kind}">{kind.upper()}</span>'


def show(markup):
    st.markdown(markup, unsafe_allow_html=True)


def card_header(title):
    left, right = st.columns([8, 1], vertical_alignment="center")
    left.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
    return right.popover("⋯")


# ---------------- Navigation ----------------

with st.container(key="navbar"):
    brand, *tabs, user = st.columns([2.3, 1.2, 1.2, 1, 3], vertical_alignment="center", gap="xxsmall")
    brand.markdown(
        f'<div class="brand"><span class="logo"><i></i><i></i><i></i></span>{APP_NAME}</div>',
        unsafe_allow_html=True,
    )
    for column, page in zip(tabs, ["Dashboard", "Documents", "Settings"]):
        column.button(
            page, key=f"nav_{page}", on_click=go_to, args=(page,),
            type="primary" if state.page == page else "secondary",
        )
    name = state.username.strip() or "Student"
    user.markdown(
        f'<div class="user"><span class="avatar">{html.escape(name[0].upper())}</span>'
        f'<div class="name">{html.escape(name)}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------- Documents and Settings pages ----------------

if state.page == "Documents":
    with st.container(border=True, key="card_library"):
        show('<div class="card-title">Your documents</div>')
        uploader()
        for file_hash, item in state.library.items():
            left, right = st.columns([6, 1], vertical_alignment="center")
            left.markdown(
                f'<div class="row">{icon(item["name"])}'
                f'<span class="grow">{html.escape(item["name"])}</span>'
                f'<span class="date">{len(item["chunks"])} chunks · {item["added"]}</span></div>',
                unsafe_allow_html=True,
            )
            right.button("Remove", key=f"rm_{file_hash}",
                         on_click=remove_document, args=(file_hash,))
    st.stop()

if state.page == "Settings":
    with st.container(border=True, key="card_settings"):
        show('<div class="card-title">Settings</div>')
        st.text_input("Your name", key="username", max_chars=30)
        st.slider("Number of passages", 1, 5, key="k")
        st.caption("How many passages are used to answer each question. "
                   "Deep Search adds four more.")
        st.button("🗑️ Clear conversation", on_click=clear_history)
        st.caption("Powered by LangChain, Chroma and TinyLlama")
    st.stop()


# ---------------- Dashboard ----------------

show('<div class="title">AI Knowledge RAG</div>')

with st.container(key="searchbar"):
    search, *modes = st.columns([6.4, 1, 1, 1], vertical_alignment="center", gap="xsmall")
    with search:
        question = st.chat_input(
            "Ask anything to your internal knowledge base..." if state.library
            else "Upload a file to start asking questions",
            disabled=not state.library,
        )
    buttons = [
        ("web", ":material/language: Web Search", "Also search the web (sends your question to a search engine)"),
        ("thinking", ":material/psychology: Thinking", "List the relevant facts before answering"),
        ("deep", ":material/manage_search: Deep Search", "Search more passages"),
    ]
    for column, (mode, label, tip) in zip(modes, buttons):
        column.button(
            label, key=f"mode_{mode}", help=tip, on_click=flip, args=(mode,),
            type="primary" if state[mode] else "secondary",
        )

if question:
    try:
        with st.spinner("Thinking..."):
            key = hashlib.sha256("".join(state.library).encode()).hexdigest()
            store = build_vector_store(key, state.library)
            passages, warning = retrieve(
                store, question, state.k, state.deep, state.web
            )
            answer = (generate(question, passages, state.thinking)
                      if passages else NOT_FOUND)
        state.history.append({
            "question": question, "answer": answer,
            "passages": passages, "warning": warning,
        })
    except Exception as error:
        st.error(f"Unable to generate an answer: {error}")

latest = state.history[-1] if state.history else None
passages = latest["passages"] if latest else []
found = latest is not None and NOT_FOUND not in latest["answer"]

left, right = st.columns([1, 1], gap="medium")

with left:
    with st.container(border=True, key="card_sources"):
        with card_header("Source Documents"):
            st.button("Manage documents", on_click=go_to, args=("Documents",))
        rows = [
            f'<div class="row">{icon(item["name"])}'
            f'<span class="grow">{html.escape(item["name"])}</span>'
            f'<span class="date">{item["added"]}</span></div>'
            for item in state.library.values()
        ]
        rows += [
            f'<div class="row">{icon(p["name"], p["url"])}'
            f'<span class="grow">URL: {html.escape(p["url"])}</span>'
            f'<span class="date">Web</span></div>'
            for p in passages if p["url"]
        ]
        if rows:
            show("".join(rows))
        if not state.library:
            uploader()

    with st.container(border=True, key="card_chunks"):
        with card_header("Document Chunks"):
            full = st.toggle("Show full text")
        if passages:
            with st.container(height=260, border=False):
                for i, p in enumerate(passages, 1):
                    text = " ".join(p["text"].split())
                    if not full and len(text) > 110:
                        text = text[:110] + "..."
                    where = p["name"] + (f", p. {p['page']}" if p["page"] else "")
                    show(f'<div class="chunk"><b>Chunk {i}:</b> {html.escape(text)}'
                         f'<small>Source: {html.escape(where)}</small></div>')
        else:
            show('<div class="muted">Retrieved passages will appear here.</div>')

with right:
    with st.container(border=True, key="card_answer"):
        with card_header("AI-Generated Answer"):
            st.button("Clear conversation", key="clear_menu", on_click=clear_history)
            if latest:
                st.download_button("Download answer", latest["answer"], "answer.txt")

        if latest is None:
            show('<div class="muted">Ask a question to see an answer with its sources.</div>')
        else:
            if latest["warning"]:
                st.warning(latest["warning"])
            st.caption(latest["question"])
            marks = " ".join(f"\\[{i}\\]" for i in range(1, len(passages) + 1))
            st.markdown(f'{latest["answer"]} {marks if found else ""}')

        if found and passages:
            st.divider()
            show('<div class="card-title">References</div>')
            for i, p in enumerate(passages, 1):
                if p["url"]:
                    url = html.escape(p["url"])
                    detail = (f'{html.escape(p["name"])}<br>'
                              f'<a href="{url}" target="_blank">{url[:45]}</a> [{i}]')
                else:
                    snippet = html.escape(" ".join(p["text"].split())[:60])
                    page = f", p. {p['page']}" if p["page"] else ""
                    detail = f'{html.escape(p["name"])}{page}: {snippet}... [{i}]'
                show(f'<div class="ref">{icon(p["name"], p["url"])}'
                     f'<span class="grow">{detail}</span></div>')

    if len(state.history) > 1:
        with st.expander("Earlier questions"):
            for item in reversed(state.history[:-1]):
                st.markdown(f"**{item['question']}**")
                st.markdown(item["answer"])