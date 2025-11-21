# app.py
import os
import io
import time
import jwt
import bcrypt
import faiss
import pdfplumber
import matplotlib.pyplot as plt
from datetime import datetime
from PIL import Image
from pathlib import Path
from typing import List, Tuple

import streamlit as st
from sqlalchemy import create_engine, Column, Integer, String, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

# NLP / models
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -------------------------
# CONFIG
# -------------------------
APP_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(APP_DIR, "app_data.db")
STORAGE_DIR = os.path.join(APP_DIR, "storage")
FAISS_DIR = os.path.join(APP_DIR, "faiss_data")
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

SECRET_KEY = "please_change_this_secret_for_submission"  # change for production
JWT_ALG = "HS256"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   # embedding model (dim 384)
RAG_MODEL_NAME = "google/flan-t5-small"  # seq2seq QA model (smaller & good)

DIM = 384  # embedding dim for all-MiniLM-L6-v2
INDEX_FILE = os.path.join(FAISS_DIR, "index.faiss")
META_FILE = os.path.join(FAISS_DIR, "meta.npy")

# -------------------------
# DATABASE (SQLAlchemy)
# -------------------------
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()
def chunk_text(text, max_words=350, overlap=50):
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        chunk = words[i:i+max_words]
        chunks.append(" ".join(chunk))
        i += max_words - overlap
    return chunks

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    password_hash = Column(String)
    role = Column(String, default="user")  # 'admin' or 'user'

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String)
    owner_id = Column(Integer, ForeignKey("users.id"))
    path = Column(String)
    uploaded_at = Column(String)
    meta_json = Column(Text, default="")
    owner = relationship("User")

class Chunk(Base):
    __tablename__ = "chunks"
    id = Column(Integer, primary_key=True, index=True)
    doc_id = Column(Integer, ForeignKey("documents.id"))
    text = Column(Text)
    embedding_index = Column(Integer)  # index in FAISS
    doc = relationship("Document")

Base.metadata.create_all(bind=engine)

def get_db():
    return SessionLocal()

# -------------------------
# AUTH HELPERS
# -------------------------
def create_user(username: str, password: str, role: str="user"):
    db = get_db()
    existing = db.query(User).filter(User.username==username).first()
    if existing:
        return None
    ph = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    u = User(username=username, password_hash=ph, role=role)
    db.add(u); db.commit(); db.refresh(u)
    return u

def verify_user(username: str, password: str):
    db = get_db()
    u = db.query(User).filter(User.username==username).first()
    if not u:
        return None
    if bcrypt.checkpw(password.encode(), u.password_hash.encode()):
        payload = {"user": u.username, "role": u.role, "iat": time.time()}
        token = jwt.encode(payload, SECRET_KEY, algorithm=JWT_ALG)
        return token
    return None

def get_user_from_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[JWT_ALG])
        db = get_db()
        u = db.query(User).filter(User.username==payload["user"]).first()
        return u
    except Exception:
        return None

# create a default admin if not exists (first-run)
if get_db().query(User).filter(User.username=="admin").first() is None:
    create_user("admin", "admin123", role="admin")

# -------------------------
# STORAGE HELPERS
# -------------------------
def save_uploaded_file(file_obj, filename, owner_username) -> str:
    owner_dir = os.path.join(STORAGE_DIR, owner_username)
    os.makedirs(owner_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    safe_name = f"{ts}_{Path(filename).name}"
    out_path = os.path.join(owner_dir, safe_name)
    # file_obj from Streamlit is an UploadedFile-like object
    try:
        with open(out_path, "wb") as fw:
            fw.write(file_obj.getbuffer())
    except Exception:
        # fallback for other file-like
        with open(out_path, "wb") as fw:
            fw.write(file_obj.read())
    return out_path

# -------------------------
# PARSING / OCR
# -------------------------
import pytesseract
from docx import Document as DocxDocument

def extract_text_from_pdf(path: str) -> str:
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                page_text = p.extract_text() or ""
                text += page_text + "\n"
    except Exception:
        # fallback to OCR (single page)
        try:
            img = Image.open(path)
            text += pytesseract.image_to_string(img)
        except Exception:
            pass
    return text

def extract_text_generic(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in [".docx", ".doc"]:
        try:
            doc = DocxDocument(path)
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception:
            return ""
    elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
        try:
            img = Image.open(path)
            return pytesseract.image_to_string(img)
        except Exception:
            return ""
    else:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fr:
                return fr.read()
        except Exception:
            return ""

# -------------------------
# CHUNKER
# -------------------------
def chunk_text(text: str, max_words: int=350, overlap: int=50) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        chunk = words[i:i+max_words]
        chunks.append(" ".join(chunk))
        i += max_words - overlap
    return chunks

# -------------------------
# EMBEDDINGS & FAISS INDEX (persistent)
# -------------------------
import numpy as np

# load embedding model once
@st.cache_resource(show_spinner=False)
def load_embed_model():
    return SentenceTransformer(EMBED_MODEL_NAME)

embed_model = load_embed_model()

# FAISS helpers
def create_faiss_index():
    return faiss.IndexFlatL2(DIM)

# try to load existing index & meta mapping
if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
    try:
        faiss_index = faiss.read_index(INDEX_FILE)
        meta_map = list(np.load(META_FILE, allow_pickle=True).tolist())
    except Exception:
        faiss_index = create_faiss_index()
        meta_map = []
else:
    faiss_index = create_faiss_index()
    meta_map = []

def persist_faiss():
    try:
        faiss.write_index(faiss_index, INDEX_FILE)
        np.save(META_FILE, np.array(meta_map, dtype=object))
    except Exception as e:
        print("Failed to persist FAISS:", e)

def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, DIM), dtype="float32")
    embs = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embs.astype("float32")

def add_embeddings_and_meta(embeddings: np.ndarray, meta_pairs: List[Tuple[int,int]]):
    global faiss_index, meta_map
    if embeddings.shape[0] > 0:
        faiss_index.add(embeddings)
        meta_map.extend(meta_pairs)
        persist_faiss()

def search_index(query_emb: np.ndarray, top_k: int=4) -> List[Tuple[int,int]]:
    if faiss_index.ntotal == 0:
        return []
    D, I = faiss_index.search(query_emb.reshape(1, -1), top_k)
    hits = []
    for idx in I[0]:
        if idx == -1:
            continue
        if idx < len(meta_map):
            hits.append(tuple(meta_map[idx]))
    return hits

# -------------------------
# RAG / Generator (FLAN-T5)
# -------------------------
@st.cache_resource(show_spinner=False)
def load_rag_model():
    tokenizer = AutoTokenizer.from_pretrained(RAG_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(RAG_MODEL_NAME)
    return tokenizer, model

tokenizer, rag_model = load_rag_model()

def safe_generate_answer(contexts: List[str], question: str, max_input_tokens=700, max_output_tokens=150):
    sep = "\n---\n"
    combined = sep.join(contexts)
    # make a prompt
    prompt = "Context:\n" + combined + "\n\nQuestion: " + question + "\nAnswer:"
    # tokenize with truncation
    inputs = tokenizer(prompt, truncation=True, max_length=max_input_tokens, return_tensors="pt")
    outputs = rag_model.generate(**inputs, max_new_tokens=max_output_tokens, do_sample=False)
    ans = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return ans

# -------------------------
# PROCESSING + DB STORAGE PIPELINE
# -------------------------
def process_and_store_file(path: str, owner_username: str):
    db = get_db()
    owner = db.query(User).filter(User.username==owner_username).first()
    if owner is None:
        raise ValueError("Owner not found")
    doc = Document(filename=os.path.basename(path), owner_id=owner.id, path=path, uploaded_at=time.ctime(), meta_json="")
    db.add(doc); db.commit(); db.refresh(doc)
    text = extract_text_generic(path)
    chunks = chunk_text(text)
    if not chunks:
        return {"doc_id": doc.id, "num_chunks": 0}
    embs = embed_texts(chunks)
    meta_pairs = []
    for i, chunk_text in enumerate(chunks):
        c = Chunk(doc_id=doc.id, text=chunk_text, embedding_index=-1)
        db.add(c); db.commit(); db.refresh(c)
        meta_pairs.append((doc.id, c.id))
    # now add embeddings to FAISS
    add_embeddings_and_meta(embs, meta_pairs)
    # update chunk.embedding_index to correct indices (last n rows)
    start_idx = faiss_index.ntotal - embs.shape[0]
    db = get_db()
    for i, pair in enumerate(meta_pairs):
        idx_in_faiss = start_idx + i
        doc_id, chunk_id = pair
        chunk_obj = db.query(Chunk).filter(Chunk.id==chunk_id).first()
        if chunk_obj:
            chunk_obj.embedding_index = idx_in_faiss
            db.add(chunk_obj)
    db.commit()
    return {"doc_id": doc.id, "num_chunks": len(chunks)}

# -------------------------
# STREAMLIT UI
# -------------------------
st.set_page_config(page_title="IDP Knowledge Assistant", layout="wide")
st.markdown("<style> .stButton>button {background-color:#6c5ce7;color:white;} </style>", unsafe_allow_html=True)

# Left sidebar navigation
with st.sidebar:
    st.image("https://raw.githubusercontent.com/astral-sh/sources/main/brain-icon.png", width=60) if False else None
    st.title("IDP Knowledge Assistant")
    st.markdown("---")
    page = st.radio("Navigate", [
        "Home",
        "Register / Login",
        "Upload & My Docs",
        "Ask / QA",
        "Admin Dashboard",
        "Document Viewer & Export",
        "Quick Tips"
    ])
    st.markdown("---")
    st.caption("Built with: FAISS · SentenceTransformers · FLAN-T5 · Streamlit")
    st.markdown("")

# Header area
st.title("🧠 Intelligent Document Processing & Knowledge Assistant")
st.write("Two roles: `admin` (full) and `user` (upload + QA only). Use Register or pre-created admin: `admin/admin123`")

# ---------- PAGE: HOME ----------
if page == "Home":
    st.header("Welcome")
    st.write("""
        This platform ingests documents (PDF, DOCX, TXT, images), extracts text, builds embeddings,
        stores them in a FAISS index, and lets users ask questions over their uploaded knowledge base.
    """)
    st.info("First run will download models (embedding & RAG). Wait until download completes.")

# ---------- PAGE: REGISTER / LOGIN ----------
if page == "Register / Login":
    st.header("🔐 Register / Login")
    col1, col2 = st.columns([1,1])
    with col1:
        st.subheader("Register new user")
        new_user = st.text_input("New username", key="reg_user")
        new_pass = st.text_input("New password", type="password", key="reg_pass")
        role = st.selectbox("Role", ["user", "admin"])
        if st.button("Register", key="reg_btn"):
            if not new_user or not new_pass:
                st.error("Provide username and password")
            else:
                u = create_user(new_user.strip(), new_pass.strip(), role=role)
                if u:
                    st.success(f"Registered user `{new_user}` with role `{role}`")
                else:
                    st.error("User already exists")

    with col2:
        st.subheader("Login")
        login_user = st.text_input("Username", key="login_user")
        login_pass = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login", key="login_btn"):
            token = verify_user(login_user.strip(), login_pass.strip())
            if token:
                st.session_state["token"] = token
                st.success("Login successful. Session token saved.")
                u = get_user_from_token(token)
                st.write("Logged in as:", u.username, "| Role:", u.role)
            else:
                st.error("Login failed")

# ---------- PAGE: UPLOAD & MY DOCS ----------
if page == "Upload & My Docs":
    st.header("📤 Upload Documents")
    token = st.session_state.get("token", "")
    if not token:
        st.warning("You must login first (Register / Login).")
    else:
        user = get_user_from_token(token)
        if not user:
            st.error("Invalid session. Please login again.")
        else:
            st.write("Logged in as:", user.username, "| Role:", user.role)
            uploaded = st.file_uploader("Upload document (pdf, docx, txt, images)", type=["pdf","docx","txt","png","jpg","jpeg","tiff"])
            if st.button("Upload & Process"):
                if uploaded is None:
                    st.error("Choose a file first")
                else:
                    saved_path = save_uploaded_file(uploaded, uploaded.name, user.username)
                    info = process_and_store_file(saved_path, user.username)
                    st.success(f"Uploaded doc id {info['doc_id']} with {info['num_chunks']} chunks.")

            st.markdown("---")
            st.subheader("📁 My Documents")
            db = get_db()
            docs = db.query(Document).filter(Document.owner_id==user.id).all()
            if docs:
                rows = []
                for d in docs:
                    rows.append([d.id, d.filename, d.uploaded_at])
                st.table(rows)
            else:
                st.write("No documents uploaded yet.")

# ---------- PAGE: ASK / QA ----------
if page == "Ask / QA":
    st.header("🤖 Ask Questions about your documents")
    token = st.session_state.get("token", "")
    if not token:
        st.warning("Login first.")
    else:
        user = get_user_from_token(token)
        if not user:
            st.error("Invalid session")
        else:
            st.write(f"User: {user.username} | Role: {user.role}")
            q = st.text_area("Question", height=120)
            top_k = st.slider("Top-K contexts to retrieve", 1, 8, 4)
            if st.button("Ask"):
                if not q.strip():
                    st.error("Write a question")
                else:
                    q_emb = embed_texts([q])[0]
                    hits = search_index(q_emb, top_k=top_k)
                    if not hits:
                        st.info("No relevant context found in index.")
                    else:
                        # fetch chunk texts
                        db = get_db()
                        contexts = []
                        sources = []
                        for doc_id, chunk_id in hits:
                            c = db.query(Chunk).filter(Chunk.id==chunk_id).first()
                            if c:
                                contexts.append(f"Document:{doc_id} | Chunk:{chunk_id}\n{c.text}")
                                sources.append((doc_id, chunk_id))
                        answer = safe_generate_answer(contexts, q)
                        st.markdown("### ✅ Answer")
                        st.write(answer)
                        st.markdown("### 🔎 Sources (doc_id, chunk_id)")
                        st.write(sources)
                        # show top contexts for transparency
                        with st.expander("Show retrieved contexts"):
                            for i, ctx in enumerate(contexts):
                                st.markdown(f"**Context {i+1}:**")
                                st.write(ctx[:1000] + ("..." if len(ctx)>1000 else ""))

# ---------- PAGE: ADMIN DASHBOARD ----------
if page == "Admin Dashboard":
    st.header("📊 Admin Dashboard & Search")
    token = st.session_state.get("token", "")
    if not token:
        st.warning("Login first as admin.")
    else:
        user = get_user_from_token(token)
        if not user or user.role != "admin":
            st.error("Admin access only.")
        else:
            st.write("Welcome, admin:", user.username)
            db = get_db()
            # counts
            total_users = db.query(User).count()
            total_docs = db.query(Document).count()
            total_chunks = db.query(Chunk).count()
            st.metric("Total users", total_users)
            st.metric("Total documents", total_docs)
            st.metric("Total chunks", total_chunks)

            # chart: docs per user
            users = db.query(User).all()
            labels = [u.username for u in users]
            counts = [db.query(Document).filter(Document.owner_id==u.id).count() for u in users]
            if labels:
                fig, ax = plt.subplots(figsize=(6,3))
                ax.bar(labels, counts)
                ax.set_title("Documents per user")
                plt.xticks(rotation=30)
                st.pyplot(fig)

            st.markdown("---")
            st.subheader("Search documents (metadata)")
            owner_filter = st.text_input("Owner username (optional)")
            filename_contains = st.text_input("Filename contains (optional)")
            uploaded_contains = st.text_input("Uploaded contains (optional)")
            if st.button("Run search"):
                q = db.query(Document)
                if owner_filter:
                    owner = db.query(User).filter(User.username==owner_filter).first()
                    if owner:
                        q = q.filter(Document.owner_id==owner.id)
                    else:
                        st.info("Owner not found.")
                        q = q.filter(Document.owner_id==0)  # empty
                if filename_contains:
                    q = q.filter(Document.filename.contains(filename_contains))
                if uploaded_contains:
                    q = q.filter(Document.uploaded_at.contains(uploaded_contains))
                res = q.all()
                rows = [[d.id, d.filename, d.owner.username if d.owner else "", d.uploaded_at] for d in res]
                st.table(rows)

# ---------- PAGE: DOCUMENT VIEWER & EXPORT ----------
if page == "Document Viewer & Export":
    st.header("📄 Document viewer & exports")
    token = st.session_state.get("token", "")
    if not token:
        st.warning("Login first.")
    else:
        user = get_user_from_token(token)
        if not user:
            st.error("Invalid session")
        else:
            st.write("User:", user.username, "| Role:", user.role)
            col1, col2 = st.columns([1,2])
            with col1:
                st.subheader("Select document / chunk")
                doc_id = st.number_input("Document ID", min_value=0, step=1)
                chunk_id = st.number_input("Chunk ID", min_value=0, step=1)
                if st.button("View with highlight"):
                    db = get_db()
                    doc = db.query(Document).filter(Document.id==int(doc_id)).first()
                    if not doc:
                        st.error("Document not found")
                    else:
                        if user.role != "admin" and doc.owner_id != user.id:
                            st.error("Permission denied")
                        else:
                            full_text = extract_text_generic(doc.path)
                            c = db.query(Chunk).filter(Chunk.id==int(chunk_id), Chunk.doc_id==doc.id).first()
                            if not c:
                                st.error("Chunk not found")
                            else:
                                snippet = c.text.strip()
                                if snippet:
                                    esc_full = full_text.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
                                    esc_snip = snippet.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
                                    highlighted = esc_full.replace(esc_snip, f"<mark>{esc_snip}</mark>", 1)
                                    st.markdown("### Document preview with highlighted chunk")
                                    st.markdown(f"<div style='white-space: pre-wrap; font-family: monospace; line-height:1.3'>{highlighted}</div>", unsafe_allow_html=True)
                                else:
                                    st.write(full_text[:4000])

                st.markdown("---")
                st.subheader("Export summary")
                exp_doc_id = st.number_input("Document ID to export summary", min_value=0, step=1, key="exp_doc")
                if st.button("Export summary (TXT)"):
                    db = get_db()
                    doc = db.query(Document).filter(Document.id==int(exp_doc_id)).first()
                    if not doc:
                        st.error("Document not found")
                    else:
                        if user.role != "admin" and doc.owner_id != user.id:
                            st.error("Permission denied")
                        else:
                            chunks = db.query(Chunk).filter(Chunk.doc_id==doc.id).all()
                            contexts = [c.text for c in chunks[:12]]
                            if not contexts:
                                st.info("No chunks to summarize")
                            else:
                                summ = safe_generate_answer(contexts, "Summarize the document in 6 sentences.")
                                out_dir = os.path.join(STORAGE_DIR, f"summary_{doc.owner.username if doc.owner else 'unknown'}")
                                os.makedirs(out_dir, exist_ok=True)
                                fname = f"summary_doc_{doc.id}.txt"
                                fpath = os.path.join(out_dir, fname)
                                with open(fpath, "w", encoding="utf-8") as fw:
                                    fw.write(f"Document: {doc.filename}\nUploaded at: {doc.uploaded_at}\n\nSUMMARY:\n{summ}\n")
                                st.success("Summary exported")
                                with open(fpath, "rb") as fr:
                                    st.download_button("Download summary", fr, file_name=fname)

# ---------- PAGE: QUICK TIPS ----------
if page == "Quick Tips":
    st.header("⚡ Quick Tips")
    st.write("""
    - Use the Register / Login tab to create users. Admin exists by default: `admin / admin123`.
    - Upload textual PDFs or DOCX for best results (OCR available as fallback).
    - Increase Top-K if answers are not specific.
    - Show retrieved contexts to verify source truthfulness.
    - For production, change SECRET_KEY and move DB to a managed DB.
    """)
