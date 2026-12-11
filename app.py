import json
import os
import sys
import time
import urllib.request
import numpy as np
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from ontology import expand_concepts, find_concepts

CHUNKS_FILE = "processed_data/chunks_500_standard.json"
EMBEDDINGS_FILE = "processed_data/embeddings_500_standard.npy"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HF_GEN_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
OLLAMA_URL = "http://localhost:11434/api/chat"

PRESETS = {
    "Ontology-Guided Recommended (65:25:10)": (0.65, 0.25, 0.10),
    "Hybrid Baseline (70:30:0)": (0.70, 0.30, 0.00),
    "Ontology Baseline (50:30:20)": (0.50, 0.30, 0.20),
    "Semantic Only (100:0:0)": (1.00, 0.00, 0.00),
    "Lexical TF-IDF Only (0:100:0)": (0.00, 1.00, 0.00),
}

SAMPLE_QUESTIONS = [
    "How is melanoma diagnosed?",
    "What are the side effects of chemotherapy?",
    "What is the role of biopsy in cancer diagnosis?",
    "How is stomach cancer treated?",
    "What is radiation therapy?",
]

st.set_page_config(page_title="Oncology RAG Live Demo", layout="wide")


def min_max_norm(arr):
    mn, mx = float(arr.min()), float(arr.max())
    return np.zeros_like(arr) if mx == mn else (arr - mn) / (mx - mn + 1e-9)


@st.cache_resource
def load_retrieval_assets():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE).astype(np.float32)
    texts = [c["text"] for c in chunks]

    embedder = SentenceTransformer(EMBED_MODEL, device=device)
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    doc_norms = np.linalg.norm(embeddings, axis=1) + 1e-9
    return chunks, embeddings, doc_norms, texts, embedder, vectorizer, tfidf_matrix, device


@st.cache_resource
def load_smollm():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(HF_GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        HF_GEN_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    return tokenizer, model, device


def retrieve(query, weights, top_k, assets):
    chunks, embeddings, doc_norms, texts, embedder, vectorizer, tfidf_matrix, _ = assets
    w_sem, w_lex, w_ont = weights
    t0 = time.perf_counter()

    q_emb = embedder.encode([query], convert_to_numpy=True)[0]
    sem_raw = (embeddings @ q_emb) / (doc_norms * (np.linalg.norm(q_emb) + 1e-9))
    sem = min_max_norm(sem_raw)

    lex_raw = (tfidf_matrix @ vectorizer.transform([query]).T).toarray().flatten()
    lex = min_max_norm(lex_raw)

    concepts = expand_concepts(find_concepts(query))
    ont_raw = np.array([sum(1 for c in concepts if c.lower() in t.lower()) for t in texts], dtype=float)
    ont = ont_raw / ont_raw.max() if ont_raw.max() > 0 else ont_raw

    final_scores = w_sem * sem + w_lex * lex + w_ont * ont
    top_idx = np.argsort(final_scores)[::-1][:top_k]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    for rank, i in enumerate(top_idx, 1):
        results.append({
            "rank": rank,
            "chunk_id": chunks[i]["chunk_id"],
            "document_title": chunks[i]["document_title"],
            "page": chunks[i].get("page_start", "N/A"),
            "text": chunks[i]["text"],
            "final_score": float(final_scores[i]),
            "sem": float(sem[i]),
            "lex": float(lex[i]),
            "ont": float(ont[i]),
        })
    return results, concepts, latency_ms


def generate_answer(query, retrieved, backend, ollama_model):
    context = "\n\n".join(
        f"[{r['document_title']} | {r['chunk_id']}]: {r['text'][:700]}" for r in retrieved
    )
    prompt = (
        "Answer the oncology question strictly using the provided context. "
        "Cite the document title or chunk ID in your answer.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )

    if backend == "Ollama (Local GPU)":
        payload = {
            "model": ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2, "num_gpu": 99},
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()

    tokenizer, model, device = load_smollm()
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=220, do_sample=False)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


assets = load_retrieval_assets()

st.title("Oncology RAG System — Live Evaluation Demo")
st.caption(f"Corpus: 11 Oncology PDFs ({len(assets[0])} chunks, 500 words) | Embeddings: all-MiniLM-L6-v2 (384-D) | Device: {assets[7].upper()}")

with st.sidebar:
    st.header("Pipeline Controls")
    preset_name = st.selectbox("Retrieval Preset", list(PRESETS.keys()))
    p_sem, p_lex, p_ont = PRESETS[preset_name]

    w_sem = st.slider("Semantic Weight", 0.0, 1.0, p_sem, 0.05)
    w_lex = st.slider("Lexical (TF-IDF) Weight", 0.0, 1.0, p_lex, 0.05)
    w_ont = st.slider("Ontology Weight", 0.0, 1.0, p_ont, 0.05)
    total_w = (w_sem + w_lex + w_ont) or 1.0
    norm_weights = (w_sem / total_w, w_lex / total_w, w_ont / total_w)

    top_k = st.slider("Top-K Chunks", 1, 5, 3)
    st.divider()
    gen_backend = st.radio("Generator Model", ["SmolLM2-360M-Instruct", "Ollama (Local GPU)"])
    ollama_model = st.text_input("Ollama Model Tag", value="gemma4:latest")

query = st.selectbox("Select a Benchmark Question or Type Below:", [""] + SAMPLE_QUESTIONS)
custom_query = st.text_input("Oncology Question:", value=query or "How is melanoma diagnosed?")

tab1, tab2 = st.tabs(["Tab 1: Live Oncology RAG Assistant", "Tab 2: Side-by-Side Retriever Comparison"])

with tab1:
    if st.button("Run RAG Pipeline", type="primary") and custom_query.strip():
        t_start = time.perf_counter()
        retrieved, concepts, ret_ms = retrieve(custom_query, norm_weights, top_k, assets)
        answer = generate_answer(custom_query, retrieved, gen_backend, ollama_model)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval Latency", f"{ret_ms:.2f} ms")
        c2.metric("End-to-End Time", f"{total_ms:.0f} ms")
        c3.metric("Active Split", f"{norm_weights[0]:.2f} : {norm_weights[1]:.2f} : {norm_weights[2]:.2f}")
        c4.metric("Expanded Concepts", str(len(concepts)))

        if concepts:
            st.info(f"**Ontology Concepts Triggered:** {', '.join(concepts)}")

        st.subheader("Generated Answer")
        st.success(answer)

        st.subheader(f"Top-{top_k} Grounded Evidence Chunks")
        for r in retrieved:
            with st.expander(f"Rank #{r['rank']} — {r['document_title']} ({r['chunk_id']}, Page {r['page']}) | Score: {r['final_score']:.4f}", expanded=(r["rank"] == 1)):
                st.write(f"**Signal Breakdown:** Semantic `{r['sem']:.3f}` | Lexical `{r['lex']:.3f}` | Ontology `{r['ont']:.3f}`")
                st.write(r["text"])

with tab2:
    if st.button("Compare All 4 Retrievers Side-by-Side") and custom_query.strip():
        configs = [
            ("Semantic (100:0:0)", (1.0, 0.0, 0.0)),
            ("Lexical (0:100:0)", (0.0, 1.0, 0.0)),
            ("Hybrid (70:30:0)", (0.70, 0.30, 0.0)),
            ("Ontology (65:25:10)", (0.65, 0.25, 0.10)),
        ]
        cols = st.columns(4)
        for col, (label, w) in zip(cols, configs):
            res, _, ms = retrieve(custom_query, w, top_k, assets)
            with col:
                st.markdown(f"### {label}")
                st.caption(f"Latency: {ms:.2f} ms")
                for r in res:
                    st.markdown(f"**#{r['rank']} {r['chunk_id']}** (`{r['final_score']:.3f}`)")
                    st.caption(f"{r['document_title']} (p.{r['page']})")
                    st.write(r["text"][:220] + "...")
                    st.divider()