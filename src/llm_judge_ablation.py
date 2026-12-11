import json
import os
import sys
import urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ontology import find_concepts, expand_concepts

CHUNKS_FILE = "processed_data/chunks_500_standard.json"
EMBEDDINGS_FILE = "processed_data/embeddings_500_standard.npy"
OUTPUT_FILE = "results/llm_judge_weight_ablation.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
JUDGE_MODEL = "gemma4:latest"
TOP_K = 3

COMBINATIONS = [
    ("70:30:0 (Baseline Hybrid)", 0.70, 0.30, 0.00),
    ("50:30:20 (Baseline Ontology)", 0.50, 0.30, 0.20),
    ("65:25:10 (Damped Ontology)", 0.65, 0.25, 0.10),
    ("55:40:5 (Term-Focused)", 0.55, 0.40, 0.05),
    ("80:20:0 (Semantic-Heavy)", 0.80, 0.20, 0.00),
]

QUESTIONS = [
    "What are the common symptoms and signs of cancer?",
    "What are the side effects of chemotherapy?",
    "How is stomach cancer diagnosed?",
    "What treatments are available for stomach cancer?",
    "What is radiation therapy?",
    "What are the side effects of radiation therapy?",
    "What is melanoma?",
    "How is melanoma diagnosed?",
    "What is osteosarcoma?",
    "How is osteosarcoma treated?",
    "What are the risk factors for cervical cancer?",
    "What is the role of biopsy in cancer diagnosis?",
    "What is cancer staging?",
    "What is chemotherapy?",
    "What are supportive care measures for cancer patients?"
]

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "integer", "enum": [0, 1]}
    },
    "required": ["relevant"]
}


def min_max_norm(arr):
    mn, mx = arr.min(), arr.max()
    return np.zeros_like(arr) if mx == mn else (arr - mn) / (mx - mn + 1e-9)


def judge_chunk_with_ollama(question, chunk_text):
    prompt = (
        "You are an oncology information retrieval evaluator. "
        "Decide whether the retrieved passage contains direct, useful information to answer the question.\n"
        "Return JSON with {\"relevant\": 1} if relevant, or {\"relevant\": 0} if not relevant.\n\n"
        f"Question: {question}\n\n"
        f"Passage:\n{chunk_text[:1500]}"
    )
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": JUDGE_SCHEMA,
        "options": {"temperature": 0}
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    parsed = json.loads(body["message"]["content"])
    return int(parsed["relevant"])


def main():
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE)
    texts = [c["text"] for c in chunks]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    q_embeddings = model.encode(QUESTIONS, convert_to_numpy=True)

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    precomputed = {}
    for idx, q in enumerate(QUESTIONS):
        q_emb = q_embeddings[idx]
        sem = np.dot(embeddings, q_emb) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb) + 1e-9)
        lex = (tfidf_matrix @ vectorizer.transform([q]).T).toarray().flatten()
        concepts = expand_concepts(find_concepts(q))
        ont = np.array([sum(1 for c in concepts if c.lower() in t.lower()) for t in texts], dtype=float)
        if ont.max() > 0:
            ont = ont / ont.max()
        precomputed[q] = (min_max_norm(sem), min_max_norm(lex), ont)

    judge_cache = {}
    summary = {}

    for name, w_sem, w_lex, w_ont in COMBINATIONS:
        print(f"Evaluating {name} using {JUDGE_MODEL}...")
        precisions = []
        for q in QUESTIONS:
            sem, lex, ont = precomputed[q]
            score = w_sem * sem + w_lex * lex + w_ont * ont
            top_indices = np.argsort(score)[::-1][:TOP_K]
            labels = []
            for i in top_indices:
                cid = chunks[i]["chunk_id"]
                if (q, cid) not in judge_cache:
                    judge_cache[(q, cid)] = judge_chunk_with_ollama(q, chunks[i]["text"])
                labels.append(judge_cache[(q, cid)])
            precisions.append(sum(labels) / TOP_K)

        avg_p3 = sum(precisions) / len(precisions)
        summary[name] = {
            "weights": [w_sem, w_lex, w_ont],
            "precision_at_3": round(avg_p3, 4)
        }

    os.makedirs("results", exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"judge_model": JUDGE_MODEL, "results": summary}, f, indent=2)

    best_combo = max(summary.items(), key=lambda x: x[1]["precision_at_3"])
    print("\n" + "=" * 72)
    print(f"LLM-AS-A-JUDGE ABLATION RESULTS (Judge: {JUDGE_MODEL})")
    print("=" * 72)
    for name, stats in summary.items():
        print(f"{name:32s} | Weights: {stats['weights']} | P@3: {stats['precision_at_3']*100:.2f}%")
    print("-" * 72)
    print(f"BEST COMBINATION: {best_combo[0]} -> P@3 = {best_combo[1]['precision_at_3']*100:.2f}%")


if __name__ == "__main__":
    main()