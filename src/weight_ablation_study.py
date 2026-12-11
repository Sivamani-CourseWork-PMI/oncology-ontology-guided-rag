import json
import os
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ontology import find_concepts, expand_concepts

CHUNKS_FILE = "processed_data/chunks_500_standard.json"
EMBEDDINGS_FILE = "processed_data/embeddings_500_standard.npy"
CONTROLLED_LABELS_FILE = "results/controlled_precision_results.json"
ONTOLOGY_LABELS_FILE = "results/ontology_precision_results.json"
OUTPUT_FILE = "results/weight_ablation_results.json"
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


def min_max_norm(arr):
    mn, mx = arr.min(), arr.max()
    return np.zeros_like(arr) if mx == mn else (arr - mn) / (mx - mn + 1e-9)


def load_existing_labels():
    known = {}
    if os.path.exists(CONTROLLED_LABELS_FILE):
        with open(CONTROLLED_LABELS_FILE, encoding="utf-8") as f:
            data = json.load(f).get("500", {})
        for q_info in data.get("questions", []):
            q = q_info["question"]
            for res, lbl in zip(q_info.get("retrieved_results", []), q_info.get("labels", [])):
                known[(q, res["chunk_id"])] = int(lbl)
    return known


def main():
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE)
    texts = [c["text"] for c in chunks]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    q_embeddings = model.encode(QUESTIONS, convert_to_numpy=True)

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    known_labels = load_existing_labels()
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

    summary = {}
    for name, w_sem, w_lex, w_ont in COMBINATIONS:
        print(f"\n{'='*70}\nEvaluating: {name}\n{'='*70}")
        precisions = []
        for q in QUESTIONS:
            sem, lex, ont = precomputed[q]
            score = w_sem * sem + w_lex * lex + w_ont * ont
            top_indices = np.argsort(score)[::-1][:TOP_K]
            labels = []
            for rank, i in enumerate(top_indices, 1):
                cid = chunks[i]["chunk_id"]
                if (q, cid) in known_labels:
                    labels.append(known_labels[(q, cid)])
                else:
                    print(f"\nQ: {q}\n[Rank {rank} | {cid} | {chunks[i]['document_title']}]\n{chunks[i]['text'][:400]}...")
                    while True:
                        ans = input("Relevant? [1=Yes, 0=No]: ").strip()
                        if ans in ("0", "1"):
                            lbl = int(ans)
                            known_labels[(q, cid)] = lbl
                            labels.append(lbl)
                            break
            precisions.append(sum(labels) / TOP_K)
        avg_p3 = sum(precisions) / len(precisions)
        summary[name] = {"weights": [w_sem, w_lex, w_ont], "precision_at_3": round(avg_p3, 4)}

    os.makedirs("results", exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL WEIGHT ABLATION SUMMARY (Paste this output back here)")
    print("=" * 70)
    for name, stats in summary.items():
        print(f"{name:32s} | Weights: {stats['weights']} | P@3: {stats['precision_at_3']*100:.2f}%")


if __name__ == "__main__":
    main()