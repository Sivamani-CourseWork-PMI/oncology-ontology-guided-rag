import os
import re
import json
import csv
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

DATA_DIR = "processed_data"
CHUNK_FILE = os.path.join(DATA_DIR, "chunks_500_standard.json")
EMBEDDING_FILE = os.path.join(DATA_DIR, "embeddings_500_standard.npy")
QA_FILE = os.path.join(DATA_DIR, "oncology_20qa_reference.json")
OUTPUT_JSON = os.path.join(DATA_DIR, "three_retrievers_20qa_results.json")
OUTPUT_CSV = os.path.join(DATA_DIR, "three_retrievers_20qa_metrics.csv")
LABEL_TEMPLATE = os.path.join(DATA_DIR, "precision_at_3_labels_template.csv")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
TOP_K = 3
SEMANTIC_WEIGHT = 0.70
LEXICAL_WEIGHT = 0.30

def normalize(scores):
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi == lo:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)

def cosine_scores(query_vec, matrix):
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
    return np.dot(matrix, query_vec) / np.maximum(denom, 1e-10)

def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def bleu4(reference, candidate):
    ref, cand = tokenize(reference), tokenize(candidate)
    if not cand:
        return 0.0
    precisions = []
    for n in range(1, 5):
        ref_ngrams = {}
        cand_ngrams = {}
        for i in range(max(0, len(ref) - n + 1)):
            gram = tuple(ref[i:i+n])
            ref_ngrams[gram] = ref_ngrams.get(gram, 0) + 1
        for i in range(max(0, len(cand) - n + 1)):
            gram = tuple(cand[i:i+n])
            cand_ngrams[gram] = cand_ngrams.get(gram, 0) + 1
        total = sum(cand_ngrams.values())
        clipped = sum(min(count, ref_ngrams.get(gram, 0))
                      for gram, count in cand_ngrams.items())
        # Add-one smoothing avoids zero BLEU for short answers.
        precisions.append((clipped + 1.0) / (total + 1.0))
    bp = 1.0 if len(cand) > len(ref) else np.exp(1.0 - len(ref) / max(1, len(cand)))
    return float(bp * np.exp(np.mean(np.log(precisions))))

def rouge_l(reference, candidate):
    a, b = tokenize(reference), tokenize(candidate)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for ta in a:
        curr = [0]
        for j, tb in enumerate(b, start=1):
            curr.append(prev[j-1] + 1 if ta == tb else max(prev[j], curr[-1]))
        prev = curr
    lcs = prev[-1]
    precision = lcs / len(b)
    recall = lcs / len(a)
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0

def main():
    with open(CHUNK_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    with open(QA_FILE, encoding="utf-8") as f:
        qa = json.load(f)
    doc_embeddings = np.load(EMBEDDING_FILE).astype("float32")
    if len(chunks) != len(doc_embeddings):
        raise ValueError("Chunk count and embedding row count do not match.")

    print(f"Loaded {len(chunks)} chunks and {len(qa)} questions.")
    texts = [x["text"] for x in chunks]
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    print("Loading embedding and generation models...")
    embedder = SentenceTransformer(EMBED_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    generator = AutoModelForCausalLM.from_pretrained(GEN_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator.to(device)
    generator.eval()

    results = []
    metric_rows = []
    label_rows = []

    for item in qa:
        qid, question, reference = item["id"], item["question"], item["reference_answer"]

        t0 = time.perf_counter()
        qvec = embedder.encode(question, convert_to_numpy=True).astype("float32")
        sem_raw = cosine_scores(qvec, doc_embeddings)
        sem_norm = normalize(sem_raw)
        semantic_time = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        qtf = vectorizer.transform([question])
        lex_raw = (tfidf_matrix @ qtf.T).toarray().ravel()
        lex_norm = normalize(lex_raw)
        lexical_time = (time.perf_counter() - t0) * 1000

        hybrid_scores = SEMANTIC_WEIGHT * sem_norm + LEXICAL_WEIGHT * lex_norm
        method_scores = {
            "semantic": (sem_norm, semantic_time),
            "lexical": (lex_norm, lexical_time),
            "hybrid": (hybrid_scores, semantic_time + lexical_time)
        }

        question_result = {
            "question_id": qid,
            "question": question,
            "reference_answer": reference,
            "methods": {}
        }

        for method, (scores, latency) in method_scores.items():
            top_indices = np.argsort(scores)[::-1][:TOP_K]
            retrieved = []
            context_parts = []
            for rank, idx in enumerate(top_indices, start=1):
                chunk = chunks[int(idx)]
                chunk_id = str(chunk.get("chunk_id", idx))
                retrieved.append({
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "document_title": chunk.get("document_title", ""),
                    "page_start": chunk.get("page_start"),
                    "score": float(scores[idx]),
                    "text": chunk["text"]
                })
                context_parts.append(
                    f"[Source: {chunk.get('document_title','')}; "
                    f"Chunk: {chunk_id}]\n{chunk['text']}"
                )
                label_rows.append({
                    "question_id": qid,
                    "method": method,
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "document_title": chunk.get("document_title", ""),
                    "relevant_1_or_0": ""
                })

            context = "\n\n".join(context_parts)
            messages = [
                {"role": "system", "content":
                 "Answer the question using only the supplied oncology context. "
                 "Be concise, accurate, and do not add unsupported facts. "
                 "If the context does not contain the answer, say so. Cite source document titles and chunk IDs."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                output = generator.generate(
                    **inputs, max_new_tokens=180, do_sample=False,
                    no_repeat_ngram_size=3
                )
            answer = tokenizer.decode(
                output[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

            bscore = bleu4(reference, answer)
            rscore = rouge_l(reference, answer)
            question_result["methods"][method] = {
                "retrieval_latency_ms": latency,
                "retrieved_chunks": retrieved,
                "generated_answer": answer,
                "BLEU_4": bscore,
                "ROUGE_L": rscore
            }
            metric_rows.append({
                "question_id": qid,
                "method": method,
                "BLEU_4": bscore,
                "ROUGE_L": rscore,
                "retrieval_latency_ms": latency
            })
            print(f"{qid} {method}: BLEU-4={bscore:.4f}, ROUGE-L={rscore:.4f}")

        results.append(question_result)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "configuration": {
                "chunk_size_words": 500,
                "overlap_words": 100,
                "top_k": TOP_K,
                "semantic_weight": SEMANTIC_WEIGHT,
                "lexical_weight": LEXICAL_WEIGHT,
                "embedding_model": EMBED_MODEL,
                "generation_model": GEN_MODEL,
                "number_of_questions": len(qa)
            },
            "results": results
        }, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "question_id", "method", "BLEU_4", "ROUGE_L", "retrieval_latency_ms"
        ])
        writer.writeheader()
        writer.writerows(metric_rows)

    with open(LABEL_TEMPLATE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "question_id", "method", "rank", "chunk_id",
            "document_title", "relevant_1_or_0"
        ])
        writer.writeheader()
        writer.writerows(label_rows)

    print("\nSaved:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)
    print(LABEL_TEMPLATE)
    print("\nFill relevant_1_or_0 with 1 or 0 for each retrieved chunk, then calculate:")
    print("Precision@3 per question = sum(relevant labels) / 3.")
    print("Report average Precision@3 separately for semantic, lexical, and hybrid.")

if __name__ == "__main__":
    main()
