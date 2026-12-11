# 20-question comparison: Semantic vs Lexical vs Hybrid

This evaluation patch adds a reproducible 20-question answer evaluation to the Oncology project.

## Files added
- `processed_data/oncology_20qa_reference.json`: 20 prompts and human-written reference answers.
- `src/evaluate_three_retrievers_20qa.py`: runs semantic, TF-IDF lexical, and hybrid retrieval, generates an answer for each method using the same SmolLM2 model, and calculates BLEU-4, ROUGE-L, and retrieval latency.
- `src/calculate_precision_from_labels.py`: calculates mean Precision@3 after relevance labels have been filled.

## Run
From the `Oncology` project root:

```bash
pip install -r requirements.txt
python src/evaluate_three_retrievers_20qa.py
```

The first run may need internet access to download `all-MiniLM-L6-v2` and `SmolLM2-360M-Instruct` if they are not already cached.

## Outputs
The evaluation script creates:
- `processed_data/three_retrievers_20qa_results.json`
- `processed_data/three_retrievers_20qa_metrics.csv`
- `processed_data/precision_at_3_labels_template.csv`

For each question and method, the JSON records top-3 retrieved chunks, the generated answer, BLEU-4, ROUGE-L, and retrieval latency.

## Precision@3 manual relevance labelling
Open `processed_data/precision_at_3_labels_template.csv`. For every retrieved chunk, fill `relevant_1_or_0`:
- `1` = chunk is relevant to answering the question.
- `0` = chunk is not relevant.

Then run:

```bash
python src/calculate_precision_from_labels.py
```

This creates `processed_data/precision_at_3_summary.csv`.

## Fair-comparison controls
- Same 20 questions and same 500-word/100-word-overlap corpus chunks.
- Same top-k = 3.
- Same MiniLM embedding model and same TF-IDF settings.
- Hybrid score = 0.70 × min-max-normalized semantic score + 0.30 × min-max-normalized lexical score.
- Same SmolLM2 generator, prompt template, and deterministic decoding settings for all methods.
- Reference answers are used only for metric calculation; they are NOT passed into the generation prompt.

## Important interpretation
- BLEU-4 and ROUGE-L measure text overlap with the reference answer, not clinical correctness.
- Precision@3 measures retrieved-chunk relevance, not generated-answer quality.
- Review the 20 prompts against the oncology corpus; questions not covered by the 11 source documents may fairly produce low retrieval/answer scores.
- Review generated medical content for factual correctness before reporting it.
- Retrieval latency excludes LLM generation time. It includes query embedding time for semantic retrieval and both query embedding and TF-IDF query scoring for hybrid retrieval; lexical retrieval includes TF-IDF query scoring.
