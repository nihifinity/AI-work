# RAG Evaluation Techniques

Retrieval-Augmented Generation (RAG) systems combine a retrieval component with a generative language model. Evaluate both parts independently and measure the complete application, because strong retrieval does not guarantee a useful answer and strong generation does not compensate for missing evidence.

## Evaluation Layers

| Layer | Purpose | Typical metrics |
| --- | --- | --- |
| Retrieval | Check whether relevant documents or passages are found | Recall@K, Precision@K, MRR, NDCG |
| Generation | Check whether the answer follows the retrieved context | Faithfulness, answer relevance, completeness |
| End-to-end | Check whether users receive correct answers | Accuracy, task success, groundedness, latency |

## 1. Build an Evaluation Dataset

A representative dataset should contain:

- The user's question or task.
- One or more relevant source passages.
- The expected answer or key facts.
- Relevant document or passage IDs.
- The query type, such as factual, summarization, comparison, or multi-hop.
- Edge cases, including ambiguity and questions with no answer in the corpus.

Keep three dataset splits:

- **Development:** iteratively tune chunking, retrieval, and prompts.
- **Test:** compare candidate configurations without repeated tuning.
- **Production/adversarial:** include real unanswered or difficult queries.

Avoid allowing chunks from the same source to appear in both retrieval and evaluation splits if they would leak information.

## 2. Evaluate Retrieval

Run retrieval for every evaluation question and inspect the returned passages before evaluating the language model.

### Recall@K

Recall@K measures the fraction of relevant passages found among the top `K` results.

```text
Recall@K = relevant passages in top K / total relevant passages
```

### Precision@K

Precision@K measures the fraction of the top `K` results that are relevant.

```text
Precision@K = relevant passages in top K / K
```

### Mean Reciprocal Rank

MRR emphasizes the rank of the first relevant result.

```text
MRR = mean(1 / rank of first relevant result)
```

### NDCG

Normalized Discounted Cumulative Gain accounts for both the relevance degree and rank. It gives more credit to highly relevant passages near the top.

### Retrieval Metrics to Track

- Recall@5, Recall@10, and Recall@20
- Mean Reciprocal Rank
- NDCG@5 or NDCG@10
- Hit rate
- Empty retrieval rate
- Retrieval latency
- Index and embedding coverage

## 3. Evaluate Answer Quality

Compare a generated answer with the source context and, when available, a reference answer.

### Faithfulness or Groundedness

The answer should be supported by the retrieved context. Unsupported or contradictory claims count as hallucinations.

Useful checks include:

- Claim extraction and verification against retrieved passages.
- Citation verification.
- Natural-language entailment scoring.
- Human judgment for ambiguous or nuanced answers.

### Answer Relevance

The answer should address the user's question and avoid excessive unrelated material.

### Answer Completeness

The answer should include all required facts. Compare against a reference answer or an explicit answer rubric.

### Correctness

For factual questions, determine whether the answer matches the accepted facts. For open-ended answers, use a rubric that evaluates required facts, errors, and omissions.

### Citation Quality

Evaluate whether:

- The citations exist.
- They support the cited claim.
- They include sufficient context.
- Important claims are cited.
- No false citations are introduced.

## 4. Evaluate the Entire RAG Pipeline

End-to-end evaluation should call the same retrieval, prompt, model, and response-formatting path used by the application.

Measure:

- Task or response accuracy
- Groundedness
- Refusal correctness
- Citation correctness
- Human usefulness
- End-to-end latency
- Token usage and cost
- Failure rate

For a question with no answer in the corpus, a good RAG system should usually say that the answer is unavailable rather than fabricate it.

## 5. Offline Metrics

Offline evaluation is repeatable and is suitable for regression testing.

### Lexical Metrics

- Exact match
- Token-level precision and recall
- BLEU
- ROUGE
- METEOR

Lexical metrics are useful for constrained or reference-based tasks, but they do not fully represent semantic correctness. Paraphrases and valid alternative answers may receive low scores.

### Semantic Metrics

- Embedding similarity
- Natural-language entailment
- LLM-as-judge ratings
- Claim-level precision and recall

Semantic metrics are more flexible, but require calibration. An independent human review should verify that they agree with real quality.

### LLM-as-Judge

Use a separate judge prompt or model to score outputs on:

- Relevance
- Groundedness
- Completeness
- Hallucination
- Citation support
- Style and safety

For reproducible results:

- Use a fixed prompt and model version.
- Use structured JSON output.
- Include a clear rubric and examples.
- Randomize or balance output presentation.
- Test inter-rater agreement.
- Report confidence intervals or enough samples to show stability.
- Run the judge repeatedly for uncertain or critical cases.

LLM judges can inherit model, prompt, and dataset biases. They should supplement, not replace, human evaluation.

## 6. Human Evaluation

Use human evaluation for requirements that automated metrics cannot reliably measure:

- Usefulness
- Trustworthiness
- Subtle factual errors
- Complex reasoning
- Domain-specific correctness
- Safety and policy compliance

A practical rubric assigns separate scores for:

| Score | Meaning |
| --- | --- |
| 0 | Incorrect or unsupported |
| 1 | Partially correct with major omissions or minor unsupported detail |
| 2 | Correct, complete, and grounded |

Use at least two reviewers for a representative sample. Measure agreement and resolve disagreements before finalizing labels.

## 7. Error Analysis

Group failures into actionable categories:

- Query formulation or intent classification
- Chunking lost required context
- Embedding mismatch
- Retriever missed relevant passages
- Retrieved content exceeded the context window
- Prompt ignored or contradicted evidence
- Context contained conflicting information
- Citation or formatting error
- Hallucinated fact
- Refusal when an answer was possible
- Answer when the source did not support one

For every result, record:

```text
Question
Retrieved passages
Relevant passages
Answer
Reference answer
Generated claims
Supported claims
Failure category
Latency
Cost
```

This makes it possible to identify whether the dominant issue is retrieval, ranking, context assembly, generation, or user interface behavior.

## 8. Online Evaluation

Offline tests cannot capture all real usage. Add controlled production measurement when appropriate.

### Indicators

- User satisfaction ratings
- Answer copy or download rate
- Follow-up or reformulation rate
- Human escalation rate
- Citation opens
- Thumbs-up or thumbs-down feedback
- Task completion

### Safe Experimentation

- Use explicit experiment identifiers.
- Randomize users or sessions consistently.
- Evaluate retrieval and answer quality separately.
- Compare against a fixed baseline.
- Prevent prompts or document versions from changing silently.
- Protect user and document privacy.
- Stop an experiment if a safety or correctness failure occurs.

## 9. Recommended Evaluation Flow

1. Create a representative labeled question set.
2. Split the set into development and test collections.
3. Establish a baseline retrieval configuration.
4. Measure Recall@K, MRR, NDCG, and latency.
5. Inspect retrieval failures and improve chunking or ranking.
6. Measure answer faithfulness, relevance, completeness, and citation quality.
7. Run end-to-end tests with the complete RAG pipeline.
8. Calibrate automated judges with human labels.
9. Re-run the test suite for every prompt, index, model, or retrieval change.
10. Monitor key metrics in production.

## Example Metric Schema

```json
{
  "question_id": "q-001",
  "query": "What is the policy effective date?",
  "retrieved_ids": ["doc-12-chunk-3", "doc-12-chunk-4"],
  "relevant_ids": ["doc-12-chunk-3"],
  "answer": "The policy is effective from January 1, 2026.",
  "reference_answer": "January 1, 2026",
  "retrieval": {
    "recall_at_5": 1.0,
    "mrr": 1.0,
    "ndcg_at_5": 1.0
  },
  "generation": {
    "faithfulness": 1.0,
    "answer_relevance": 1.0,
    "completeness": 1.0,
    "citation_correct": true
  },
  "end_to_end": {
    "correct": true,
    "latency_ms": 430,
    "cost_usd": 0.004
  }
}
```

## Regression Suite

A RAG evaluation suite should include:

- Common user queries
- Hard retrieval queries
- Multi-hop questions
- Long documents and large result sets
- Ambiguous queries
- Queries with no answer
- Contradictory source passages
- Stale or outdated documents
- Conflicting citations
- Table, image, or structured-document content
- Domain terminology
- Private or permission-restricted content
- Prompt-injection attempts

Comparison reports should show metric changes between versions, the number of improved and degraded questions, and examples from both groups.
