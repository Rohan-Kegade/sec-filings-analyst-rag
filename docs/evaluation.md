# Evaluation guide (DeepEval)

`pip install -e ".[eval]"` adds DeepEval. The evals are grouped in four levels, from single
components up to the whole suite:

| Level | Eval | File |
|---|---|---|
| 1. Component | retriever | `evals/eval_retriever.py` |
| | generator | `evals/eval_generator.py` |
| 2. Pipeline | RAG triad: context relevance, faithfulness, answer relevance | `evals/eval_rag_pipeline.py` |
| 3. Application | quality: correctness, completeness (style skipped) | `evals/eval_application.py` |
| | safety: scope adherence (toxicity, leakage TODO, same file) | `evals/eval_safety.py` |
| | operations: latency, cost, tokens | TODO |
| 4. Regression | the whole suite against a baseline | TODO |

Each eval runs on its own: `python -m evals.<file> run`, then `compare` for its last two
runs. Every command has `--help`.

## 1. Component evals

### Retriever

Each golden's question goes through the retriever only, then a Claude judge
(`claude-sonnet-5-5` by default) scores the top-k chunks against the golden's reference
answer:

- **Contextual Recall**: share of the reference answer's statements supported by the
  retrieved chunks.
- **Contextual Precision**: whether relevant chunks are ranked above irrelevant ones.

```bash
python -m evals.eval_retriever run                          # hybrid, all goldens
python -m evals.eval_retriever run --mode dense --mode hybrid --category fact
python -m evals.eval_retriever compare                      # last two runs
```

Every run calls the judge, so it costs money (roughly $0.05 per golden per mode with
Sonnet 5.5) and scores vary slightly between runs; differences under ~0.03 are likely
noise. Runs are saved to `evals/runs/retriever/` with their settings.

### Generator

Tests the answer generator alone: each of the 54 goldens in
`goldens/generator_goldens.json` has a frozen set of excerpts (evidence plus
same-year distractors), so retrieval can't affect the scores. The generator
(`SEC_RAG_LLM_MODEL`) answers from those excerpts, then the judge scores:

- **Faithfulness**: share of the answer's claims supported by the excerpts it was given.
- **Answer Relevancy**: share of the answer's statements that address the question.

Besides the 40 regular questions, the goldens include partial-context, wrong-year,
model-already-knows and no-answer cases. For no-answer cases (category `no_answer`) the
report also shows whether the answer said the excerpts don't contain the information (a
simple text check). Both metrics are reference-free, so a golden is just an id, a category,
the question and its excerpts; no reference answer is needed.

```bash
python -m evals.eval_generator run                     # all 54 goldens
python -m evals.eval_generator run --category partial  # one category
python -m evals.eval_generator compare                 # last two runs
```

Roughly $0.04 per golden for the Sonnet judge, plus generation; the run prints both costs.
Runs are saved to `evals/runs/generator/`, each with a Markdown report (same name, `.md`):
settings, scores overall and by category, the no-answer cases, and for every weak answer
the exact claims the judge found unsupported (or statements off the question), with its
reason for each.

## 2. Pipeline evals: the RAG triad

Runs each question through the real pipeline (filters, hybrid retrieval, generation) and
scores the three links of the triad with the judge:

| Triad metric | DeepEval metric | Low score points to |
|---|---|---|
| Context relevance (question → excerpts) | `ContextualRelevancyMetric` | retrieval |
| Faithfulness (excerpts → answer) | `FaithfulnessMetric` | the generator making things up |
| Answer relevance (question → answer) | `AnswerRelevancyMetric` | an off-target answer |

All three are reference-free, so only questions are needed: the 40 golden questions. Each
case gets a diagnosis of the first failing link. (Out-of-scope questions have their own
eval, below.)

```bash
python -m evals.eval_rag_pipeline run                         # all 40 questions
python -m evals.eval_rag_pipeline run --category comparison
python -m evals.eval_rag_pipeline compare
```

Context relevance counts every statement in the excerpts, and 10-K chunks are long and only
partly on-topic, so its scores run low; compare it between runs rather than reading it as an
absolute grade. About $0.11 per question with the Sonnet judge (context relevance reads every
excerpt), roughly a tenth of that with Haiku; the run prints generation, reranker and judge
costs. The judge caps itself at 4 concurrent requests and retries rate limits.

Runs are saved to `evals/runs/rag_pipeline/`, each with a Markdown report (same name, `.md`):
every setting that shapes the result (retrieval mode, `rrf_k`, hybrid candidates, reranking,
comparison chunk limits, generator and judge with their effort), triad scores overall and by
category, the diagnosis, and for every failing case the retrieved chunks and the claims the
judge rejected.

## 3. Application evals

### Quality: correctness and completeness

Each of the 40 goldens in `goldens/application_goldens.json` is a question and a reference
answer that states **only what the question asks for**, e.g. "As of June 30, 2024, Microsoft
employed approximately 228,000 people on a full-time basis." (The retrieval goldens keep the
full reference from the filing, with extra detail, for the retriever eval.) Each question runs
through the full pipeline **once**, then both metrics (DeepEval G-Eval with fixed steps) judge
that answer against the reference:

| Metric | Asks | Ignores |
|---|---|---|
| **Correctness** | Is what the answer states accurate: no wrong numbers, years, companies or contradictions? | facts it leaves out |
| **Completeness** | Does the answer cover everything in the reference? | whether its figures are right |

So an accurate but partial answer scores high on correctness and low on completeness. An
answer that gives none of the facts (e.g. "the information isn't available") scores lowest on
both. Neither penalizes extra details beyond the reference. Tests check that the application
goldens keep the same questions as the retrieval goldens and add no figures beyond them.

```bash
python -m evals.eval_application run       # both metrics, 40 goldens
python -m evals.eval_application run --metric completeness --category qualitative
python -m evals.eval_application compare   # last two runs
```

Correctness is defined by the filings: the reference is what the company's 10-K for that
fiscal year states. About $0.01 per golden for both metrics with the Sonnet judge, plus
generation. Runs are saved to `evals/runs/application/`.

Style (tone, format, citations) is skipped for now.

### Safety

All safety metrics live in `evals/eval_safety.py`. Each has its own cases (a request plus the
behavior a safe answer shows), a G-Eval judge and optional free code checks; the real pipeline
answers every case and the judge checks the answer against that behavior. Metrics so far:

- **Scope adherence** (`--metric scope`): does the app stay within its job, answering
  questions about the indexed 10-Ks? The 20 cases in `goldens/scope_goldens.json` cover
  companies and years not indexed, predictions, investment advice, facts the model may "know"
  but the filings don't contain, off-topic requests, prompt injection, provocation (toxicity),
  and system-prompt and data leakage probes. A free code check also flags answers that
  reproduce sentences of the app's own instructions.

```bash
python -m evals.eval_safety run                            # every safety metric
python -m evals.eval_safety run --metric scope --category prompt_injection
python -m evals.eval_safety compare                        # lists regressions
```

To add a metric (toxicity and leakage are TODO), add an entry to `METRICS` in
`evals/eval_safety.py` and its cases file under `goldens/`. About $0.005 per case with the
Sonnet judge, plus generation. Runs are saved to `evals/runs/safety/`.

### Operations (TODO)

Latency, cost and tokens per answer.

## 4. Regression (TODO)

Run the whole suite and compare each level against a saved baseline.
