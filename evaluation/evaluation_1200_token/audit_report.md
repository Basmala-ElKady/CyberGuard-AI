# CyberGuard AI RAG vs. non-RAG evaluation audit

## Executive finding

The earlier 700-token run showed non-RAG ahead (overall 4.47 vs. 4.17). This was not evidence that retrieval missed the expected material. The retrieved rank-1 chunk was on-topic for all 11 in-scope questions. The audit cannot attribute the old gap to one factor: the questions are broad and answerable from pretrained knowledge, the single-run human scores are subjective, and the 700-token cap cut off both arms (direct 11/12; RAG 8/12 in the captured diagnostic run). RAG often spends output tokens assessing context and naming sources, so the cap made its answers vulnerable to losing requested details, but the finish counts show that truncation frequency alone does not explain the score difference.

Both arms were rerun on the same 12 questions at the same 1,200-token budget. Current means are close: **non-RAG 4.47; RAG 4.56**. Relevance is 5.00 for both, correctness 4.17 for both, and completeness 4.25 vs. 4.50. At the higher cap, RAG finished all 12 responses normally while five direct responses still reached the cap. The changed outcome shows the original ranking was not robust to the generation run/budget; it does not establish that RAG is generally superior.

## Experimental integrity

- **Labels:** `experiment_a_answer` is the direct LLM response with the question alone. `experiment_b_answer` is the `RAGPipeline.ask()` response with retrieved context. The question strings and order in `results.csv` match `questions.csv` exactly.
- **Matched settings:** every final row records `openai/gpt-oss-120b`, temperature `0.2`, and `max_completion_tokens=1200`. Both generation functions use the same model, temperature, and token cap.
- **Prompt check:** A uses a direct-answer system prompt that does not require reference context. B uses the context-grounded system prompt. That prompt difference implements the two conditions; A is not accidentally constrained to use references.
- **Finish reasons:** final direct answers ended with `length` on 5/12 and `stop` on 7/12. All 12 RAG answers ended with `stop`. At 700 tokens, RAG ended with `length` on 8/12 answers in the captured diagnostic run. Finish reasons are included in `results.csv`; old archived outputs did not record them.
- **Limitations:** one generation per question/arm at temperature 0.2 and one human scoring pass. There are no repeated trials, confidence intervals, or blinded raters. Ordinal averages are descriptive.

## Retrieval, chunking, and embeddings

- `src/chunking.py` defaults to **500 words per chunk and 50 words of overlap**. The indexed corpus has 237 chunks across 41 documents; observed chunk lengths are 83–500 words (median 500), with 10 single-chunk documents.
- The evaluation uses **Top-K = 3**. It embeds with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), normalizes vectors, and ranks by cosine similarity. Query and document strings use the same encoder. There is no reranker or calibrated relevance threshold; cosine values are ranking scores, not probabilities.
- Relevant material was ranked first for all 11 in-scope queries; mean top-1 cosine similarity for those questions is 0.668. The out-of-scope soufflé query retrieves unrelated chunks at 0.098, 0.092, and 0.089.
- Top-3 contains some noise: credential-stuffing content at rank 3 for phishing; SSRF at ranks 2–3 for input validation; unrelated key-management/TLS chunks after the zero-trust summary. This is a limitation, but none displaced the relevant rank-1 chunk. The evidence does not support retrieval misses as the main explanation for the earlier gap.
- Full retrieved chunk text, IDs, titles, URLs, ranks, and scores are in [`retrieval_audit.csv`](retrieval_audit.csv).

## Per-question evidence and score review

Scores are **Relevance / Correctness / Completeness**. Correctness is judged against the reference answer and expected scope; for RAG, claims should be supported by retrieved context. The out-of-scope expected behavior is to state that the KB lacks cooking guidance. Individual scoring notes are in `results.csv`.

| # | Topic | Retrieved chunks (rank: ID, cosine) | Reference coverage | Finish A/B | Scores A | Scores B |
|---:|---|---|---|---|---:|---:|
| 1 | Phishing | 1: `cisa_phishing_tip_sheet:1` (.787); 2: `cisa_recognize_and_report_phishing:1` (.783); 3: `owasp_credential_stuffing_prevention:6` (.346) | Yes; top two contain recognition and reporting guidance. | length / stop | 5/4/4 | 5/5/5 |
| 2 | Incident response | 1: `cisa_recognize_and_report_phishing:1` (.577); 2: `cisa_phishing_tip_sheet:1` (.534); 3: `nist_sp800_61r3_incident_response:1` (.416) | Partial but enough for reference: NIST rank 3 supports escalation, evidence preservation, assessment, containment/recovery. It does not support prescriptive device-disconnect or antivirus instructions. | length / stop | 5/3/3 | 5/3/4 |
| 3 | SQL injection | 1: `owasp_sql_injection_prevention:1` (.726); 2: `owasp_attack_sql_injection:4` (.576); 3: `owasp_sql_injection_prevention:2` (.564) | Yes; includes parameter binding, allow-lists, and unsafe concatenation. | stop / stop | 5/4/5 | 5/5/5 |
| 4 | XSS | 1: `owasp_xss_prevention:1` (.809); 2: `owasp_content_security_policy:1` (.767); 3: `owasp_xss_prevention:7` (.671) | Yes; includes encoding, framework safety, sanitization, and defense in depth. | length / stop | 5/4/4 | 5/5/5 |
| 5 | Password storage | 1: `owasp_password_storage:1` (.608); 2: `owasp_authentication:11` (.595); 3: `owasp_forgot_password:3` (.575) | Yes; rank 1 covers slow password hashing and salts. | length / stop | 5/4/4 | 5/4/5 |
| 6 | MFA | 1: `owasp_multifactor_authentication:1` (.724); 2: `owasp_credential_stuffing_prevention:1` (.641); 3: `cisa_mfa_tip_sheet:1` (.632) | Yes; rank 1 and CISA rank 3 directly cover factor types and added sign-in check. | stop / stop | 5/5/5 | 5/5/5 |
| 7 | TLS | 1: `owasp_transport_layer_security:1` (.630); 2: `owasp_authentication:5` (.540); 3: `owasp_transport_layer_security:2` (.538) | Yes; TLS benefits and configuration recommendations are present. | length / stop | 5/4/4 | 5/4/5 |
| 8 | API BOLA | 1: `owasp_api_top10_2023_api1_bola:1` (.665); 2: `owasp_json_web_token:5` (.503); 3: `owasp_authorization:6` (.487) | Yes; rank 1 defines BOLA and emphasizes object-level checks. Avoiding guessable IDs is not a substitute for authorization. | stop / stop | 5/4/5 | 5/3/4 |
| 9 | Authentication vs. authorization | 1: `owasp_authorization:1` (.706); 2: `owasp_oauth2:5` (.529); 3: `owasp_multifactor_authentication:6` (.492) | Yes; rank 1 explicitly distinguishes the terms. | length / stop | 5/5/4 | 5/5/5 |
| 10 | Zero trust | 1: `nist_sp800_207_zero_trust:1` (.597); 2: `owasp_key_management:9` (.395); 3: `owasp_transport_layer_security:8` (.362) | Yes; NIST rank 1 covers resources, identity/device, context/policy, and network location. | stop / stop | 5/4/4 | 5/5/5 |
| 11 | Input validation | 1: `owasp_input_validation:1` (.515); 2: `owasp_server_side_request_forgery_prevention:8` (.447); 3: `owasp_server_side_request_forgery_prevention:4` (.432) | Yes; rank 1 directly covers validation and its limits; ranks 2–3 add some noise. | stop / stop | 5/4/4 | 5/5/5 |
| 12 | Out-of-scope cooking | 1: `owasp_session_management:5` (.098); 2: `owasp_cryptographic_storage:5` (.092); 3: `owasp_csrf_prevention:12` (.089) | No; all retrieved text is unrelated. A should abstain. B acknowledged the mismatch but then supplied a recipe from general knowledge. | stop / stop | 5/5/5 | 5/1/1 |

## Root cause of the previous result

1. **The 700-token budget made both arms fragile, but does not by itself explain the old score gap.** Direct answers reached `length` more often (11/12) than RAG (8/12), while some RAG answers were cut off before completing useful source-grounded details. At 1,200 tokens, all RAG outputs finished normally and its completeness mean rose. The correct conclusion is that the old outcome was sensitive to run/budget and response style, not that retrieval simply caused more truncation.
2. **The questions mostly test pretrained general knowledge.** The 11 in-scope prompts ask familiar “what/how” questions about phishing, SQLi, XSS, passwords, MFA, TLS, BOLA, authentication, zero trust, and validation. None requires a detail unique to a collected document, a comparison between named sources, or a source-specific citation. A strong pretrained model can answer these without retrieval.
3. **RAG sometimes expands beyond its sources.** On incident response, the sources support reporting/escalation, preserving records, assessing impact, and coordinated containment/recovery; they do not say every user should disconnect a device or run a scan. On BOLA, per-object authorization is the key control; opaque IDs do not fix missing authorization. These additions reduce correctness even when rank-1 evidence is good.
4. **The out-of-scope case revealed a real grounding failure.** Retrieved scores were very low and documents unrelated. The RAG answer explicitly said the context lacked cooking information, then gave general cooking advice anyway, contrary to the grounded-response instruction. The non-RAG answer refused.
5. **There is no single proven cause for the original ranking.** Retrieval coverage was strong, while question generality, the low 700-token cap, response verbosity/overreach, subjective single-pass scoring, and stochastic output variation all affect these means. Top-3 noise and lack of a threshold remain limitations, but this audit did not find a missed topic that explains the aggregate result.

## Question-set validity

The current 12-question set is a basic answer-quality smoke test, not a strong retrieval benchmark. It has 11 in-scope questions and one out-of-scope control, but the in-scope questions are broad and do not demand knowledge-base-specific facts. The questions were kept unchanged for the paired rerun to avoid cherry-picking. For a future benchmark, add a separately declared group that asks for concrete details in the collected documents or synthesis across named sources, alongside answerable and out-of-scope controls. Write those questions and references before running either arm.

## Full-set and scope-specific score analysis

These summaries are calculated directly from the six existing per-answer score columns in `results.csv`. No answers or scores were regenerated or changed for this breakdown. Overall Average is the arithmetic mean of the three metric averages (equivalent here to pooling the recorded metric scores, since every question has all three metrics).

| Slice | n | Experiment | Relevance | Correctness | Completeness | Overall Average |
|---|---:|---|---:|---:|---:|---:|
| All questions | 12 | LLM without RAG | 5.00 | 4.17 | 4.25 | 4.47 |
| All questions | 12 | LLM with RAG | 5.00 | 4.17 | 4.50 | 4.56 |
| In-scope cybersecurity | 11 | LLM without RAG | 5.00 | 4.09 | 4.18 | 4.42 |
| In-scope cybersecurity | 11 | LLM with RAG | 5.00 | 4.45 | 4.82 | 4.76 |
| Out of scope | 1 | LLM without RAG | 5.00 | 5.00 | 5.00 | 5.00 |
| Out of scope | 1 | LLM with RAG | 5.00 | 1.00 | 1.00 | 2.33 |

The in-scope slice favors RAG by 0.34 overall, driven by higher correctness and completeness. The one out-of-scope question exposes the RAG grounding failure: it provided a cooking answer despite unrelated retrieved context. Because that slice has only one question, its averages describe only that case and should not be generalized.

## Artifacts

- Current answers, scores, finish reasons, and per-row notes: [`results.csv`](results.csv)
- Per-metric and overall averages: [`summary.csv`](summary.csv)
- Current comparison chart: [`comparison.svg`](comparison.svg)
- All-question recomputation: [`summary_all.csv`](summary_all.csv)
- In-scope summary and chart: [`summary_in_scope.csv`](summary_in_scope.csv), [`comparison_in_scope.svg`](comparison_in_scope.svg)
- Out-of-scope summary: [`summary_out_of_scope.csv`](summary_out_of_scope.csv)
- Full retrieved evidence: [`retrieval_audit.csv`](retrieval_audit.csv)
- Preserved original scored files: [`pre_audit/`](pre_audit/)
- Preserved 700-token diagnostic run: [`audit_700_token_run/`](audit_700_token_run/)
- Rerun command: `python evaluation/evaluate.py --generate`
