# 07 · Finnish Document Intelligence

## Purpose and compatibility

Preserve Finnish PDF question answering while adding version comparison. Keep short exceptions and lists, page locations and answers that abstain when unsupported.

## Implementation

Nordic bilingual reader, two dated editions, changed and moved clauses, page-linked retrieval, lexical search and optional offline semantic ranking. Retain folder and single-document input.

Extend Simple_RAG_for_Finnish_text on a local new-gen branch. Preserve the upstream base and keep original command entry points working.

Use the same tested Python core for the loopback web app and batch CLI. Keep long jobs away from interaction handlers. Persist reproducible outputs and never silently substitute fixtures for missing inputs.

## Milestones and evidence

1. Inspect upstream code, pin data, record baseline and risks.
2. Test the computation and file interfaces independently of the browser.
3. Build the interface around a representative real example.
4. Verify edge cases, run offline, measure time and memory, inspect desktop and mobile layouts.
5. Record reproducible commands, screenshots, limitations and the next step. Commit locally.

Review two genuine Finnish editions against manually checked differences. Check moved paragraphs, short negations and additions, fewer than ten passages, unsupported questions and exact citations.

## Source revisions

- [Simple_RAG_for_Finnish_text](https://github.com/juhanimerilehto/Simple_RAG_for_Finnish_text/tree/b8881928d4da9af3295bb3ef36e857adbe2b498e) · main · `b8881928d4da9af3295bb3ef36e857adbe2b498e`
- [cognitive-externalizer](https://github.com/juhanimerilehto/cognitive-externalizer/tree/ecb22be1646afbb77919f9574cdc0ce77a0a291f) · main · `ecb22be1646afbb77919f9574cdc0ce77a0a291f`

Retain attribution and source-specific notices. Do not publish external data, private inputs or model weights as code.
The 2023 code and installation instructions remain available in Git. Earlier .env files are ignored and unused.
Current status · Verified. Review the remaining candidate changes by hand. The small known set is a regression check. Omission does not establish repeal. Scans require OCR. No current entitlement or fee conclusions.

Review build · Keep large files, private sources and full study inputs separate. Use the new-gen review branch without changing the existing default branch.
