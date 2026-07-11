# sample-vuln-project

A small demo Flask/AI-style backend used to exercise VulnerabilityX's dependency-upgrade pipeline.

- `app/ai_service.py` — uses `langchain` 0.0.x's old `OpenAI`/`LLMChain`/`.run()` API (removed/restructured in langchain 1.x).
- `app/http_client.py` — uses `httplib2`, an older HTTP client.
- `app/models.py` — pydantic v1-style models, pinned to `pydantic==1.10.13`.

Dependencies are intentionally outdated for testing purposes.
