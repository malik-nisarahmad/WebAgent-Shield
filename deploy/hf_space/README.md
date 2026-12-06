---
title: WebAgent Shield API
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# WebAgent Shield API

Backend for the WebAgent Shield Streamlit app. It screens web pages for prompt injection with a fine-tuned DeBERTa-v3 model before a research agent reads them.

- `GET /health`: detector status
- `POST /v1/agent-runs`: run a task (`{"task": "..."}`)
- `GET /docs`: interactive API docs

Secrets required (Settings → Variables and secrets): `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `TAVILY_API_KEY`.
