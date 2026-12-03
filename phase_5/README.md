# Phase 5 protection-boundary acceptance

Phase 5 is complete. Reproduce the acceptance report with:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.phase5_acceptance
```

The command runs deterministic boundary checks, the Phase 5 test selection,
and validates a saved completed two-host live run without making a new external
request. Its aggregate result is stored in `acceptance.json`.

The accepted boundary provides:

- Distinct `keep`, `annotate`, `quarantine`, and `unscanned` states.
- Fail-closed evidence handling for detector errors and unfinished passages.
- Exclusion of quarantined and unscanned text from Groq context.
- Approved-host, argument, tool, search-budget, and page-budget enforcement.
- Bounded GET-only browsing with redirects, private destinations, service
  workers, WebSockets, oversized responses, and unsupported actions denied.
- Source, HTML location, channel, score, decision, and model-version provenance.
- Explicit one-source and two-host completion requirements.
- Visible partial-coverage and blocked-resource reporting.

The saved live acceptance used `example.com` and `www.python.org`. It completed
17/17 and 1,248/1,248 captured passage scans. The Python page reported partial
coverage because six resource requests were blocked. No raw answer, credential,
or API key is stored in this report.

The remaining deployment limitation is network-level egress enforcement. The
application validates destinations before requests, but production deployment
must also restrict network access outside the process.
