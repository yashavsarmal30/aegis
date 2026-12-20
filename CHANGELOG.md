# Changelog

All notable changes to **Aegis AI** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-21

### Added
- **Aegis AI Gateway (`aegis_server`)** — OpenAI-compatible AI security gateway supporting 24+ providers, virtual keys, budgets, failover, semantic caching, MCP gateway, OpenTelemetry, and built-in analytics dashboard.
- **Guardrail Runtime (`aegis_guard`)** — Deterministic policy engine (HTTP `:8091` / gRPC `:8092`) with prompt-injection detection, PII redaction (SSN, credit card, email), modality extraction, and RAG chunk screening.
- **Agentic Policy Decision Point (`/api/agentic-security/decide`)** — Zero-data-retention authorization endpoint enforcing `args_digest`, rollout modes (`shadow` / `canary` / `enforce`), and audit decision logging.
- **Embedded Next.js 15 Dashboard (`aegis_server/ui`)** — 51 static routes for logs, guardrails, agentic policy, hallucination control, caching & cost, virtual keys, model catalog, docs, and legal pages.
- **Zero-config Launcher (`npx/ai-security`)** — Downloads, caches, verifies SHA-256 checksums, and runs prebuilt release binaries from `yashavsarmal30/aegis`.
- **Deployment Assets** — Docker Compose quick start (`compose.yaml`), Helm charts (`aegis_server/helm-charts/`), AWS/Azure/GCP deploy scripts (`deployments/`), and GitHub Codespaces devcontainer.
- **Supply-Chain CI/CD** — Automated CI tests, OpenSSF Scorecard workflow, and multi-platform Release pipeline (SPDX + CycloneDX SBOMs, keyless Sigstore/cosign signatures, SHA-256 checksums).
- **Examples & Specs** — Python SDK examples (`examples/sdk/`), framework integrations (`langchain`, `langgraph`, `crewai`, `autogen`, `llamaindex`, `litellm`, `openai`, `openai-agents`, `pydanticai`), plus `vision.md`, `schema.md`, `setup.md`, and `data_implementation_plan.md`.

### Changed
- Standardized branding and legal entity metadata on **Aegis AI**, removed legacy branding/env vars (`AEGIS_FINETUNE_STATE_DIR`), and pointed repository URLs and CI workflows to `yashavsarmal30/aegis`.
- Updated Go dependencies in `aegis_guard` (`grpc`, `protobuf`, `goccy/go-json`, `jsonschema/v6`, `grafana/regexp`, `golang.org/x/{net,oauth2,sys,text}`) and tidied `plugins/guardrails` and `transports`.
- Patched UI dependencies (`next@15.5.31`, `eslint-config-next@15.5.31`, `axios@1.22.0`, `moment@2.31.0`, `uuid@12.0.1`, `zod@4.6.7`, `react-is@19.2.3`) and made `copy-build` cross-platform for Windows/macOS/Linux.
- Fixed Windows SQLite `t.TempDir()` cleanup in `framework/logstore` and `transports/aegis-http/handlers` tests by closing DB handles in `t.Cleanup`.
- Updated `/api/agentic-security/decide` docs in `README.md` and `setup.md` to reflect the required `args_digest` zero-data-retention contract.
