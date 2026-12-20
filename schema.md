# Aegis AI: System Schemas & Data Contracts

This document provides the definitive data schemas, DTOs (Data Transfer Objects), storage tables, and message specifications across all Aegis AI subsystems.

---

## 1. Architectural Data Contract Map

```mermaid
graph TD
    Client[Client / Agent Application] -->|1. OpenAI Ingress Schema| Gateway[aegis_server]
    Gateway <-->|2. Guard Runtime Protocol| Guard[aegis_guard]
    Guard -->|3. Specialized Engine Schemas| Engines[SQL AST / RAG / Command Evaluators]
    Gateway -->|4. Storage Schemas| DB[(PostgreSQL / SQLite)]
    Gateway <-->|5. Vector & Decision Cache| Redis[(Redis Stack)]
```

---

## 2. Gateway Ingress Schemas

### 2.1 Request Headers
All requests passing through the Aegis AI gateway accept the following headers:

| Header Name | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `Authorization` | `string` | **Yes** | Bearer token format: `Bearer <virtual-key>` |
| `X-Aegis-Tenant-ID` | `string` | Optional | Explicit tenant routing identifier (defaults to key owner) |
| `X-Aegis-Actor-ID` | `string` | Optional | Caller user/agent identity (e.g. `agent-sales-01`, `usr-9812`) |
| `X-Aegis-Actor-Role`| `string` | Optional | RBAC role of caller (e.g. `admin`, `analyst`, `restricted`) |
| `X-Aegis-Trace-ID` | `string` | Optional | W3C distributed trace context ID |

---

## 3. Guard Runtime Evaluation Schemas (`aegis_guard`)

The core evaluation contract consumed across `/v1/runtime/evaluate/{stage}` (`input`, `output`, `action`, `mcp`, `rag`).

### 3.1 `EvaluateRequest` JSON Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "EvaluateRequest",
  "type": "object",
  "required": ["tenant_id", "request_id", "stage", "content"],
  "properties": {
    "tenant_id": {
      "type": "string",
      "description": "Tenant identifier managing isolation boundary",
      "example": "tenant-enterprise-prod"
    },
    "request_id": {
      "type": "string",
      "description": "Unique UUID for idempotency and trace correlation",
      "example": "req-9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
    },
    "stage": {
      "type": "string",
      "enum": ["input", "output", "action", "mcp", "rag"],
      "description": "Lifecycle stage of the GenAI transaction"
    },
    "model": {
      "type": "string",
      "description": "Target or generating model identifier",
      "example": "gpt-4o"
    },
    "provider": {
      "type": "string",
      "description": "LLM provider name",
      "example": "openai"
    },
    "actor": {
      "type": "object",
      "required": ["type", "id"],
      "properties": {
        "type": { "type": "string", "enum": ["user", "agent", "system", "service"] },
        "id": { "type": "string", "example": "agent-finance-bot" },
        "role": { "type": "string", "example": "viewer" },
        "department": { "type": "string", "example": "accounting" }
      }
    },
    "content": {
      "type": "object",
      "properties": {
        "input": { "type": "string", "description": "Raw prompt text or user query" },
        "output": { "type": "string", "description": "LLM generated response text" },
        "tool_input": { "type": "string", "description": "Raw arguments or query intended for tool execution" },
        "attachments": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "filename": { "type": "string" },
              "mime_type": { "type": "string" },
              "text_extracted": { "type": "string" }
            }
          }
        }
      }
    },
    "mcp": {
      "type": "object",
      "description": "Model Context Protocol metadata when stage is mcp or action",
      "properties": {
        "server_label": { "type": "string", "example": "filesystem-mcp" },
        "tool_name": { "type": "string", "example": "write_file" },
        "action_class": { "type": "string", "enum": ["read", "write", "exec", "network", "destructive"] },
        "domains": { "type": "array", "items": { "type": "string" } }
      }
    },
    "policies": {
      "type": "array",
      "items": { "$ref": "#/definitions/PolicyBundle" }
    },
    "metadata": {
      "type": "object",
      "additionalProperties": true
    }
  }
}
```

---

### 3.2 `EvaluateResponse` JSON Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "EvaluateResponse",
  "type": "object",
  "required": ["decision", "reason", "findings", "latency_ms"],
  "properties": {
    "decision": {
      "type": "string",
      "enum": ["allow", "allow_with_redaction", "human_approval", "sandbox", "deny"],
      "description": "Final gatekeeping verdict"
    },
    "reason": {
      "type": "string",
      "description": "Human-readable explanation of the verdict",
      "example": "Prompt injection detected violating policy OWASP-LLM01"
    },
    "approval_required": {
      "type": "boolean",
      "description": "True if action requires operator out-of-band signature"
    },
    "findings": {
      "type": "array",
      "items": { "$ref": "#/definitions/Finding" }
    },
    "redactions": {
      "type": "array",
      "items": { "type": "string" },
      "description": "List of placeholder tokens substituted for sensitive data"
    },
    "sanitized_content": {
      "type": "string",
      "description": "Cleaned text after redaction"
    },
    "decision_chain": {
      "type": "array",
      "items": { "type": "string" },
      "description": "Execution trail of rules and adapters evaluated",
      "example": [
        "Aho-Corasick fast-path prefilter passed",
        "OWASP-LLM01 regex evaluator matched pattern 'ignore previous instructions'",
        "Action elevated to DENY by rule rule-prompt-injection-01"
      ]
    },
    "latency_ms": {
      "type": "integer",
      "description": "Total guard evaluation execution time in milliseconds"
    }
  },
  "definitions": {
    "Finding": {
      "type": "object",
      "required": ["policy_id", "category", "severity", "confidence", "outcome"],
      "properties": {
        "policy_id": { "type": "string", "example": "owasp-llm01-prompt-injection" },
        "policy_version_id": { "type": "string", "example": "v1.2.0" },
        "category": { "type": "string", "example": "prompt_injection" },
        "severity": { "type": "string", "enum": ["low", "medium", "high", "critical"] },
        "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0, "example": 0.98 },
        "outcome": { "type": "string", "enum": ["allow", "redact", "approval", "sandbox", "deny"] },
        "summary": { "type": "string" },
        "details": {
          "type": "object",
          "properties": {
            "matched_terms": { "type": "array", "items": { "type": "string" } },
            "start_offset": { "type": "integer" },
            "end_offset": { "type": "integer" }
          }
        }
      }
    }
  }
}
```

---

## 4. Specialized Guardrail Subsystem Schemas

### 4.1 SQL & Text-to-SQL Guardrail Schema

Schema passed to the SQL AST Validator to verify generated database queries:

```json
{
  "title": "SQLGuardrailPolicy",
  "type": "object",
  "required": ["dialect", "allowed_statements", "table_access_rules"],
  "properties": {
    "dialect": {
      "type": "string",
      "enum": ["postgres", "mysql", "sqlite", "snowflake", "bigquery"]
    },
    "allowed_statements": {
      "type": "array",
      "items": { "type": "string", "enum": ["SELECT", "EXPLAIN"] },
      "default": ["SELECT"]
    },
    "forbidden_clauses": {
      "type": "array",
      "items": { "type": "string" },
      "default": ["INTO OUTFILE", "pg_sleep", "BENCHMARK", "xp_cmdshell", "INFORMATION_SCHEMA"]
    },
    "table_access_rules": {
      "type": "object",
      "properties": {
        "allowlist": { "type": "array", "items": { "type": "string" }, "example": ["orders", "products"] },
        "denylist": { "type": "array", "items": { "type": "string" }, "example": ["users", "passwords", "salaries"] }
      }
    },
    "row_level_security": {
      "type": "object",
      "required": ["enforce_tenant_predicate", "tenant_column"],
      "properties": {
        "enforce_tenant_predicate": { "type": "boolean", "default": true },
        "tenant_column": { "type": "string", "default": "tenant_id" },
        "expected_tenant_value": { "type": "string" }
      }
    },
    "resource_caps": {
      "type": "object",
      "properties": {
        "max_limit": { "type": "integer", "default": 500 },
        "allow_unbounded_select": { "type": "boolean", "default": false },
        "disallow_cross_join": { "type": "boolean", "default": true }
      }
    }
  }
}
```

---

### 4.2 RAG / Knowledge Chunk Screening Schema

Schema used at `stage="rag"` to screen multiple chunks in parallel before context stuffing:

```json
{
  "title": "RAGBatchEvaluationRequest",
  "type": "object",
  "required": ["query", "chunks"],
  "properties": {
    "query": { "type": "string", "description": "Original user prompt" },
    "grounding_threshold": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.75 },
    "chunks": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["chunk_id", "content"],
        "properties": {
          "chunk_id": { "type": "string", "example": "chk-019a" },
          "document_id": { "type": "string", "example": "doc-annual-report-2025" },
          "content": { "type": "string" },
          "similarity_score": { "type": "number", "example": 0.89 },
          "metadata": { "type": "object" }
        }
      }
    }
  }
}
```

---

### 4.3 Agentic Command & Tool PDP Schema (`/decide`)

Schema used by `@shield_tool` and autonomous agents prior to system execution:

```json
{
  "title": "AgenticDecideRequest",
  "type": "object",
  "required": ["tool", "args", "prompt"],
  "properties": {
    "tool": {
      "type": "string",
      "description": "Identifier of the target function or tool",
      "example": "bash_terminal"
    },
    "args": {
      "type": "object",
      "description": "Structured payload to be passed into tool",
      "example": { "command": "cat /etc/passwd" }
    },
    "prompt": {
      "type": "string",
      "description": "High-level goal or instruction prompting this action",
      "example": "Inspect user identities"
    },
    "context": {
      "type": "object",
      "properties": {
        "agent_name": { "type": "string", "example": "sysadmin_agent" },
        "session_id": { "type": "string" },
        "execution_depth": { "type": "integer", "description": "Current step in agent loop" }
      }
    }
  }
}
```

---

## 5. Persistence & Database Schemas (PostgreSQL & SQLite)

The control plane stores configuration, policies, virtual keys, and audit logs using this relational structure:

```mermaid
erDiagram
    TENANTS ||--o{ VIRTUAL_KEYS : owns
    TENANTS ||--o{ POLICIES : configures
    POLICIES ||--o{ POLICY_VERSIONS : releases
    TENANTS ||--o{ AUDIT_LOGS : records
    TENANTS ||--o{ EVAL_RUNS : executes
    EVAL_RUNS ||--o{ EVAL_RESULTS : generates

    TENANTS {
        string id PK
        string name
        string tier
        timestamp created_at
    }

    VIRTUAL_KEYS {
        string id PK
        string tenant_id FK
        string key_hash
        string name
        int monthly_budget_cents
        int rate_limit_rpm
        json model_whitelist
        boolean is_active
    }

    POLICIES {
        string id PK
        string tenant_id FK
        string name
        string scope
        string enforcement_mode
        timestamp updated_at
    }

    POLICY_VERSIONS {
        string id PK
        string policy_id FK
        int version_number
        json rule_definition
        timestamp published_at
    }

    AUDIT_LOGS {
        string id PK
        string tenant_id FK
        string request_id
        string virtual_key_id
        string stage
        string model
        string decision
        string reason
        json findings
        int latency_ms
        timestamp timestamp
    }

    EVAL_RUNS {
        string id PK
        string tenant_id FK
        string suite_name
        float precision
        float recall
        float false_positive_rate
        int p95_latency_ms
        timestamp completed_at
    }
```

### Relational DDL (PostgreSQL Syntax)

```sql
-- Tenants Table
CREATE TABLE IF NOT EXISTS tenants (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    tier VARCHAR(32) DEFAULT 'community',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Virtual Keys Table
CREATE TABLE IF NOT EXISTS virtual_keys (
    id VARCHAR(64) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    key_hash VARCHAR(128) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    monthly_budget_cents INT DEFAULT 0,
    rate_limit_rpm INT DEFAULT 600,
    model_whitelist JSONB DEFAULT '[]'::jsonb,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_vk_hash ON virtual_keys(key_hash);

-- Guardrail Policies Table
CREATE TABLE IF NOT EXISTS policies (
    id VARCHAR(64) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    scope VARCHAR(32) NOT NULL, -- input, output, action, mcp, rag
    enforcement_mode VARCHAR(32) DEFAULT 'block', -- block, redact, approval, monitor
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Policy Versions (Immutable Definitions)
CREATE TABLE IF NOT EXISTS policy_versions (
    id VARCHAR(64) PRIMARY KEY,
    policy_id VARCHAR(64) NOT NULL REFERENCES policies(id) ON DELETE CASCADE,
    version_number INT NOT NULL,
    rule_definition JSONB NOT NULL,
    published_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(policy_id, version_number)
);

-- Immutable Security Audit Trail
CREATE TABLE IF NOT EXISTS audit_logs (
    id VARCHAR(64) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL REFERENCES tenants(id),
    request_id VARCHAR(64) NOT NULL,
    virtual_key_id VARCHAR(64),
    stage VARCHAR(32) NOT NULL,
    model VARCHAR(64),
    decision VARCHAR(32) NOT NULL,
    reason TEXT,
    findings JSONB DEFAULT '[]'::jsonb,
    prompt_token_count INT DEFAULT 0,
    completion_token_count INT DEFAULT 0,
    latency_ms INT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_audit_tenant_ts ON audit_logs(tenant_id, timestamp DESC);
CREATE INDEX idx_audit_decision ON audit_logs(decision);
```

---

## 6. Redis Stack Semantic Cache Schema

Aegis AI utilizes Redis Stack (RediSearch) for vector-similarity response caching.

### RediSearch Index Definition:
```redis
FT.CREATE idx:semantic_cache ON HASH
PREFIX 1 "ds:cache:v1:"
SCHEMA
    model TAG
    prompt_hash TAG
    vector VECTOR HNSW 6
        TYPE FLOAT32
        DIM 1536
        DISTANCE_METRIC COSINE
    prompt TEXT
    response TEXT
    tokens NUMERIC
    created_at NUMERIC
```

### Redis Key Conventions:
- **Exact Cache Key**: `ds:exact:<model>:<sha256(prompt)>` -> string response (TTL: 86400s)
- **Decision Cache Key**: `ds:decide:<tool_name>:<sha256(canonical_args)>` -> `{"verdict": "allow"}` (TTL: 300s)
- **Sliding Window Rate Limit**: `ds:rate:<vk_id>:<current_minute_epoch>` -> integer count (TTL: 120s)
