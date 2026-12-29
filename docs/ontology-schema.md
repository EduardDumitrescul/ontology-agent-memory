# Domain Ontology & Interface Schema

**Author:** dveduard | **Reviewers:** NONE  
**Status:** Approved | **References:** [Architectural Study](./architectural-study.md) · [Evaluation Benchmark](./evaluation-benchmark.md)

---

Shared Enterprise IT / Support Ops ontology and MCP interface contract used across both architectures.

## 1. Cognitive Memory Layers

| Memory Layer | Entities | Role | Access Pattern |
| :--- | :--- | :--- | :--- |
| **Semantic** | `Customer`, `Service`, `SLA` | Domain graph, dependencies, and contractual targets | Read-heavy, slow-changing; cacheable lookups & SLA joins |
| **Procedural** | `Runbook` | Verified diagnostic and mitigation playbooks | Text/symptom vector search (+ optional BM25) + service filter |
| **Episodic** | `Incident`, `AgentAction` | Live/historical incidents, root causes, and agent tool runs | Write-heavy live mutations (`_etag`) → historical analytical scans |

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    CUSTOMER ||--o{ SUBSCRIPTION : "has"
    SERVICE ||--o{ SUBSCRIPTION : "subscribed_by"
    SERVICE ||--o{ SERVICE_DEPENDENCY : "depends_on"
    SERVICE ||--o{ SERVICE_DEPENDENCY : "depended_on_by"
    SERVICE }o--|| SLA : "governed_by"
    INCIDENT }o--|| SERVICE : "impacts"
    INCIDENT }o--o| RUNBOOK : "resolved_by"
    SERVICE ||--o{ RUNBOOK : "documented_by"
    INCIDENT ||--o{ AGENT_ACTION : "records"

    CUSTOMER {
        string customer_id PK
        string name
        string tier "Enterprise | Business | Standard"
        string region
    }
    SUBSCRIPTION {
        string customer_id FK
        string service_id FK
    }
    SERVICE_DEPENDENCY {
        string service_id FK
        string depends_on_service_id FK
    }
    SERVICE {
        string service_id PK
        string name
        string criticality "Tier-0 | Tier-1 | Tier-2"
        string owner_team
        string sla_id FK
    }
    SLA {
        string sla_id PK
        string tier
        int response_target_min
        int resolution_target_min
        string escalation_channel
    }
    INCIDENT {
        string incident_id PK
        string service_id FK
        string severity "P1 | P2 | P3"
        string status "OPEN | INVESTIGATING | MITIGATED | RESOLVED"
        timestamp opened_at
        timestamp resolved_at
        string root_cause
        string runbook_id FK
    }
    RUNBOOK {
        string runbook_id PK
        string service_id FK
        string title
        string symptoms
        string steps_markdown
        string version
    }
    AGENT_ACTION {
        string action_id PK
        string incident_id FK
        string agent_id
        string action_type "DIAGNOSE | MITIGATE | ESCALATE | NOTE"
        string summary
        string outcome
        timestamp executed_at
    }
```

## 3. MCP Interface Contract (Operational Architecture)

| Primitive | Signature | Purpose |
| :--- | :--- | :--- |
| **Tool (Read)** | `get_incident_context(incident_id, as_of?)` | Incident + `_etag` + service + SLA + impacted customers + recent actions |
| **Tool (Read)** | `list_active_incidents()` | List all non-`RESOLVED` incidents with current `_etag`s, oldest first |
| **Tool (Read)** | `traverse_dependencies(service_id, depth?, direction?)` | Walk upstream/downstream service dependencies and linked incidents |
| **Tool (Read)** | `find_runbooks(service_id, symptom_query, top_k?)` | Filter by service and match symptoms via hybrid vector + lexical search |
| **Tool (Write)** | `log_agent_action(incident_id, action_type, summary, outcome, agent_id?, executed_at?)` | Append immutable episodic action |
| **Tool (Write)** | `update_incident_status(incident_id, new_status, etag, resolved_at?)` | Mutate incident state with `_etag` concurrency check (`412`) |
| **Resource** | `ontology://schema` | Expose entity types, relationships, allowed enums, and tool names |
