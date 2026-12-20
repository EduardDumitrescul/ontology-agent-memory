# Databricks Free Edition Setup Guide (Governed Track)

Run the Governed Memory architecture on **Databricks Free Edition** (\$0, no credit card) in ~15 minutes to capture real **Unity Catalog lineage**, **tags**, and **AI/BI Genie** SQL evidence for your project defense.

## Steps

1. **Export the 8 CSVs locally** (deterministic `seed=42`):
   ```powershell
   .\.venv\Scripts\python.exe -c "from pathlib import Path; from agent_memory.data import export_dataset_csv, generate_dataset; export_dataset_csv(generate_dataset(), Path('data/generated/csv'))"
   ```
2. **Sign in to Databricks Free Edition** and open **Catalog → `workspace` → Create schema `agent_memory`**.
3. **Upload the 8 CSVs** into `workspace.agent_memory` named with the `bronze_` prefix:
   - `bronze_customers`, `bronze_slas`, `bronze_services`, `bronze_subscriptions`, `bronze_service_dependencies`, `bronze_runbooks`, `bronze_incidents`, `bronze_agent_actions`
   *(Tip: use **+ New → Add or upload data** in the UI; keep column types as strings for Bronze so Silver casts them cleanly.)*
4. **Run [`01_medallion_unity_catalog.sql`](./01_medallion_unity_catalog.sql)** in a Databricks SQL Editor tab (Serverless SQL Starter Warehouse).
   - Verifies Silver Delta tables, Unity Catalog semantic descriptions & governance tags, and the 6 certified Gold views.
   - Open any Gold view → **Lineage** tab to capture an end-to-end lineage screenshot (`bronze_* → silver_* → gold_v_*`).
5. **Create an AI/BI Genie Space:**
   - Go to **Genie → New** and attach the tables listed in [`02_genie_instructions.md`](./02_genie_instructions.md).
   - Paste the **Genie Instructions** into *Settings → Instructions*.
   - Register the 10 read/analytical benchmark questions and reference SQL from [`03_genie_benchmarks.md`](./03_genie_benchmarks.md), run them, and test Scenarios 3 & 4 in chat.
   - See recorded results, latency breakdown, ablation notes, and the lineage graph in [`docs/governed-results.md`](../docs/governed-results.md).
