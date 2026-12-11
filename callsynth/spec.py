"""Auto-generates the Week-1 'Intent & Conversation Specification' document from config."""
from __future__ import annotations


def build_spec(cfg: dict) -> str:
    c = cfg["company"]
    L = ["# Intent & Conversation Specification", "",
         f"Domain: **{c['name']}** -- {c['description']}", "",
         "## 1. Intent taxonomy", "", "| # | Intent | Description | Scenarios |", "|---|---|---|---|"]
    for i, (name, v) in enumerate(cfg["intents"].items(), 1):
        L.append(f"| {i} | `{name}` | {v['description']} | {len(v['scenarios'])} |")
    L += ["", "## 2. Scenarios and example phrasing patterns", ""]
    for name, v in cfg["intents"].items():
        L += [f"### `{name}`", "", "Example customer openers:"]
        L += [f"- {o}" for o in v["openers"]]
        L += ["", "| Scenario | Description | Outcome |", "|---|---|---|"]
        L += [f"| `{s['name']}` | {s['description']} | {s['outcome']} |" for s in v["scenarios"]]
        L.append("")
    L += ["## 3. Entities (all synthetic)", "",
          "`name`, `order_id`, `amount`, `date`, `product`, `plan`, `email` (always @example.com), `city`.", "",
          "## 4. Customer personas", "", ", ".join(f"`{p}`" for p in cfg["personas"]), "",
          "## 5. Conversation structure", "",
          "1. Agent greeting -> 2. Customer states problem -> 3. Agent asks for details -> 4. Customer gives details -> "
          "5. Agent resolves/escalates -> (6-7. optional follow-up Q&A) -> Customer reaction -> Agent closing.", "",
          "Outcome labels: `resolved`, `escalated`, `pending`.", "",
          "## 6. Target dataset schema", "",
          "| Field | Type | Description |", "|---|---|---|",
          "| conversation_id | str | Unique ID, e.g. CS-00001 |",
          "| intent | str | **Label** for intent classification |",
          "| scenario | str | Sub-scenario within the intent |",
          "| persona | str | Customer tone/style |",
          "| resolution | str | resolved / escalated / pending |",
          "| entities | dict | Synthetic slot values used |",
          "| turns | list | `{speaker, text}` alternating agent/customer |",
          "| source | str | `mock` or LLM model name |",
          "| customer_text | str | (CSV) concatenated customer turns = classifier input |",
          "| split | str | (CSV) train / val / test |", ""]
    return "\n".join(L)
