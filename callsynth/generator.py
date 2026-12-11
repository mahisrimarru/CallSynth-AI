"""Synthetic transcript generation: LangChain/GPT pipeline + offline mock mode."""
from __future__ import annotations

import os
import random
import time
from typing import Dict, List

from .config import save_jsonl, save_json
from .entities import sample_entities
from .schema import Conversation, Turn


class _SafeDict(dict):
    def __missing__(self, key):  # leave unknown {slots} untouched instead of crashing
        return "{" + key + "}"


def fill(template: str, ents: Dict[str, str], company: str) -> str:
    return template.format_map(_SafeDict(**ents, company=company))


# --------------------------------------------------------------------------
# Planning: decide which (intent, scenario, persona, entities) to generate
# --------------------------------------------------------------------------
def plan_specs(cfg: dict, per_intent: int, rng: random.Random) -> List[dict]:
    specs = []
    personas = list(cfg["personas"].keys())
    for intent, icfg in cfg["intents"].items():
        scenarios = icfg["scenarios"]
        for i in range(per_intent):
            sc = scenarios[i % len(scenarios)]  # round-robin = balanced scenario coverage
            specs.append(
                {
                    "intent": intent,
                    "scenario": sc,
                    "persona": rng.choice(personas),
                    "entities": sample_entities(rng),
                    "n_turns": rng.choice([6, 8, 8, 10]),
                }
            )
    rng.shuffle(specs)
    return specs


# --------------------------------------------------------------------------
# Offline mock generator (no API key needed) -- for testing the pipeline
# --------------------------------------------------------------------------
def _apply_persona(text: str, persona_cfg: dict, persona: str, rng: random.Random) -> str:
    prefix = rng.choice(persona_cfg["prefixes"])
    suffix = rng.choice(persona_cfg["suffixes"])
    body = text
    if prefix and not prefix.rstrip().endswith((".", "!", "?")) and not body.startswith("I"):
        body = body[0].lower() + body[1:]
    out = f"{prefix}{body}{suffix}".strip()
    if persona == "casual":
        out = out.lower().rstrip(".")
    return out


def mock_generate(spec: dict, cfg: dict, rng: random.Random) -> Conversation:
    icfg = cfg["intents"][spec["intent"]]
    sc, ents = spec["scenario"], spec["entities"]
    company = cfg["company"]["name"]
    pcfg = cfg["personas"][spec["persona"]]
    common = cfg["common"]
    f = lambda t: fill(t, ents, company)  # noqa: E731

    turns = [
        Turn(speaker="agent", text=f(rng.choice(common["greetings"]))),
        Turn(speaker="customer", text=f(_apply_persona(rng.choice(icfg["openers"]), pcfg, spec["persona"], rng))),
        Turn(speaker="agent", text=f(rng.choice(icfg["agent_asks"]))),
        Turn(speaker="customer", text=f(sc["detail"])),
        Turn(speaker="agent", text=f(sc["resolution"])),
    ]
    if spec["n_turns"] >= 8:
        q, a = rng.choice(common["followup_pairs"])
        turns += [Turn(speaker="customer", text=q), Turn(speaker="agent", text=f(a))]
    outcome = sc["outcome"]
    reactions = pcfg["reactions_escalated"] if outcome == "escalated" else pcfg["reactions_resolved"]
    turns.append(Turn(speaker="customer", text=rng.choice(reactions)))
    closings = common["closings_escalated"] if outcome == "escalated" else common["closings_resolved"]
    turns.append(Turn(speaker="agent", text=f(rng.choice(closings))))

    return Conversation(
        conversation_id="",
        intent=spec["intent"],
        scenario=sc["name"],
        persona=spec["persona"],
        source="mock",
        entities=ents,
        resolution=outcome,
        turns=turns,
    )


# --------------------------------------------------------------------------
# LangChain + GPT generator
# --------------------------------------------------------------------------
def llm_generate_all(specs: List[dict], cfg: dict, model: str, temperature: float,
                     concurrency: int, rng: random.Random):
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    from .prompts import STYLE_HINTS, generation_prompt
    from .schema import LLMConversation

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not found. Copy .env.example to .env and add your key, "
                         "or run with --mode mock.")

    llm = ChatOpenAI(model=model, temperature=temperature, max_retries=3)
    chain = generation_prompt | llm.with_structured_output(LLMConversation)

    inputs = []
    for s in specs:
        sc = s["scenario"]
        inputs.append(
            {
                "company": cfg["company"]["name"],
                "company_description": cfg["company"]["description"],
                "intent": s["intent"],
                "intent_description": cfg["intents"][s["intent"]]["description"],
                "scenario": sc["name"].replace("_", " "),
                "scenario_description": sc["description"],
                "persona": s["persona"],
                "entities": ", ".join(f"{k}={v}" for k, v in s["entities"].items()),
                "n_turns": s["n_turns"],
                "style_hint": rng.choice(STYLE_HINTS),
                "outcome": sc["outcome"],
            }
        )
    results = chain.batch(inputs, config={"max_concurrency": concurrency}, return_exceptions=True)

    convs, failures = [], 0
    for spec, res in zip(specs, results):
        if isinstance(res, Exception) or not res.turns:
            failures += 1
            continue
        convs.append(
            Conversation(
                conversation_id="",
                intent=spec["intent"],
                scenario=spec["scenario"]["name"],
                persona=spec["persona"],
                source=model,
                entities=spec["entities"],
                resolution=res.resolution,
                turns=res.turns,
            )
        )
    return convs, failures


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def generate_dataset(cfg: dict, per_intent: int, mode: str, out_path, seed: int = 42,
                     model: str | None = None, temperature: float = 0.9, concurrency: int = 5):
    rng = random.Random(seed)
    specs = plan_specs(cfg, per_intent, rng)
    start = time.time()
    failures = 0

    if mode == "mock":
        convs = [mock_generate(s, cfg, rng) for s in specs]
    elif mode == "llm":
        model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        convs, failures = llm_generate_all(specs, cfg, model, temperature, concurrency, rng)
    else:
        raise ValueError("mode must be 'mock' or 'llm'")

    for i, c in enumerate(convs, 1):
        c.conversation_id = f"CS-{i:05d}"
    save_jsonl(convs, out_path)

    elapsed = time.time() - start
    log = {
        "mode": mode,
        "model": model if mode == "llm" else None,
        "requested": len(specs),
        "generated": len(convs),
        "failed": failures,
        "seconds": round(elapsed, 2),
        "conversations_per_second": round(len(convs) / elapsed, 2) if elapsed else None,
        "seed": seed,
    }
    save_json(log, str(out_path).replace(".jsonl", "_generation_log.json"))
    return convs, log
