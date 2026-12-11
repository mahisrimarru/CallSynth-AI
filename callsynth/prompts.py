"""Prompt templates used by the LangChain pipeline."""
from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You generate realistic, fully synthetic customer-support phone call transcripts for training an intent-classification model.

Company: {company} -- {company_description}

Rules:
- The transcript must clearly reflect ONE customer intent: {intent} ({intent_description}).
- Scenario: {scenario} ({scenario_description}).
- Customer persona/tone: {persona}.
- Use these made-up entity values naturally where relevant (do not invent real people, real phone numbers, card numbers or addresses): {entities}
- Start with an agent greeting. Alternate agent and customer turns. Use about {n_turns} turns in total.
- The customer's wording must be natural and different from typical template phrasing. Style hint for this sample: {style_hint}
- Do NOT mention the intent label or scenario name in the dialogue.
- Target outcome: {outcome}.
- Never include real personal data or sensitive information."""

HUMAN_PROMPT = "Write the transcript now."

generation_prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
)

STYLE_HINTS = [
    "keep the customer messages short and to the point",
    "the customer rambles slightly before getting to the point",
    "the customer mentions they already tried to fix it once",
    "the customer uses a minor typo or informal wording",
    "the customer asks one clarifying question mid-call",
    "the customer is calm and very specific",
    "the customer is unsure about the right terms and describes things loosely",
    "the agent uses a warm, empathetic tone",
]
