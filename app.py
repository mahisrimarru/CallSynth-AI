"""CallSynth AI - Streamlit UI.   Run with:  streamlit run app.py"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from callsynth.config import ROOT, load_config, load_jsonl
from callsynth.dataset import build_dataset
from callsynth.evaluate import evaluate, to_markdown
from callsynth.generator import generate_dataset

RAW = ROOT / "data" / "raw" / "transcripts.jsonl"
FINAL = ROOT / "data" / "final"

st.set_page_config(page_title="CallSynth AI", page_icon="📞", layout="wide")
cfg = load_config()
ss = st.session_state
for key in ("convs", "gen_log", "report", "df", "stats"):
    ss.setdefault(key, None)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("📞 CallSynth AI")
st.sidebar.caption("Synthetic customer-support transcripts for intent classification")
mode = st.sidebar.radio("Generation mode", ["mock", "llm"], format_func=lambda m: {
    "mock": "Mock (offline, no API key)", "llm": "GPT via LangChain"}[m])
per_intent = st.sidebar.slider("Transcripts per intent", 5, 100, 30, step=5)
seed = st.sidebar.number_input("Random seed", value=42, step=1)
model, temperature, concurrency = None, 0.9, 5
if mode == "llm":
    model = st.sidebar.text_input("OpenAI model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    temperature = st.sidebar.slider("Temperature", 0.0, 1.5, 0.9, 0.1)
    concurrency = st.sidebar.slider("Parallel requests", 1, 10, 5)
    key = st.sidebar.text_input("OpenAI API key (optional if set in .env)", type="password")
    if key:
        os.environ["OPENAI_API_KEY"] = key
st.sidebar.info(f"{len(cfg['intents'])} intents · "
                f"{sum(len(v['scenarios']) for v in cfg['intents'].values())} scenarios · "
                f"{len(cfg['personas'])} personas\n\nEdit `config/intents.yaml` to change them.")

st.title("CallSynth AI: Synthetic Call Transcript Generator")
tab_gen, tab_browse, tab_eval, tab_build = st.tabs(
    ["1. Generate", "2. Browse transcripts", "3. Evaluate", "4. Build dataset"])

# ------------------------------------------------------------------ generate
with tab_gen:
    st.subheader("Intent taxonomy")
    st.dataframe(pd.DataFrame([
        {"intent": k, "description": v["description"],
         "scenarios": ", ".join(s["name"] for s in v["scenarios"])}
        for k, v in cfg["intents"].items()]), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    if c1.button("⚙️ Generate transcripts", type="primary"):
        total = per_intent * len(cfg["intents"])
        with st.spinner(f"Generating {total} transcripts ({mode} mode)..."):
            try:
                ss.convs, ss.gen_log = generate_dataset(
                    cfg, per_intent, mode, RAW, seed=int(seed), model=model,
                    temperature=temperature, concurrency=concurrency)
                ss.report = ss.df = ss.stats = None
            except SystemExit as e:  # e.g. missing API key
                st.error(str(e))
            except Exception as e:
                st.error(f"Generation failed: {e}")
    if c2.button("📂 Load last saved run"):
        if RAW.exists():
            ss.convs, ss.gen_log = load_jsonl(RAW), None
            ss.report = ss.df = ss.stats = None
        else:
            st.warning("No saved run found yet. Generate first.")

    if ss.convs:
        st.success(f"{len(ss.convs)} transcripts in memory.")
        if ss.gen_log:
            g = ss.gen_log
            m = st.columns(4)
            m[0].metric("Generated", f"{g['generated']}/{g['requested']}")
            m[1].metric("Failed", g["failed"])
            m[2].metric("Time (s)", g["seconds"])
            m[3].metric("Convs / sec", g["conversations_per_second"])
    if mode == "mock":
        st.caption("⚠️ Mock mode is template-based and only for testing the pipeline. "
                   "Use GPT mode for real results.")

# ------------------------------------------------------------------ browse
with tab_browse:
    if not ss.convs:
        st.info("Generate or load transcripts first.")
    else:
        f1, f2, f3 = st.columns(3)
        intent = f1.selectbox("Intent", ["All"] + sorted({c.intent for c in ss.convs}))
        pool = [c for c in ss.convs if intent == "All" or c.intent == intent]
        scen = f2.selectbox("Scenario", ["All"] + sorted({c.scenario for c in pool}))
        pool = [c for c in pool if scen == "All" or c.scenario == scen]
        pers = f3.selectbox("Persona", ["All"] + sorted({c.persona for c in pool}))
        pool = [c for c in pool if pers == "All" or c.persona == pers]
        st.caption(f"{len(pool)} matching transcripts")
        if pool:
            idx = st.number_input("Transcript #", 1, len(pool), 1) - 1
            c = pool[idx]
            st.markdown(f"**{c.conversation_id}** · intent `{c.intent}` · scenario `{c.scenario}` · "
                        f"persona `{c.persona}` · outcome `{c.resolution}`")
            for t in c.turns:
                with st.chat_message("assistant" if t.speaker == "agent" else "user"):
                    st.write(t.text)
            with st.expander("Entities used"):
                st.json(c.entities)

# ------------------------------------------------------------------ evaluate
with tab_eval:
    if not ss.convs:
        st.info("Generate or load transcripts first.")
    else:
        thr = st.slider("Near-duplicate similarity threshold", 0.7, 1.0, 0.95, 0.01)
        if st.button("🔍 Run evaluation", type="primary"):
            with st.spinner("Evaluating..."):
                ss.report = evaluate(ss.convs, cfg, thr)
        r = ss.report
        if r:
            cov, div, dup, con = r["coverage"], r["diversity"], r["duplicates"], r["intent_consistency"]
            m = st.columns(5)
            m[0].metric("Conversations", r["total_conversations"])
            m[1].metric("Structural issues", r["structure"]["conversations_with_issues"])
            m[2].metric("Exact / near dups", f"{dup['exact']} / {dup['near']}")
            m[3].metric("distinct-2", div["distinct_2"])
            m[4].metric("Label consistency", con.get("accuracy"))

            a, b = st.columns(2)
            a.markdown("**Intent coverage**")
            a.bar_chart(pd.Series(cov["per_intent"]))
            b.markdown("**Similarity within intent** (lower = more diverse)")
            b.bar_chart(pd.Series(div["intra_intent_similarity"]))

            a, b = st.columns(2)
            a.markdown("**Personas**"); a.bar_chart(pd.Series(cov["per_persona"]))
            b.markdown("**Outcomes**"); b.bar_chart(pd.Series(cov["per_resolution"]))

            st.write(f"Scenario coverage: **{cov['scenario_coverage']}** · missing intents: "
                     f"**{cov['missing_intents'] or 'none'}** · avg turns: **{div['avg_turns']}** · "
                     f"avg customer words: **{div['avg_customer_words']}**")
            if con.get("per_intent_f1"):
                st.markdown("**Per-intent F1 (cross-validated)**")
                st.bar_chart(pd.Series(con["per_intent_f1"]))
            st.markdown(f"**Suspected mislabeled samples:** {len(r['suspected_mislabeled'])}")
            if r["suspected_mislabeled"]:
                st.dataframe(pd.DataFrame(r["suspected_mislabeled"]), width="stretch", hide_index=True)
            if r["structure"]["flagged_ids"]:
                st.markdown("**Structural issues**")
                st.json(r["structure"]["issue_counts"])
            if mode == "mock" or (ss.gen_log and ss.gen_log.get("mode") == "mock"):
                st.warning("Near-perfect consistency with low diversity is expected for mock data.")
            st.download_button("⬇️ Download quality report (.md)", to_markdown(r), "quality_report.md")

# ------------------------------------------------------------------ build
with tab_build:
    if not ss.convs:
        st.info("Generate or load transcripts first.")
    else:
        c1, c2, c3 = st.columns(3)
        do_bal = c1.checkbox("Balance intents (downsample)", True)
        drop_sus = c2.checkbox("Drop suspected mislabeled", True)
        thr_b = c3.slider("Near-duplicate threshold", 0.7, 1.0, 0.95, 0.01, key="thr_b")
        if st.button("📦 Build final dataset", type="primary"):
            with st.spinner("Cleaning, splitting, training baseline..."):
                ss.df, ss.stats = build_dataset(ss.convs, FINAL, thr_b, do_bal, drop_sus, int(seed))
        if ss.stats is not None:
            s = ss.stats
            m = st.columns(4)
            m[0].metric("Final conversations", s["total"])
            m[1].metric("Train / val / test", " / ".join(str(s["per_split"].get(k, 0)) for k in ("train", "val", "test")))
            m[2].metric("Baseline accuracy", s["baseline_accuracy"])
            m[3].metric("Baseline macro-F1", s["baseline_macro_f1"])
            st.markdown("**Cleaning log**"); st.json(s["cleaning_log"])
            st.markdown("**Class distribution**"); st.bar_chart(pd.Series(s["per_intent"]))
            st.markdown("**Preview**")
            st.dataframe(ss.df.drop(columns=["transcript"]).head(50), width="stretch", hide_index=True)
            d = st.columns(3)
            d[0].download_button("⬇️ Dataset (CSV)", (FINAL / "callsynth_intent_dataset.csv").read_bytes(),
                                 "callsynth_intent_dataset.csv")
            d[1].download_button("⬇️ Conversations (JSONL)", (FINAL / "callsynth_conversations.jsonl").read_bytes(),
                                 "callsynth_conversations.jsonl")
            d[2].download_button("⬇️ Dataset stats (JSON)", (FINAL / "dataset_stats.json").read_bytes(),
                                 "dataset_stats.json")
