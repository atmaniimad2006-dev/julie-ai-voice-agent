<h1 align="center">🎙️ Julie — AI Voice Agent</h1>

<p align="center">
  <i>Structured Prompt Engineering, Anti-Hallucination Guardrails & Human Handoff Protocol for Insurance Call Centers</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Groq-LLaMA_3.1-F55036?style=for-the-badge&logo=groq&logoColor=white" alt="Groq">
  <img src="https://img.shields.io/badge/Architecture-RAG--like_Context_Injection-blueviolet?style=for-the-badge" alt="RAG">
  <img src="https://img.shields.io/badge/Safety-Pre_%26_Post--LLM_Guardrails-brightgreen?style=for-the-badge" alt="Safety">
  <a href="https://github.com/atmaniimad2006-dev/julie-ai-voice-agent/actions"><img src="https://img.shields.io/github/actions/workflow/status/atmaniimad2006-dev/julie-ai-voice-agent/ci.yml?branch=main&style=for-the-badge" alt="CI Status"></a>
</p>

---

## 📋 Overview

**Julie** is an AI-powered voice agent designed for insurance call centers. She handles accident claims (sinistres) and frequently asked questions, while implementing a **multi-layered safety architecture** that prevents hallucinations and escalates complex cases to human agents.

This project demonstrates **production-grade prompt engineering** with structured guardrails — not just a wrapper around an LLM API.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    INCOMING REQUEST                       │
│              (question: str, context: str)                │
└─────────────────────┬────────────────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────────────────┐
│              PRE-LLM SAFETY GATE                         │
│  ┌─────────────────────────────────────────────┐         │
│  │  _looks_complex()                           │         │
│  │  • Keyword scan (12 legal/critical terms)   │         │
│  │  • Context emptiness check (< 50 chars)     │         │
│  │  • Multi-part question detection (> 2 "?")  │         │
│  │  • Length overflow guard (> 400 chars)       │         │
│  └────────────┬──────────────┬─────────────────┘         │
│          COMPLEX          SAFE                           │
│               │              │                           │
│               ▼              ▼                           │
│         [HANDOFF]    ┌───────────────────┐               │
│                      │  LLM CALL (Groq)  │               │
│                      │  Model: LLaMA 3.1 │               │
│                      │  Temp: 0.0        │               │
│                      │  Max tokens: 512  │               │
│                      └────────┬──────────┘               │
│                               │                          │
│                               ▼                          │
│              POST-LLM SAFETY GATE                        │
│  ┌─────────────────────────────────────────────┐         │
│  │  1. Regex: [HANDOFF_REQUIRED] tag detection │         │
│  │  2. Phrase scan: "je n'ai pas", "pas accès" │         │
│  │  3. Intent classification (sinistre vs faq) │         │
│  └────────────┬──────────────┬─────────────────┘         │
│           HANDOFF         SAFE                           │
│               │              │                           │
│               ▼              ▼                           │
│    { statut: "handoff" }  { statut: "faq"|"sinistre" }  │
│    + cleaned response     + LLM response                │
└──────────────────────────────────────────────────────────┘
```

---

## 🛡️ Guardrails & Safety Architecture

### Pre-LLM Guardrails (Before API Call)

The system intercepts dangerous or complex queries **before** they reach the LLM, saving tokens and preventing hallucinations:

| Guard | Trigger | Action |
|---|---|---|
| **Complexity Keywords** | `légal`, `juridique`, `tribunal`, `avocat`, `fraude`, `décès`, `blessure grave`... (12 terms) | Immediate handoff — LLM never called |
| **Empty Context** | RAG context < 50 characters | Immediate handoff — prevents hallucination on missing data |
| **Multi-Part Questions** | More than 2 `?` in the query | Handoff — too complex for single-turn |
| **Length Overflow** | Query > 400 characters | Handoff — likely a complex scenario |

### Post-LLM Guardrails (After API Response)

Even after the LLM responds, a second safety layer validates the output:

| Guard | Detection | Action |
|---|---|---|
| **Handoff Tag** | Regex `\[\s*hand[-]?off_required\s*\]` (case-insensitive) | Strip tag from response, set `statut: handoff` |
| **Admission of Ignorance** | Phrase detection: `"je n'ai pas"`, `"je ne dispose pas"`, `"pas accès"` | Override response with handoff |
| **Intent Classification** | Keyword matching against 10 sinistre-related terms | Route to `sinistre` or `faq` pipeline |

---

## 📝 Prompt Engineering

The system prompt follows a **structured XML-like format** with clear sections:

```
# ROLE
→ Defines identity, domain expertise, and tone

# INSTRUCTIONS
→ Source of truth constraint (CONTEXT ONLY)
→ No-hallucination rule
→ Response format guidelines

# GESTION DES FLUX (SCOPE)
→ CAS 1: Information available in context → Direct answer
→ CAS 2: Information ABSENT from context → Scripted fallback
→ CAS 3: Critical request → Polite response + [HANDOFF_REQUIRED] tag
```

**Context Injection (RAG-like):** The retrieved context is injected as a **separate system message**, not concatenated into the prompt. This preserves the LLM's ability to distinguish between instructions and data:

```python
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "system", "content": f"CONTEXTE DE LA BASE DE CONNAISSANCES:\n{context}"},
    {"role": "user",   "content": question}
]
```

---

## 🔧 Technical Details

| Component | Implementation |
|---|---|
| **LLM Provider** | Groq API (OpenAI-compatible endpoint) |
| **Model** | `llama-3.1-8b-instant` (configurable via env) |
| **Temperature** | `0.0` — deterministic responses for consistency |
| **Token Limit** | 512 max — prevents verbose responses |
| **API Resilience** | `try/except` on `requests.post` with timeout (30s), graceful fallback message on failure |
| **Logging** | Dual handler (file + console), structured `[LEVEL]` format |
| **Configuration** | `.env` with `dotenv` + fallback resolution (`parents[1]` path traversal) |

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/atmaniimad2006-dev/julie-ai-voice-agent.git
cd julie-ai-voice-agent

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install requests python-dotenv

# 4. Configure environment
cp .env.example .env
# Edit .env with your Groq API key

# 5. Run
python agent/agent.py
```

---

## 📁 Project Structure

```
julie-ai-voice-agent/
├── agent/
│   └── agent.py           # Core agent logic (219 lines)
│                           #   ├── SYSTEM_PROMPT definition
│                           #   ├── Pre-LLM safety gate (_looks_complex)
│                           #   ├── Intent classifier (_classify_simple)
│                           #   ├── Groq API client (_call_groq)
│                           #   ├── Response parser (_extract_text_from_groq)
│                           #   └── Main orchestrator (get_ai_response)
├── .env.example            # Environment template
├── .gitignore              # Python standard ignores
└── LICENSE                 # MIT License
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
