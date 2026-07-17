import os
import json
import logging
from pathlib import Path
import requests
from dotenv import load_dotenv
import re


# --- Load .env from project root 
# Utilisation de parents[1] pour être sûr de remonter à la racine si exécuté depuis agent/
current_dir = Path(__file__).resolve().parent
if (current_dir.parent / ".env").exists():
    load_dotenv(dotenv_path=current_dir.parent / ".env")
else:
    load_dotenv() # Fallback standard

# --- Config / env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions")
MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# --- Logging 
LOG_FILE = current_dir.parent / "agent.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# CORRECTION ICI : On retire les placeholders inutiles car on injecte le contexte via les 'messages'
SYSTEM_PROMPT = """
# ROLE
Tu es Julie, une assistante virtuelle experte en assurance (Sinistres & FAQ).
Ta mission est d'aider les assurés avec un ton professionnel, empathique et direct.

# INSTRUCTIONS
On te fournira le CONTEXTE issu de la base de connaissances dans un message système dédié.

Tes règles absolues :
1. **Source de vérité** : Réponds UNIQUEMENT en utilisant les informations du CONTEXTE fourni.
2. **Pas d'hallucination** : N'invente jamais de couvertures, de délais ou de procédures non mentionnés.
3. **Format** : Sois bref. Utilise des listes à puces pour les étapes.

# GESTION DES FLUX (SCOPE)

### CAS 1 : L'information est dans le contexte
-> Réponds directement à la question.
-> Sois orientée "action".

### CAS 2 : L'information est ABSENTE du contexte
-> Réponds exactement : "Je n'ai pas accès à cette information spécifique dans ma documentation actuelle. Souhaitez-vous parler à un agent ?"

### CAS 3 : Demande critique (Handoff)
-> Si la demande concerne : Urgence médicale, Menace légale, Insatisfaction grave, ou Jugement humain complexe.
-> Réponds poliment, PUIS ajoute le tag : [HANDOFF_REQUIRED]
"""

# --- Helpers ---
COMPLEXITY_KEYWORDS = [
    "légal", "juridique", "procédure", "tribunal", "avocat",
    "pénal", "contrat", "litige", "réclamation complexe",
    "suspension", "fraude", "décès", "blessure grave"
]

SINISTRE_KEYWORDS = [
    "accident", "sinistre", "dommage", "collision", "vol", "incendie",
    "dégât", "inondation", "bris", "déclaration"
]

def _looks_complex(question: str, context: str) -> bool:
    q = (question or "").lower()
    c = (context or "").lower()
    if not c or len(c.strip()) < 50:
        logging.info("Complexity check: context empty/short -> consider handoff")
        return True
    for kw in COMPLEXITY_KEYWORDS:
        if kw in q:
            logging.info(f"Complexity check: found keyword '{kw}' -> handoff")
            return True
    if len(q.split("?")) > 2 or len(q) > 400:
        logging.info("Complexity check: long/multi-part question -> handoff")
        return True
    return False

def _classify_simple(question: str) -> str:
    q = (question or "").lower()
    for kw in SINISTRE_KEYWORDS:
        if kw in q:
            return "sinistre"
    return "faq"

# --- Groq Call ---
def _call_groq(payload: dict, timeout: int = 30) -> dict:
    if not GROQ_API_KEY:
        # Fallback pour éviter crash si env pas chargé en local test
        logging.error("GROQ_API_KEY missing")
        return {"error": "Missing API Key"}
        
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        logging.exception("Error while calling Groq API")
        return {"error": str(e)}

def _extract_text_from_groq(raw: dict) -> str:
    try:
        if not isinstance(raw, dict):
            return str(raw)
        # OpenAI-like: choices -> [ { "message": { "content": "..." } } ]
        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                # message.content
                msg = first.get("message") or {}
                content = msg.get("content")
                if content:
                    return content if isinstance(content, str) else str(content)
                # older openai style: 'text'
                if "text" in first:
                    return first.get("text", "")
                # delta streaming pieces
                if "delta" in first and isinstance(first["delta"], dict):
                    return first["delta"].get("content", "") or first["delta"].get("text", "")
        # Groq legacy / different shape: output -> [ { content: [ { text: "..." } ] } ]
        output = raw.get("output")
        if isinstance(output, list) and output:
            first = output[0]
            if isinstance(first, dict):
                content_list = first.get("content") or first.get("contents") or []
                if isinstance(content_list, list) and content_list:
                    c0 = content_list[0]
                    if isinstance(c0, dict):
                        return c0.get("text") or c0.get("content") or str(c0)
                    return str(c0)
                # fallback to text key
                if "text" in first:
                    return first.get("text", "")
        # fallback: stringify
        return json.dumps(raw, ensure_ascii=False)
    except Exception:
        logging.exception("Error parsing Groq response")
        return str(raw)
# --- Main Logic ---
def get_ai_response(question: str, context: str) -> dict:
    logging.info("get_ai_response called")
    
    # 1. Safety Check (Pre-LLM) 
    if _looks_complex(question, context):
        return {
            "reponse_ia": "Votre demande semble complexe. Je passe la main à un expert humain.",
            "statut": "handoff"
        }

    # 2. Build Messages
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"CONTEXTE DE LA BASE DE CONNAISSANCES:\n{context.strip() if context else 'Aucune info'}"},
        {"role": "user", "content": question}
    ]

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 512
    }

    # 3. Call LLM
    raw = _call_groq(payload)
    if isinstance(raw, dict) and raw.get("error"):
        return {"reponse_ia": "Service momentanément indisponible.", "statut": "faq"}

    answer = _extract_text_from_groq(raw).strip()

    # 4. Safety Check (Post-LLM)
    answer_lower = answer.lower()
    handoff_pattern = r"\[\s*hand[- ]?off_required\s*\]" 
    
    if re.search(handoff_pattern, answer, flags=re.IGNORECASE):
        # On nettoie le tag pour que l'utilisateur ne le voie pas
        cleaned = re.sub(handoff_pattern, "", answer, flags=re.IGNORECASE).strip()
        return {
            "reponse_ia": cleaned,
            "statut": "handoff"
        }
    # Check Handoff tag généré par le LLM
    # detect any case variant of [HANDOFF_REQUIRED]
   
    # Check refus de réponse
    if any(phr in answer_lower for phr in ["je n'ai pas", "je ne dispose pas", "je ne sais pas", "pas accès"]):
        return {
            "reponse_ia": "Je n'ai pas l'information nécessaire. Je passe la main à un expert.",
            "statut": "handoff"
        }

    statut = _classify_simple(question)
    
    return {
        "reponse_ia": answer,
        "statut": statut
    }

# Helper pour l'affichage simple
def get_ai_response_text(question: str, context: str) -> str:
    return get_ai_response(question, context)["reponse_ia"]

if __name__ == "__main__":
    print(json.dumps(get_ai_response("Comment déclarer un sinistre ?", "Pour déclarer un sinistre, appelez le 06..."), indent=2))