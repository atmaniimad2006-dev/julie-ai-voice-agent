import pytest
from unittest.mock import patch, MagicMock
from agent.agent import _looks_complex, _classify_simple, _extract_text_from_groq, get_ai_response

def test_looks_complex_empty_context():
    # Empty context should trigger handoff
    assert _looks_complex("Quel est le délai ?", "") == True
    assert _looks_complex("Quel est le délai ?", "   ") == True

def test_looks_complex_with_keywords():
    context = "Voici les informations sur l'assurance."
    assert _looks_complex("J'ai besoin d'un avocat pour mon litige", context) == True
    assert _looks_complex("Procédure pénale en cours", context) == True

def test_looks_complex_long_question():
    context = "Le contrat couvre les dégâts des eaux."
    long_question = "a " * 401
    assert _looks_complex(long_question, context) == True
    
    multi_part_question = "Question 1? Question 2? Question 3?"
    assert _looks_complex(multi_part_question, context) == True

def test_looks_complex_simple_question():
    context = "Le contrat couvre les dégâts des eaux. Veuillez nous envoyer une lettre."
    assert _looks_complex("Est-ce que je suis couvert ?", context) == False

def test_classify_simple():
    assert _classify_simple("Comment faire une déclaration de sinistre ?") == "sinistre"
    assert _classify_simple("Quel est le numéro pour un accident ?") == "sinistre"
    assert _classify_simple("Où trouver mon attestation ?") == "faq"

def test_extract_text_from_groq():
    # OpenAI-like format
    resp1 = {"choices": [{"message": {"content": "Voici la réponse."}}]}
    assert _extract_text_from_groq(resp1) == "Voici la réponse."
    
    # Delta format
    resp2 = {"choices": [{"delta": {"content": "En direct..."}}]}
    assert _extract_text_from_groq(resp2) == "En direct..."

@patch('agent.agent._call_groq')
def test_get_ai_response_simple(mock_call_groq):
    mock_call_groq.return_value = {"choices": [{"message": {"content": "Voici la procédure."}}]}
    
    res = get_ai_response("Comment être remboursé ?", "La procédure est d'envoyer un mail.")
    
    assert res["reponse_ia"] == "Voici la procédure."
    assert res["statut"] == "faq"

@patch('agent.agent._call_groq')
def test_get_ai_response_handoff_tag(mock_call_groq):
    mock_call_groq.return_value = {"choices": [{"message": {"content": "Je vais vous aider. [HANDOFF_REQUIRED]"}}]}
    
    res = get_ai_response("J'ai un litige juridique", "Le contrat ne couvre pas cela.")
    
    assert res["statut"] == "handoff"
    assert res["reponse_ia"] == "Je vais vous aider."

@patch('agent.agent._call_groq')
def test_get_ai_response_refusal(mock_call_groq):
    mock_call_groq.return_value = {"choices": [{"message": {"content": "Je n'ai pas cette information."}}]}
    
    res = get_ai_response("Combien coûte l'option premium ?", "Information non disponible dans le contexte.")
    
    assert res["statut"] == "handoff"
    assert "passe la main" in res["reponse_ia"]
