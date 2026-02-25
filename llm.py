import re
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def _parse_output(text: str):
    disease = "Unknown"
    explanation = text.strip() if text.strip() else "No explanation generated."
    department = "General Medicine"

    disease_match = re.search(r"Disease:\s*(.+)", text, flags=re.IGNORECASE)
    explanation_match = re.search(r"Explanation:\s*(.+)", text, flags=re.IGNORECASE)
    department_match = re.search(r"Department:\s*(.+)", text, flags=re.IGNORECASE)

    if disease_match:
        disease = disease_match.group(1).strip()
    if explanation_match:
        explanation = explanation_match.group(1).strip()
    if department_match:
        department = department_match.group(1).strip()

    # Fallbacks when model does not follow strict template.
    if disease == "Unknown":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            disease = lines[0].split(":")[-1].strip()
            if not disease:
                disease = "Unknown"

    return {
        "likely_disease": disease,
        "explanation": explanation,
        "recommended_department": department,
        "raw_output": text,
    }


def predict_diseases_and_department(context: str, user_query: str):
    tokenizer, model = load_model()

    # Keep symptoms early in prompt so they do not get truncated.
    prompt = f"""
You are a hospital triage assistant.

Patient symptoms:
{user_query}

Use this medical knowledge:
{context}

Return EXACTLY 3 lines:
Disease: <most likely disease>
Explanation: <brief clinical reason>
Department: <best hospital department>
""".strip()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return _parse_output(result)
