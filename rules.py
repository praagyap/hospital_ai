def apply_safety_rules(symptoms, department):
    s = symptoms.lower()

    emergency_triggers = [
        "chest pain",
        "unconscious",
        "severe shortness of breath",
        "difficulty breathing",
        "seizure",
        "stroke",
    ]

    if any(trigger in s for trigger in emergency_triggers):
        return "Emergency"

    # Specific high-risk combo
    if "chest pain" in s and ("sweating" in s or "shortness of breath" in s):
        return "Emergency"

    return department
