import pandas as pd
from rag import RAGEngine
from llm import predict_diseases_and_department
from rules import apply_safety_rules


class MedicalAgent:
    def __init__(self):
        self.rag = RAGEngine()
        self.doctors_df = pd.read_csv("data/doctors.csv")
        self.valid_departments = set(self.doctors_df["department"].dropna().unique().tolist())

    def _department_from_docs(self, docs):
        departments = []
        for doc in docs:
            dep = doc.metadata.get("department", "")
            if not dep and "Department:" in doc.page_content:
                dep = doc.page_content.split("Department:")[-1].strip().splitlines()[0].strip()
            if dep:
                departments.append(dep)

        if not departments:
            return None

        return pd.Series(departments).value_counts().idxmax()

    def _possible_diseases_from_docs(self, docs, top_k=3):
        diseases = []
        for doc in docs:
            disease = (doc.metadata.get("disease_name", "") or "").strip()
            if not disease and "Disease Name:" in doc.page_content:
                disease = (
                    doc.page_content.split("Disease Name:")[-1]
                    .strip()
                    .splitlines()[0]
                    .strip()
                )
            if disease:
                diseases.append(disease)

        if not diseases:
            return ["General illness"]

        ranked = pd.Series(diseases).value_counts().index.tolist()
        return ranked[:top_k]

    def _resolve_department(self, llm_department, docs, user_query):
        department = None

        if llm_department in self.valid_departments:
            department = llm_department
        else:
            from_docs = self._department_from_docs(docs)
            if from_docs in self.valid_departments:
                department = from_docs

        if department is None:
            department = "General Medicine"

        department = apply_safety_rules(user_query, department)
        return department

    def _recommend_doctors(self, department):
        df = self.doctors_df.copy()

        # Prefer currently available doctors in the selected department
        filtered = df[(df["department"] == department) & (df["availability"] == 1)]

        # Fallback if none currently available
        if filtered.empty:
            filtered = df[df["department"] == department]

        # Ranking: higher rating, higher experience, shorter distance
        filtered = filtered.sort_values(
            by=["rating", "experience_years", "distance_km"],
            ascending=[False, False, True],
        )
        return filtered.head(3)

    def handle_query(self, user_query):
        docs = self.rag.retrieve(user_query, k=5)
        context = self.rag.build_context(docs)
        possible_diseases = self._possible_diseases_from_docs(docs, top_k=3)

        prediction = predict_diseases_and_department(context, user_query)

        # If model output is weak/unknown, use retrieval-based candidates.
        likely = (prediction.get("likely_disease", "") or "").strip()
        if not likely or likely.lower() == "unknown":
            prediction["likely_disease"] = possible_diseases[0]

        prediction["possible_diseases"] = possible_diseases
        department = self._resolve_department(
            prediction.get("recommended_department"), docs, user_query
        )
        prediction["recommended_department"] = department

        recommended = self._recommend_doctors(department)
        return prediction, recommended
