import streamlit as st
from agent import MedicalAgent

st.set_page_config(page_title="AI Medical Triage", page_icon=":hospital:", layout="centered")


@st.cache_resource
def get_agent() -> MedicalAgent:
    return MedicalAgent()


def main() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #f3f9f7 0%, #eef4ff 100%);
            }
            .hero-card {
                background: #ffffff;
                border: 1px solid #dbe7f7;
                border-radius: 16px;
                padding: 1.2rem 1.2rem 0.9rem 1.2rem;
                box-shadow: 0 10px 24px rgba(17, 41, 74, 0.06);
                margin-bottom: 1rem;
            }
            .section-card {
                background: #ffffff;
                border-left: 6px solid #2a9d8f;
                border-radius: 12px;
                padding: 1rem 1rem 0.85rem 1rem;
                box-shadow: 0 8px 20px rgba(24, 58, 93, 0.06);
                margin: 0.8rem 0;
            }
            .doctor-note {
                font-weight: 600;
                color: #1f3b57;
                margin-bottom: 0.35rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin:0; color:#1f3b57;">AI Medical Triage System</h2>
            <p style="margin-top:0.55rem; color:#37536f;">
                Describe your symptoms to receive likely conditions, a suggested care category, and doctor recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    agent = get_agent()
    user_input = st.text_area("Enter your symptoms", height=140)
    if user_input.strip():
        prediction, doctors = agent.handle_query(user_input)
        possible = prediction.get("possible_diseases", [])
        possible_text = ", ".join(possible) if possible else prediction["likely_disease"]

        st.markdown(
            f"""
            <div class="section-card">
                <div style="font-weight:700; color:#1f3b57; margin-bottom:0.3rem;">Clinical Summary</div>
                <div style="color:#2e4a66;">
                    Based on your reported symptoms, the possible conditions include: <b>{possible_text}</b>.
                </div>
                <div style="color:#2e4a66; margin-top:0.45rem;">
                    The most likely condition at this stage is <b>{prediction['likely_disease']}</b>.
                </div>
                <div style="color:#2e4a66; margin-top:0.45rem;">
                    Suggested care category: <b>{prediction['recommended_department']}</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div class='doctor-note'>Here are the recommended doctors for your case.</div>",
            unsafe_allow_html=True,
        )
        if doctors.empty:
            st.info("No doctor found for this department right now.")
        else:
            display_cols = [
                "doctor_name",
                "department",
                "experience_years",
                "rating",
                "availability",
                "distance_km",
            ]
            for _, row in doctors[display_cols].reset_index(drop=True).iterrows():
                available_text = "Available" if int(row["availability"]) == 1 else "Currently unavailable"
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div style="font-weight:700; color:#1f3b57;">{row['doctor_name']}</div>
                        <div style="color:#2e4a66;">Department: {row['department']}</div>
                        <div style="color:#2e4a66;">Experience: {int(row['experience_years'])} years</div>
                        <div style="color:#2e4a66;">Rating: {row['rating']}</div>
                        <div style="color:#2e4a66;">Distance: {row['distance_km']} km</div>
                        <div style="color:#2a9d8f; font-weight:600;">{available_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info("Enter symptoms to view possible conditions and doctor recommendations.")


if __name__ == "__main__":
    main()
