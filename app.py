import os
import streamlit as st
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

load_dotenv()

IBM_API_KEY = os.getenv("IBM_API_KEY")
IBM_PROJECT_ID = os.getenv("IBM_PROJECT_ID")
IBM_URL = os.getenv("IBM_URL")

st.set_page_config(page_title="CourseSimplify AI", layout="centered")

st.title("CourseSimplify AI")
st.write("AI-powered Course Content Simplification Agent using IBM Granite.")

content = st.text_area("Paste difficult academic content here:", height=250)

level = st.selectbox(
    "Choose explanation level:",
    ["Beginner", "Intermediate", "Advanced"]
)

if st.button("Simplify Content"):
    if not content.strip():
        st.warning("Paste some content first.")
    else:
        prompt = f"""
You are CourseSimplify AI, an academic learning assistant.

Simplify the following academic content for a {level} level student.

Content:
{content}

Give output in this format:

1. Simple Explanation
2. Key Points
3. Real-Life Example
4. Important Terms
5. Viva Questions with Answers
6. Short Summary
7. Difficulty Level
"""

        try:
            credentials = Credentials(
                url=IBM_URL,
                api_key=IBM_API_KEY
            )

            model = ModelInference(
                model_id="ibm/granite-4-h-small",
                credentials=credentials,
                project_id=IBM_PROJECT_ID,
                params={
                    "max_new_tokens": 700,
                    "temperature": 0.3
                }
            )

            response = model.generate_text(prompt=prompt)

            st.subheader("Simplified Output")
            st.write(response)

        except Exception as e:
            st.error("IBM watsonx.ai error")
            st.code(str(e))