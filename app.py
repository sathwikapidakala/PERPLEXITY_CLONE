import streamlit as st
from chatbot import ask_bot

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Perplexity AI Clone",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.stTextInput>div>div>input {
    font-size:18px;
}

.answer-box{
    background:#1E1E1E;
    padding:15px;
    border-radius:10px;
    color:white;
    margin-top:10px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.title("🤖 Perplexity AI Clone")

st.write("Ask questions about programming languages.")

# -----------------------------
# Session State
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Input
# -----------------------------
question = st.text_input(
    "Ask your question",
    placeholder="Example: What is Machine Learning?"
)

# -----------------------------
# Button
# -----------------------------
if st.button("Search"):

    if question.strip() != "":

        with st.spinner("Searching..."):

            answer = ask_bot(question)

            st.session_state.history.append(
                (question, answer)
            )

# -----------------------------
# Chat History
# -----------------------------
for q, a in reversed(st.session_state.history):

    st.markdown(f"### 🙋 You\n{q}")

    st.markdown(
        f"""
<div class="answer-box">
{a}
</div>
""",
        unsafe_allow_html=True
    )