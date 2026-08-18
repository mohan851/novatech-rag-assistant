import streamlit as st
from rag_pipeline import get_qa_chain

st.set_page_config(page_title="NovaTech Internal Assistant", page_icon="🤖")
st.title("🤖 NovaTech Internal Assistant")
st.caption(
    "Ask about HR policy, onboarding, engineering standards, security policy, "
    "or the product knowledge base."
)


@st.cache_resource(show_spinner="Loading knowledge base (first run builds the index)...")
def load_chain():
    return get_qa_chain()


qa_chain = load_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = qa_chain.invoke(prompt)
            answer = result["answer"]
            sources = result.get("context", [])

            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    seen = set()
                    for doc in sources:
                        src = doc.metadata.get("source", "unknown")
                        if src not in seen:
                            seen.add(src)
                            st.write(f"- {src.split(chr(92))[-1].split('/')[-1]}")

    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.sidebar:
    st.header("About")
    st.write(
        "This assistant answers questions using retrieval-augmented "
        "generation (RAG) over NovaTech's internal documents, powered by "
        "Groq + LangChain + Chroma."
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
