
import streamlit as st
import uuid

from langchain_core.messages import AIMessage, HumanMessage

from graph import graph, get_workflow_diagram


# ==========================================
# 1. Page configuration
# ==========================================

st.set_page_config(
    page_title="Intelligent Customer Support",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ Intelligent Customer Support")

st.caption(
    "AI-powered E-commerce Customer Assistance | "
    "Powered by LangGraph + Groq"
)


# ==========================================
# 2. Initialize session state
# ==========================================

if "thread_id" not in st.session_state:

    st.session_state.thread_id = str(uuid.uuid4())


if "chat_history" not in st.session_state:

    st.session_state.chat_history = []


# ==========================================
# 3. New conversation
# ==========================================

if st.button("➕ Start New Conversation"):

    st.session_state.thread_id = str(uuid.uuid4())

    st.session_state.chat_history = []

    st.rerun()


# ==========================================
# 4. Display conversation history
# ==========================================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# ==========================================
# 5. Customer input
# ==========================================

support_topic = st.radio(
    "Choose a support topic",
    ["Order Tracking", "Refund Support", "Product Enquiry"],
    horizontal=True
)

prompt = st.chat_input(
    f"Ask a question about your {support_topic.lower()}..."
)


if prompt:

    st.session_state.chat_history.append({
        "role": "user",
        "content": prompt,
        "support_topic": support_topic
    })

    with st.chat_message("user"):

        st.write(prompt)


    # ======================================
    # 6. LangGraph configuration
    # ======================================

    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }


    # ======================================
    # 7. Execute LangGraph
    # ======================================

    with st.chat_message("assistant"):

        with st.spinner(
            "Groq AI is processing your request..."
        ):

            try:
                conversation_messages = []

                for message in st.session_state.chat_history:

                    content = message["content"]

                    if message["role"] == "user" and "support_topic" in message:
                        content = (
                            f"Support topic: {message['support_topic']}\n"
                            f"Customer question: {content}"
                        )

                    if message["role"] == "user":
                        conversation_messages.append(
                            HumanMessage(content=content)
                        )
                    else:
                        conversation_messages.append(
                            AIMessage(content=content)
                        )

                result = graph.invoke(

                    {
                        "query": prompt,

                        "messages": conversation_messages
                    },

                    config=config
                )

                response = result["response"]

                st.write(response)

            except Exception as e:

                response = (
                    "Sorry, something went wrong "
                    "while processing your request."
                )

                st.error(f"Error: {str(e)}")


    # ======================================
    # 8. Save displayed conversation
    # ======================================

    st.session_state.chat_history.append({

        "role": "assistant",

        "content": response

    })


# ==========================================
# 9. Display workflow visualization
# ==========================================

with st.expander("View LangGraph Workflow"):

    try:

        diagram = graph.get_graph().draw_mermaid_png()

        st.image(
            diagram,
            caption="Intelligent Customer Support Workflow"
        )

    except Exception:

        st.code(
            get_workflow_diagram(),
            language="mermaid"
        )


# ==========================================
# 10. Application information
# ==========================================

with st.sidebar:

    st.subheader("System Information")

    st.write("**LLM:** GPT-OSS-20B")

    st.write("**Provider:** Groq")

    st.write("**Framework:** LangGraph")

    st.write("**Interface:** Streamlit")

    st.write("**Memory:** Current-session chat history")

    st.divider()

    st.caption(
        "Demonstration application. "
        "Order and product information "
        "uses sample data."
    )
