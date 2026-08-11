import os
import streamlit as st

from document_processor import (
    extract_text,
    chunk_text
)

from rag_engine import (
    retriever,
    ask_chatbot
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Career Guidance AI",
    page_icon="🎯",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #777;
        margin-bottom: 30px;
    }

    .stButton > button {
        width: 100%;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "document_name" not in st.session_state:
    st.session_state.document_name = ""


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🎯 Career Guidance AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Upload your resume, CV, job description, or career document
    and ask questions based on your document.
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("📄 Your Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF or DOCX",
        type=["pdf", "docx"],
        help="Upload your resume, CV, job description, or career document."
    )

    st.divider()

    # -----------------------------------------------------
    # PROCESS DOCUMENT
    # -----------------------------------------------------

    if uploaded_file is not None:

        st.write(
            f"**Selected:** {uploaded_file.name}"
        )

        if st.button(
            "🚀 Process Document"
        ):

            with st.spinner(
                "Reading and processing your document..."
            ):

                try:

                    # -------------------------------------
                    # Create upload directory
                    # -------------------------------------

                    upload_directory = "data/uploads"

                    os.makedirs(
                        upload_directory,
                        exist_ok=True
                    )


                    # -------------------------------------
                    # Save uploaded file
                    # -------------------------------------

                    file_path = os.path.join(
                        upload_directory,
                        uploaded_file.name
                    )

                    with open(
                        file_path,
                        "wb"
                    ) as file:

                        file.write(
                            uploaded_file.getbuffer()
                        )


                    # -------------------------------------
                    # Extract text
                    # -------------------------------------

                    text = extract_text(
                        uploaded_file
                    )


                    # -------------------------------------
                    # Check document
                    # -------------------------------------

                    if not text.strip():

                        st.error(
                            "Could not extract text from this document."
                        )

                        st.stop()


                    # -------------------------------------
                    # Chunk document
                    # -------------------------------------

                    chunks = chunk_text(
                        text
                    )


                    # -------------------------------------
                    # Add chunks to retriever
                    # -------------------------------------

                    retriever.add_documents(
                        chunks
                    )


                    # -------------------------------------
                    # Update session
                    # -------------------------------------

                    st.session_state.document_uploaded = True

                    st.session_state.document_name = (
                        uploaded_file.name
                    )

                    # Clear previous conversation
                    st.session_state.messages = []


                    # -------------------------------------
                    # Success
                    # -------------------------------------

                    st.success(
                        "Document processed successfully!"
                    )

                    st.info(
                        f"{len(chunks)} text chunks created."
                    )


                except Exception as e:

                    st.error(
                        f"Error processing document: {e}"
                    )


    # =====================================================
    # DOCUMENT STATUS
    # =====================================================

    st.divider()

    st.subheader("📌 Document Status")

    if st.session_state.document_uploaded:

        st.success(
            "Document ready"
        )

        st.write(
            st.session_state.document_name
        )

    else:

        st.warning(
            "No document uploaded"
        )


    # =====================================================
    # CLEAR CHAT
    # =====================================================

    st.divider()

    if st.button(
        "🗑️ Clear Chat"
    ):

        st.session_state.messages = []

        st.rerun()


# =========================================================
# WELCOME MESSAGE
# =========================================================

if not st.session_state.messages:

    st.info(
        """
        👋 **Welcome!**

        Upload a career-related document from the sidebar.

        You can then ask questions such as:

        • What are my strongest skills?

        • What career path suits my profile?

        • What skills am I missing?

        • Which projects are most relevant?

        • What should I learn next?

        • How well does my resume match this job description?
        """
    )


# =========================================================
# DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# =========================================================
# CHAT INPUT
# =========================================================

query = st.chat_input(
    "Ask something about your document..."
)


if query:

    # =====================================================
    # CHECK DOCUMENT
    # =====================================================

    if not st.session_state.document_uploaded:

        st.warning(
            "📄 Please upload and process a document first."
        )

        st.stop()


    # =====================================================
    # ADD USER MESSAGE
    # =====================================================

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )


    with st.chat_message(
        "user"
    ):

        st.markdown(
            query
        )


    # =====================================================
    # PREVIOUS CONVERSATION
    # =====================================================

    history = ""

    for message in st.session_state.messages[-6:]:

        history += (
            f"{message['role']}: "
            f"{message['content']}\n"
        )


    # =====================================================
    # GENERATE ANSWER
    # =====================================================

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "🔍 Searching your document..."
        ):

            try:

                result = ask_chatbot(
                    query,
                    history
                )


                answer = result["answer"]


                # -----------------------------------------
                # Display answer
                # -----------------------------------------

                st.markdown(
                    answer
                )


                # =================================================
                # RAG PIPELINE DETAILS
                # =================================================

                with st.expander(
                    "🔍 View RAG Pipeline"
                ):

                    # ---------------------------------------------
                    # Query rewriting
                    # ---------------------------------------------

                    st.markdown(
                        "### 1️⃣ Query Rewriting"
                    )

                    st.code(
                        result[
                            "rewritten_query"
                        ]
                    )


                    # ---------------------------------------------
                    # Hybrid retrieval
                    # ---------------------------------------------

                    st.markdown(
                        "### 2️⃣ Hybrid Retrieval"
                    )

                    retrieved_docs = result[
                        "retrieved"
                    ]

                    if retrieved_docs:

                        for i, doc in enumerate(
                            retrieved_docs,
                            start=1
                        ):

                            st.write(
                                f"**{i}.** "
                                f"{doc['text']}"
                            )

                    else:

                        st.write(
                            "No documents retrieved."
                        )


                    # ---------------------------------------------
                    # Reranking
                    # ---------------------------------------------

                    st.markdown(
                        "### 3️⃣ Reranking"
                    )

                    reranked_docs = result[
                        "reranked"
                    ]

                    if reranked_docs:

                        for i, doc in enumerate(
                            reranked_docs,
                            start=1
                        ):

                            st.write(
                                f"🏆 **Rank {i}**"
                            )

                            st.write(
                                doc["text"]
                            )

                    else:

                        st.write(
                            "No reranked documents."
                        )


            except Exception as e:

                answer = (
                    "❌ Something went wrong while "
                    "processing your question.\n\n"
                    f"Error: `{e}`"
                )

                st.error(
                    answer
                )


    # =====================================================
    # SAVE ASSISTANT MESSAGE
    # =====================================================

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )