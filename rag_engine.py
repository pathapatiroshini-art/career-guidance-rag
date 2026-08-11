import os
import re

from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from retriever import HybridRetriever


# =========================================================
# LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()


# =========================================================
# GROQ LLM
# =========================================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY is missing. "
        "Please add it to your .env file."
    )


llm = ChatGroq(
    temperature=0,
    model="llama-3.1-8b-instant",
    api_key=api_key
)


# =========================================================
# RETRIEVER
# =========================================================

retriever = HybridRetriever()


# =========================================================
# 1. QUERY REWRITING
# =========================================================

rewrite_prompt = PromptTemplate.from_template(
    """
You are a query rewriting assistant for a
career guidance document chatbot.

The user has uploaded a career-related document
such as a resume, CV, job description, portfolio,
career profile, or professional document.

Rewrite the user's question into a concise,
search-friendly query.

Important:
- Preserve the original meaning.
- Keep important keywords.
- Include relevant context from the conversation.
- Do not answer the question.
- Return ONLY the rewritten search query.

Conversation history:
{history}

User question:
{query}
"""
)


rewrite_chain = rewrite_prompt | llm


def rewrite_query(query, history=""):

    response = rewrite_chain.invoke(
        {
            "query": query,
            "history": history
        }
    )

    rewritten_query = response.content.strip()

    return rewritten_query


# =========================================================
# 2. RERANKING
# =========================================================

rerank_prompt = PromptTemplate.from_template(
    """
You are a document relevance ranking system.

Your task is to rank document chunks according
to how useful they are for answering the user's
question.

User question:
{query}


Document chunks:

{documents}


Return ONLY the numbers of the chunks in order
from most relevant to least relevant.

Example:

2, 4, 1, 3

Do not explain your answer.
"""
)


rerank_chain = rerank_prompt | llm


def rerank_documents(
    query,
    documents
):

    if not documents:
        return []


    # -----------------------------------------------------
    # Prepare chunks
    # -----------------------------------------------------

    document_text = ""

    for index, document in enumerate(
        documents
    ):

        document_text += (
            f"\n\n"
            f"[{index}]\n"
            f"{document['text']}"
        )


    # -----------------------------------------------------
    # Ask LLM to rank
    # -----------------------------------------------------

    response = rerank_chain.invoke(
        {
            "query": query,
            "documents": document_text
        }
    )


    ranking_text = response.content.strip()


    # -----------------------------------------------------
    # Extract numbers safely
    # -----------------------------------------------------

    numbers = re.findall(
        r"\d+",
        ranking_text
    )


    ranked_indices = []

    for number in numbers:

        index = int(number)

        if (
            0 <= index < len(documents)
            and index not in ranked_indices
        ):

            ranked_indices.append(index)


    # -----------------------------------------------------
    # Create ranked document list
    # -----------------------------------------------------

    ranked_documents = []

    for index in ranked_indices:

        ranked_documents.append(
            documents[index]
        )


    # -----------------------------------------------------
    # Add documents that the LLM missed
    # -----------------------------------------------------

    for index, document in enumerate(
        documents
    ):

        if index not in ranked_indices:

            ranked_documents.append(
                document
            )


    return ranked_documents


# =========================================================
# 3. ANSWER GENERATION
# =========================================================

answer_prompt = PromptTemplate.from_template(
    """
You are a personalized career guidance chatbot.

Your job is to answer the user's question using
the information retrieved from their uploaded document.

The uploaded document is the primary source of truth.


USER QUESTION:
{query}


CONVERSATION HISTORY:
{history}


UPLOADED DOCUMENT CONTEXT:
{context}


IMPORTANT RESPONSE RULES:

1. Answer ONLY the question the user asked.

2. Do NOT provide unrelated information.

3. Do NOT automatically provide:
   - strengths
   - skill gaps
   - career options
   - recommendations
   - next steps

   unless the user's question specifically asks for them
   or they are directly necessary to answer the question.

4. Keep the answer focused and concise.

5. If the user asks to list something, simply list the
   relevant information from the document.

6. If the user asks about skills, discuss only the skills.

7. If the user asks about projects, discuss only the projects.

8. If the user asks about education, discuss only education.

9. If the user asks about career options, discuss career
   options using evidence from the document.

10. If the user asks about skill gaps, discuss skill gaps.

11. If the user asks for recommendations, provide
    recommendations based on the document.

12. If the user asks a follow-up question, use the
    conversation history to understand what they mean.

13. Do not invent information that is not supported
    by the uploaded document.

14. If the document does not contain enough information
    to answer the question, say:

    "I couldn't find enough information about this
    in your uploaded document."

15. Do not mention the internal RAG pipeline unless
    the user asks about it.

16. Do not add generic career advice unless requested.


ANSWER STYLE:

Be direct.

Match the length of the answer to the complexity
of the question.

For simple questions, give a simple answer.

For detailed questions, provide a detailed answer.

Do not add unnecessary sections.


Now answer the user's question.
"""
)

answer_chain = answer_prompt | llm


def generate_answer(
    query,
    context,
    history=""
):

    response = answer_chain.invoke(
        {
            "query": query,
            "context": context,
            "history": history
        }
    )

    return response.content.strip()


# =========================================================
# 4. BUILD CONTEXT
# =========================================================

def build_context(
    documents,
    max_documents=5
):

    selected_documents = documents[
        :max_documents
    ]

    context_parts = []

    for index, document in enumerate(
        selected_documents,
        start=1
    ):

        context_parts.append(
            f"""
DOCUMENT CHUNK {index}

{document['text']}
"""
        )


    return "\n\n".join(
        context_parts
    )


# =========================================================
# 5. COMPLETE RAG PIPELINE
# =========================================================

def ask_chatbot(
    query,
    history=""
):

    # -----------------------------------------------------
    # STEP 1 — Query rewriting
    # -----------------------------------------------------

    rewritten_query = rewrite_query(
        query,
        history
    )


    # -----------------------------------------------------
    # STEP 2 — Hybrid retrieval
    # -----------------------------------------------------

    retrieved_documents = (
        retriever.hybrid_search(
            rewritten_query,
            top_k=8
        )
    )


    # -----------------------------------------------------
    # STEP 3 — Check retrieval
    # -----------------------------------------------------

    if not retrieved_documents:

        return {
            "answer": (
                "I couldn't find enough relevant "
                "information in your uploaded document "
                "to answer that question."
            ),

            "rewritten_query":
                rewritten_query,

            "retrieved": [],

            "reranked": []
        }


    # -----------------------------------------------------
    # STEP 4 — Reranking
    # -----------------------------------------------------

    reranked_documents = (
        rerank_documents(
            query,
            retrieved_documents
        )
    )


    # -----------------------------------------------------
    # STEP 5 — Select top documents
    # -----------------------------------------------------

    top_documents = (
        reranked_documents[:5]
    )


    # -----------------------------------------------------
    # STEP 6 — Build context
    # -----------------------------------------------------

    context = build_context(
        top_documents
    )


    # -----------------------------------------------------
    # STEP 7 — Generate answer
    # -----------------------------------------------------

    answer = generate_answer(
        query=query,
        context=context,
        history=history
    )


    # -----------------------------------------------------
    # STEP 8 — Return everything
    # -----------------------------------------------------

    return {

        "answer": answer,

        "rewritten_query":
            rewritten_query,

        "retrieved":
            retrieved_documents,

        "reranked":
            reranked_documents,

        "context":
            context
    }