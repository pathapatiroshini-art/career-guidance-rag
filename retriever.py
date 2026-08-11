import re
import chromadb

from rank_bm25 import BM25Okapi
from chromadb.utils import embedding_functions


# =========================================================
# HYBRID RETRIEVER
# =========================================================

class HybridRetriever:

    def __init__(self):

        # -------------------------------------------------
        # ChromaDB persistent storage
        # -------------------------------------------------

        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        # -------------------------------------------------
        # Sentence Transformer embedding model
        # -------------------------------------------------

        self.embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )

        # -------------------------------------------------
        # Create / load collection
        # -------------------------------------------------

        self.collection = (
            self.client.get_or_create_collection(
                name="career_documents",
                embedding_function=self.embedding_function
            )
        )

        # -------------------------------------------------
        # Store current document chunks
        # -------------------------------------------------

        self.documents = []

        # BM25 index
        self.bm25 = None


    # =====================================================
    # TEXT TOKENIZATION
    # =====================================================

    def tokenize(self, text):

        tokens = re.findall(
            r"\b[a-zA-Z0-9+#.-]+\b",
            text.lower()
        )

        return tokens


    # =====================================================
    # ADD DOCUMENT CHUNKS
    # =====================================================

    def add_documents(self, chunks):

        # -------------------------------------------------
        # Remove previous document data
        # -------------------------------------------------

        try:

            existing_data = self.collection.get()

            existing_ids = existing_data.get(
                "ids",
                []
            )

            if existing_ids:

                self.collection.delete(
                    ids=existing_ids
                )

        except Exception as e:

            print(
                f"Warning while clearing collection: {e}"
            )


        # -------------------------------------------------
        # Store chunks in memory
        # -------------------------------------------------

        self.documents = chunks


        # -------------------------------------------------
        # Create BM25 index
        # -------------------------------------------------

        tokenized_documents = [

            self.tokenize(document)

            for document in chunks

        ]


        if tokenized_documents:

            self.bm25 = BM25Okapi(
                tokenized_documents
            )

        else:

            self.bm25 = None


        # -------------------------------------------------
        # Add chunks to ChromaDB
        # -------------------------------------------------

        if chunks:

            ids = [

                f"chunk_{i}"

                for i in range(
                    len(chunks)
                )

            ]

            self.collection.add(

                documents=chunks,

                ids=ids

            )


    # =====================================================
    # KEYWORD SEARCH — BM25
    # =====================================================

    def keyword_search(
        self,
        query,
        top_k=5
    ):

        if not self.documents:

            return []


        if self.bm25 is None:

            return []


        # -------------------------------------------------
        # Tokenize query
        # -------------------------------------------------

        query_tokens = self.tokenize(
            query
        )


        # -------------------------------------------------
        # Calculate BM25 scores
        # -------------------------------------------------

        scores = self.bm25.get_scores(
            query_tokens
        )


        # -------------------------------------------------
        # Rank documents
        # -------------------------------------------------

        ranked_indices = sorted(

            range(len(scores)),

            key=lambda i: scores[i],

            reverse=True

        )


        results = []


        for index in ranked_indices[:top_k]:

            results.append({

                "text":
                    self.documents[index],

                "score":
                    float(scores[index]),

                "source":
                    "keyword"

            })


        return results


    # =====================================================
    # VECTOR SEARCH — CHROMADB
    # =====================================================

    def vector_search(
        self,
        query,
        top_k=5
    ):

        if not self.documents:

            return []


        if self.collection.count() == 0:

            return []


        # -------------------------------------------------
        # Query ChromaDB
        # -------------------------------------------------

        results = self.collection.query(

            query_texts=[query],

            n_results=min(
                top_k,
                self.collection.count()
            )

        )


        documents = results[
            "documents"
        ][0]


        distances = results.get(
            "distances",
            [[]]
        )[0]


        output = []


        for document, distance in zip(
            documents,
            distances
        ):

            # Chroma distance:
            # lower = more similar
            #
            # Convert to a simple
            # similarity-style score.

            similarity_score = (
                1 / (1 + float(distance))
            )


            output.append({

                "text":
                    document,

                "score":
                    similarity_score,

                "source":
                    "vector"

            })


        return output


    # =====================================================
    # NORMALIZE SCORES
    # =====================================================

    def normalize_scores(
        self,
        results
    ):

        if not results:

            return []


        scores = [
            result["score"]
            for result in results
        ]


        min_score = min(scores)
        max_score = max(scores)


        # Avoid division by zero

        if max_score == min_score:

            for result in results:

                result["normalized_score"] = 1.0

            return results


        for result in results:

            result["normalized_score"] = (

                (result["score"] - min_score)

                /

                (max_score - min_score)

            )


        return results


    # =====================================================
    # HYBRID SEARCH
    # =====================================================

    def hybrid_search(
        self,
        query,
        top_k=8
    ):

        # -------------------------------------------------
        # Keyword retrieval
        # -------------------------------------------------

        keyword_results = (
            self.keyword_search(
                query,
                top_k
            )
        )


        # -------------------------------------------------
        # Vector retrieval
        # -------------------------------------------------

        vector_results = (
            self.vector_search(
                query,
                top_k
            )
        )


        # -------------------------------------------------
        # Normalize scores
        # -------------------------------------------------

        keyword_results = (
            self.normalize_scores(
                keyword_results
            )
        )


        vector_results = (
            self.normalize_scores(
                vector_results
            )
        )


        # -------------------------------------------------
        # Combine results
        # -------------------------------------------------

        combined = {}


        # -------------------------------------------------
        # Keyword score
        # -------------------------------------------------

        for result in keyword_results:

            text = result["text"]


            if text not in combined:

                combined[text] = {

                    "text":
                        text,

                    "keyword_score":
                        0.0,

                    "vector_score":
                        0.0

                }


            combined[text][
                "keyword_score"
            ] = result[
                "normalized_score"
            ]


        # -------------------------------------------------
        # Vector score
        # -------------------------------------------------

        for result in vector_results:

            text = result["text"]


            if text not in combined:

                combined[text] = {

                    "text":
                        text,

                    "keyword_score":
                        0.0,

                    "vector_score":
                        0.0

                }


            combined[text][
                "vector_score"
            ] = result[
                "normalized_score"
            ]


        # =================================================
        # HYBRID SCORE
        # =================================================
        #
        # 50% Keyword
        # 50% Vector
        #
        # You can tune these later.
        # =================================================

        final_results = []


        for item in combined.values():

            hybrid_score = (

                0.5
                * item["keyword_score"]

                +

                0.5
                * item["vector_score"]

            )


            final_results.append({

                "text":
                    item["text"],

                "score":
                    hybrid_score,

                "keyword_score":
                    item["keyword_score"],

                "vector_score":
                    item["vector_score"],

                "source":
                    "hybrid"

            })


        # -------------------------------------------------
        # Sort by hybrid score
        # -------------------------------------------------

        final_results.sort(

            key=lambda x:
                x["score"],

            reverse=True

        )


        return final_results[
            :top_k
        ]