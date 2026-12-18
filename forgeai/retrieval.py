from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:

    def __init__(self, chunks):
        if not chunks:
            raise ValueError(
                "Retriever requires at least one document chunk."
            )

        self.chunks = chunks

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        self.matrix = self.vectorizer.fit_transform(texts)


    def search(self, query, top_k=4):

        if not query.strip():
            return []

        query_vector = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vector,
            self.matrix
        )[0]

        ranked_indices = similarities.argsort()[::-1]

        results = []

        for index in ranked_indices[:top_k]:

            chunk = self.chunks[index].copy()

            chunk["score"] = round(
                float(similarities[index]),
                4
            )

            results.append(chunk)

        return results


    def build_context(self, query, top_k=4):

        results = self.search(
            query=query,
            top_k=top_k
        )

        context_parts = []

        for result in results:

            location = ""

            if result.get("page"):
                location = f"page {result['page']}"

            elif result.get("row"):
                location = f"row {result['row']}"

            source_label = result["source"]

            if location:
                source_label += f", {location}"

            context_parts.append(
                f"""
[SOURCE: {source_label}]
{result['text']}
"""
            )

        return "\n".join(context_parts), results