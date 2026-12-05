import math
from collections import Counter

CORPUS = [
    ("refund my payment please charge", "billing"),
    ("payment failed card charge declined", "billing"),
    ("where is my package shipping delay", "shipping"),
    ("package not delivered shipping late", "shipping"),
]


def tokenize(text):
    """Lowercase, split on non-alphanumeric characters; return list of tokens."""
    tokens = []
    word = ""

    for char in text.lower():
        if char.isalnum():
            word += char
        else:
            if word:
                tokens.append(word)
                word = ""

    if word:
        tokens.append(word)

    return tokens


def tfidf(doc, corpus_texts):
    """Calculate TF-IDF scores for each term in doc."""

    tokens = tokenize(doc)

    if not tokens:
        return {}

    N = len(corpus_texts)
    counts = Counter(tokens)
    total_tokens = len(tokens)

    result = {}

    for term in sorted(counts):
        tf = counts[term] / total_tokens

        df = sum(
            1 for text in corpus_texts
            if term in tokenize(text)
        )

        idf = math.log((1 + N) / (1 + df)) + 1

        result[term] = round(tf * idf, 4)

    return result


def cosine(a, b):
    """Calculate cosine similarity between two TF-IDF vectors."""

    if not a or not b:
        return 0.0

    # Dot product
    dot_product = sum(
        a.get(term, 0) * b.get(term, 0)
        for term in a
    )

    # Magnitudes
    magnitude_a = math.sqrt(sum(value ** 2 for value in a.values()))
    magnitude_b = math.sqrt(sum(value ** 2 for value in b.values()))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    similarity = dot_product / (magnitude_a * magnitude_b)

    return round(similarity, 4)


def classify(doc, labeled_corpus):
    """Find the most similar training example and return its label."""

    corpus_texts = [text for text, label in labeled_corpus]

    # Convert input document into TF-IDF vector
    doc_vector = tfidf(doc, corpus_texts)

    best_label = None
    best_similarity = -1

    for text, label in labeled_corpus:

        # Convert training example into TF-IDF vector
        text_vector = tfidf(text, corpus_texts)

        similarity = cosine(doc_vector, text_vector)

        if (
            similarity > best_similarity
            or (
                similarity == best_similarity
                and (best_label is None or label < best_label)
            )
        ):
            best_similarity = similarity
            best_label = label

    return best_label


# Test the classifier
if __name__ == "__main__":

    print("Tokens:", tokenize("Refund my payment!"))

    print("\nTF-IDF:")
    print(tfidf("refund my charge", [text for text, label in CORPUS]))

    print("\nCosine Similarity:")
    print(cosine({"refund": 0.5, "payment": 0.5},
                 {"refund": 0.5, "charge": 0.5}))

    print("\nClassification:")
    print(classify("refund my charge", CORPUS))
