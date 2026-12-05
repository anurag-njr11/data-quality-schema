from copy import deepcopy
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
    raise NotImplementedError

def tfidf(doc, corpus_texts):
    """Return {term: round(tf*idf, 4)} for terms in doc, terms sorted.
    tf = count/total_tokens; idf = log((1+N)/(1+df)) + 1 over corpus_texts."""
    raise NotImplementedError

def cosine(a, b):
    """Cosine similarity of two tf-idf dict vectors, round(.,4); 0.0 if either is empty."""
    raise NotImplementedError

def classify(doc, labeled_corpus):
    """Nearest-centroid-style: return the label of the corpus text with the highest
    cosine similarity to doc; break ties by the alphabetically smallest label."""
    raise NotImplementedError





def record_run(store, params, metrics) -> int:
    """Append a run and return its new ID."""
    run_id = len(store) + 1
    store.append({
        "run_id": run_id,
        "params": deepcopy(params),
        "metrics": deepcopy(metrics),
    })
    return run_id


def best_run(store, metric, mode="max") -> int:
    """Return the best run ID, using the smallest ID to break ties."""
    if mode not in ("max", "min"):
        raise ValueError("mode must be 'max' or 'min'")

    direction = -1 if mode == "max" else 1
    candidates = (
        (direction * run["metrics"][metric], run["run_id"])
        for run in store
        if metric in run["metrics"]
    )
    return min(candidates, default=(0, -1))[1]


def get_metric(store, run_id, metric) -> float | None:
    """Return a run's metric rounded to two decimals, if available."""
    for run in store:
        if run["run_id"] == run_id:
            value = run["metrics"].get(metric)
            return None if value is None else round(float(value), 2)
    return None
	
store = []
params = {"max_depth": 5}
metrics = {"f1": 0.81, "loss": 0.246}

assert record_run(store, params, metrics) == 1
assert record_run(store, {"max_depth": 10}, {"f1": 0.83, "loss": 0.19}) == 2
assert record_run(store, {"max_depth": 15}, {"f1": 0.83}) == 3

params["max_depth"] = 99
metrics["f1"] = 0.99
assert store[0]["params"]["max_depth"] == 5
assert get_metric(store, 1, "f1") == 0.81

assert best_run(store, "f1") == 2                # Run 2 wins the tie.
assert best_run(store, "loss", mode="min") == 2  # Run 3 has no loss.
assert best_run(store, "accuracy") == -1

assert get_metric(store, 1, "loss") == 0.25
assert get_metric(store, 3, "loss") is None
assert get_metric(store, 99, "f1") is None
