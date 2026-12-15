
import pandas as pd


def validate_corpus(corpus):
    """Validate corpus documents."""

    assert isinstance(corpus, dict), "Corpus must be a dictionary."

    invalid_docs = []

    for doc_id, document in corpus.items():
        if not doc_id:
            invalid_docs.append(doc_id)
            continue

        if not isinstance(document, dict):
            invalid_docs.append(doc_id)
            continue

        text = document.get("text", "")

        if not isinstance(text, str) or not text.strip():
            invalid_docs.append(doc_id)

    if invalid_docs:
        raise ValueError(
            f"Found {len(invalid_docs)} invalid documents."
        )

    print(f"Corpus validation passed: {len(corpus)} documents.")


def validate_queries(queries):
    """Validate query records."""

    assert isinstance(queries, dict), "Queries must be a dictionary."

    invalid_queries = []

    for query_id, query_text in queries.items():
        if not query_id or not isinstance(query_text, str):
            invalid_queries.append(query_id)
            continue

        if not query_text.strip():
            invalid_queries.append(query_id)

    if invalid_queries:
        raise ValueError(
            f"Found {len(invalid_queries)} invalid queries."
        )

    print(f"Query validation passed: {len(queries)} queries.")


def validate_qrels(qrels, corpus, queries):
    """Validate query relevance judgments."""

    required_columns = {"query-id", "corpus-id", "score"}

    if not required_columns.issubset(qrels.columns):
        raise ValueError(
            f"Qrels must contain columns: {required_columns}"
        )

    missing_queries = set(qrels["query-id"]) - set(queries.keys())
    missing_documents = set(qrels["corpus-id"]) - set(corpus.keys())

    if missing_queries:
        raise ValueError(
            f"Qrels reference {len(missing_queries)} missing queries."
        )

    if missing_documents:
        raise ValueError(
            f"Qrels reference {len(missing_documents)} missing documents."
        )

    if qrels["score"].isna().any():
        raise ValueError("Qrels contain missing relevance scores.")

    if qrels.duplicated(subset=["query-id", "corpus-id"]).any():
        raise ValueError("Qrels contain duplicate query-document pairs.")

    print(f"Qrels validation passed: {len(qrels)} judgments.")


def validate_dataset(corpus, queries, qrels):
    """Run all dataset validation checks."""

    print("\nRunning dataset validation...\n")

    validate_corpus(corpus)
    validate_queries(queries)
    validate_qrels(qrels, corpus, queries)

    print("\nAll dataset validation checks passed!")

    return True


def get_dataset_statistics(corpus, queries, qrels):
    """Generate basic dataset statistics."""

    document_lengths = [
        len(document["text"].split())
        for document in corpus.values()
    ]

    query_lengths = [
        len(query.split())
        for query in queries.values()
    ]

    statistics = {
        "total_documents": len(corpus),
        "total_queries": len(queries),
        "total_qrels": len(qrels),
        "unique_judged_queries": qrels["query-id"].nunique(),
        "unique_relevant_documents": qrels["corpus-id"].nunique(),
        "average_document_length": sum(document_lengths) / len(document_lengths),
        "average_query_length": sum(query_lengths) / len(query_lengths),
    }

    return statistics
