import re


def clean_text(text):
    """
    Basic text cleaning for BM25.
    We keep important words because BM25 depends on exact terms.
    """
    if text is None:
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove mentions but keep hashtag words
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")

    # Keep letters, numbers, and common European accented characters
    text = re.sub(r"[^a-zA-Z0-9äöüÄÖÜßéèêàçùâîôûëïüœæ\s]", " ", text)

    # Remove repeated spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text):
    """
    BM25 needs tokenized text.
    """
    return clean_text(text).split()


def make_document_text(row, mode="title_abstract"):
    """
    Create document text from paper fields.

    mode options:
    - title
    - abstract
    - title_abstract
    """
    title = row.get("title", "")
    abstract = row.get("abstract", "")

    if title is None:
        title = ""
    if abstract is None:
        abstract = ""

    if mode == "title":
        return title

    if mode == "abstract":
        return abstract

    return f"{title} {abstract}"
