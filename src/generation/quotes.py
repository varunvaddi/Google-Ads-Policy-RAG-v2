"""Check whether a policy quote really appears in the retrieved text."""


def normalize(text):
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(a, b)
    return " ".join(text.split()).lower()


def find_source(quote, chunks):
    """The retrieved chunk that contains the quote word for word, if any."""
    wanted = normalize(quote).strip('" .')
    if len(wanted) < 20:
        return None
    return next((c for c in chunks if wanted in normalize(c["content"])), None)
