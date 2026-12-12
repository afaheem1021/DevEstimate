"""Encode task descriptions with MiniLM for training and live predictions.

Run python -m devestimate.embeddings after preparing the SiP task table.
"""

import hashlib

import numpy as np

from . import DATA_DIR

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def embed(texts):
    """Return a float32 matrix with one 384-element row per input description.

    Input order is preserved. Ridge uses the rows as features, and the personal
    adjustment uses their dot products as cosine similarities. Normalizing each
    row to unit length makes that comparison possible.
    """
    global _model
    if _model is None:
        # Load the encoder on first use. Try the local cache before allowing a download.
        from sentence_transformers import SentenceTransformer

        try:
            _model = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(MODEL_NAME)
    vectors = _model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def fingerprint(tasks):
    """Return a SHA-256 digest of the encoder name and ordered task IDs and text.

    Reordering the CSV or editing a description invalidates the cached vectors.
    Estimates and outcomes are excluded because they never enter the encoder.
    """
    lines = [MODEL_NAME] + [
        f"{task_id}\t{text}" for task_id, text in zip(tasks["task_id"], tasks["description"])
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def main():
    """Save the SiP embedding matrix and its row fingerprint together in data/."""
    import pandas as pd

    tasks = pd.read_csv(DATA_DIR / "sip_tasks.csv")
    vectors = embed(tasks["description"])
    np.save(DATA_DIR / "sip_embeddings.npy", vectors)
    (DATA_DIR / "sip_embeddings.txt").write_text(fingerprint(tasks), encoding="utf-8")
    print(f"Saved data/sip_embeddings.npy: {vectors.shape[0]:,} descriptions x {vectors.shape[1]} numbers")


if __name__ == "__main__":
    main()
