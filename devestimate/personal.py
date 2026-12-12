"""Adjust predicted minutes using the user's similar completed tasks.

Personalization leaves the general model and overrun probability unchanged.
The effect of this adjustment on prediction accuracy has yet to be measured.
"""

import math

import numpy as np

SIMILARITY_FLOOR = 0.5   # Minimum cosine similarity for a task to contribute.
K_PERSONAL = 1.0         # Weight assigned to the unadjusted prediction.


def miss(actual_min, general_min):
    """Return the log ratio of actual to general predicted minutes, clipped to ±3.

    Both durations must be positive. Taking twice as long and taking half as
    long produce equal and opposite corrections. Clipping limits outliers.
    """
    # Subtract the logs so even a very small positive duration cannot round the ratio to zero.
    return float(np.clip(math.log(actual_min) - math.log(general_min), -3, 3))


def adjust(general_min, embedding, past):
    """Return adjusted minutes and the matching tasks, most similar first.

    The new embedding and each vector in the list of (vector, log miss) pairs
    must have unit length. Each match is an (index in past, similarity) pair.
    Without a qualifying match the original duration is returned unchanged.
    """
    if not past:
        return general_min, []
    # One matrix-vector product computes every cosine similarity.
    similarity = np.stack([vector for vector, _ in past]) @ embedding
    matches = [(i, float(s)) for i, s in enumerate(similarity) if s >= SIMILARITY_FLOOR]
    if not matches:
        return general_min, []
    # A zero miss with weight K_PERSONAL dampens the correction when history is sparse.
    # With weight 1, a single identical match contributes half its log miss.
    shift = sum(s * past[i][1] for i, s in matches) / (K_PERSONAL + sum(s for _, s in matches))
    return general_min * math.exp(shift), sorted(matches, key=lambda match: -match[1])
