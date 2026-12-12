"""Build the same features for training, evaluation and live forecasts.

Ridge predicts the natural log of active minutes. Logistic regression uses
the gap between that prediction and the user's estimate to predict an overrun.
"""

import numpy as np


def minutes_inputs(vectors, estimate_min, use_text=True):
    """Return one feature row per task in the order of the input estimates.

    Each positive estimate in minutes must correspond to one description vector.
    The last column holds the log estimate. With use_text=False it is the only
    column, which lets us measure what the description adds.
    """
    log_estimate = np.log(np.asarray(estimate_min, dtype=float)).reshape(-1, 1)
    return np.hstack([vectors, log_estimate]) if use_text else log_estimate


def overrun_inputs(log_minutes, estimate_min):
    """Return the log ratio of estimated to predicted minutes and the log estimate.

    A negative log ratio means the predicted time exceeds the
    estimate. The second feature lets risk vary with the size of the task
    even when two tasks have the same proportional gap.
    """
    log_estimate = np.log(np.asarray(estimate_min, dtype=float))
    return np.column_stack([log_estimate - log_minutes, log_estimate])


def forecast(minutes_model, overrun_step, vectors, estimate_min, use_text=True):
    """Return parallel arrays of predicted minutes and overrun probabilities.

    Supply fitted models and use the same text setting as during training.
    Each probability refers to actual time strictly exceeding the estimate.
    The two models have separate targets, so a duration above the estimate
    can still correspond to an overrun probability below 50%.
    """
    log_minutes = minutes_model.predict(minutes_inputs(vectors, estimate_min, use_text))
    # The training labels are 0 and 1. The second column is P(overrun = 1).
    chance = overrun_step.predict_proba(overrun_inputs(log_minutes, estimate_min))[:, 1]
    return np.exp(log_minutes), chance
