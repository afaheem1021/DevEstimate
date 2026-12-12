# DevEstimate

DevEstimate is a single-user Flask app that predicts **active work time** and the **probability of exceeding an estimate** for a software task. An overrun means actual minutes strictly exceed estimated minutes. A tie counts as finishing on time.

The project asks whether a task description improves predictions beyond the developer's estimate alone. On two tests using real tasks, adding the description yielded slightly better probability scores. The developers' own time estimates had smaller median errors. See the [evaluation](#evaluation) for the comparison and its limits.

## Code guide

| Follow the project | Where to look |
| --- | --- |
| Trace a submitted task | [app.py](app.py) routes the form through `predict()`, saves the forecast in `save_prediction()` and records the outcome in `finish()`. |
| Prepare training inputs | [get_sip.py](devestimate/get_sip.py) builds the task table. [embeddings.py](devestimate/embeddings.py) encodes descriptions in the same row order. |
| Train and evaluate | [train.py](devestimate/train.py) fits the models, compares methods and saves the final fit. [model.py](devestimate/model.py) defines the features and prediction steps shared with the app. |
| Follow a saved prediction | [storage.py](devestimate/storage.py) manages SQLite history. [personal.py](devestimate/personal.py) adjusts future durations using similar completed tasks. |
| Inspect OpenAI requests | [llm.py](devestimate/llm.py) defines the software task check, optional comparison and response validation. |
| Review the interface | [Jinja templates](templates/) render the forms, results and history. [CSS and JavaScript](static/) handle layout, input shortcuts and pending requests. |

## Run the app

The [trained model](models/text_model.joblib) is included. From the project root, use Python 3.13 and the [pinned dependencies](requirements.txt). The commands below use macOS Terminal. The first prediction or app launch downloads the MiniLM text encoder unless it is already cached.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Try the trained model without an API key

This example calls the general model directly, skips the web form's task check and saves no history.

```sh
python - <<'PY'
from app import general_forecast

_, minutes, risk, _ = general_forecast("Fix a typo in the HTML header", 30)
print(f"Predicted work time {minutes:.1f} min. Chance of exceeding 30 min {risk:.1%}.")
PY
```

With the included model, this example returned **30.8 minutes** and a **19.4% chance of going over 30 minutes**. The two outputs answer different questions. The regression predicts time on a log scale, while a separate classifier estimates how often tasks exceed the estimate. A predicted duration just above the estimate can therefore accompany a probability below 50%.

### Start the web app

The web form requires an OpenAI API key for the software task check. In zsh, set the key for the current session without putting its value in the command history.

```zsh
read -rs 'OPENAI_API_KEY?OpenAI API key: '
echo
export OPENAI_API_KEY
python app.py --open
```

Open [DevEstimate](http://127.0.0.1:8501/) if the browser does not open automatically. Stop the server with Control-C. For later launches, activate the environment and run `python app.py --open`. The app also supports a macOS Keychain item named `TaskForecast.OpenAI`. Set `OPENAI_MODEL` to override the model in [llm.py](devestimate/llm.py).

### What leaves the device

- **Get prediction** sends the description to OpenAI to check that it describes software work. The local model then uses your description and estimate to predict time and risk.
- **Get OpenAI result** requests an optional comparison. OpenAI receives the description and up to 20 non-practice tasks with estimates and actual times, completed before the current task was saved. The app saves OpenAI’s time prediction before sending your current estimate for the risk calculation. A risk retry reuses the saved time.
- **History** stores tasks and predictions in `data/tasks.sqlite3`. Opening an existing result reads the saved values. The local model's predictions stay on the device.

API requests can incur charges. Keep credentials and the task database private. Share the files tracked by Git, since a folder archive can include ignored files.

## How the model works

1. **Duration prediction** starts with 384 numbers that MiniLM extracts from the description. Ridge regression takes these features and the natural log of the estimate, standardized during training, and predicts log actual minutes. Exponentiating converts the prediction back to minutes.
2. **Overrun risk** comes from logistic regression using `log(estimate / predicted_minutes)` and `log(estimate)`. To train the classifier, the code predicts each real task's duration using a fit that excluded its assignee. This lets the classifier learn from errors on unseen work.
3. **Personalization** starts when you record actual minutes and select **Retrain on my tasks**. Future forecasts can use completed, non-practice tasks from the same model version. Tasks with cosine similarity of at least 0.5 contribute a weighted correction based on their past timing errors. This changes only the new duration. Saved results and risk probabilities stay fixed.

The final duration model trains on 8,175 tasks from Software in Partnership (SiP) and 500 synthetic tasks. Only real tasks supply the classifier's labels and evaluation outcomes. The [data guide](data/README.md) explains each field, how the examples were generated and how the data was split.

## Evaluation

The five-fold test holds out entire assignees. The chronological test predicts later tasks using only earlier outcomes available at the cutoff. Both compare the general model with an estimate-only baseline that uses logistic regression for risk and the developer's original estimate for duration.

**Brier score** measures mean squared error between a probability and the observed 0 or 1 outcome. **ROC AUC** measures how well the model ranks overruns above tasks that finished within estimate. **Median absolute error** measures the typical size of a miss in minutes, regardless of direction.

| Test | Method | Brier score ↓ | ROC AUC ↑ | Median absolute error in minutes ↓ |
| --- | --- | ---: | ---: | ---: |
| Held-out assignees | Estimate only | 0.2088 | 0.5697 | 30.0 |
| Held-out assignees | Description and estimate | 0.2075 | 0.5783 | 42.8 |
| Chronological split | Estimate only | 0.2147 | 0.5589 | 30.0 |
| Chronological split | Description and estimate | 0.2127 | 0.5813 | 44.8 |

### How the app chooses a risk model

To use text for risk, the model must beat two controls on Brier score in each test. The controls are the estimate-only baseline and the same two-step model trained without descriptions. The included model passed. If either test fails during training, the app falls back to estimate-only risk and keeps the description-based duration.

### What the results support

- Both [95% intervals for the Brier improvement](results/text_model/gain.csv) include zero. The calculation resamples whole [assignees](results/text_model/gain_by_assignee.csv) 1,000 times to keep each person's tasks together. The small observed gains may not generalize.
- The [calibration table](results/text_model/calibration.csv) shows overprediction in the highest-risk group. Mean predicted risk was 46.5% and 37.7% of tasks ran over.
- Compared with the [SiP-only model](results/text_model/scores.csv), adding synthetic examples slightly reduced median timing error and slightly increased Brier score on both splits. Only three [short tasks](results/text_model/under_15_minutes.csv) appeared in the chronological test.
- These tests measure the general model. Personalization and OpenAI comparison accuracy remain unmeasured.

## Tests and training

Run the tests from the project root with the environment active. They use temporary task databases and simulated OpenAI responses. The app tests use the real MiniLM encoder. The check for cached SiP vectors skips until the first two training commands have run.

```sh
python -m unittest discover -v
```

- [App tests](tests/test_app.py) cover form validation, duplicate submissions, history, personalization and deletion.
- [OpenAI tests](tests/test_llm.py) check which fields leave the app, response validation and retries.
- [Pipeline tests](tests/test_pipeline.py) check feature calculations, synthetic training boundaries and consistency between the included model and its reported metrics.

To reproduce training, run the following in order. The first command downloads missing source files. The last command replaces the trained model and writes evaluation tables to `results/text_model/`.

```sh
python -m devestimate.get_sip
python -m devestimate.embeddings
python -m devestimate.train
```

For a separate run using only SiP, use `python -m devestimate.train --sip-only`. It writes to `results/sip_only_reference/` and leaves the app’s model unchanged.
