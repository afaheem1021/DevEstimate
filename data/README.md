# Training data

## SiP

[SiP Task Effort Estimation](https://github.com/Derek-Jones/SiP_dataset), 2019, Dr Stephen Cullum / Software in Partnership Limited. Licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). See the [dataset notice](https://github.com/Derek-Jones/SiP_dataset/blob/master/LICENSE.md) and [Jones and Cullum’s analysis](https://arxiv.org/abs/1901.01621).

[Data preparation](../devestimate/get_sip.py) joins the two source tables by task number and counts each task once, including shared work. It keeps finished tasks with dates, descriptions and positive estimated and actual hours, then converts hours to minutes. An overrun means actual minutes strictly exceeded estimated minutes.

The resulting 8,175 tasks span 21 assignees and 18 projects. Estimates date from February 2004 to December 2014. There were 2,439 overruns and 3,062 exact ties. The median estimate was 120 minutes. These historical records provide limited evidence for very short tasks.

## Field guide

| Columns | Meaning and use |
| --- | --- |
| `task_id` | Identifies the task. The embedding cache uses this ID and the description to verify row order. |
| `description` | Task summary encoded by MiniLM. Each row produces 384 features. |
| `estimate_min` | Positive estimate in minutes, available when making a forecast. |
| `actual_min` | Recorded effort in minutes for SiP or simulated effort for synthetic tasks. The duration model learns its natural logarithm. |
| `overrun` | 1 when actual effort exceeds the estimate, otherwise 0. Only SiP labels train the classifier. |
| `person_id`, `project_id` | Assignee and project identifiers. The assignee determines the validation groups and bootstrap samples. Both IDs stay out of the prediction features. |
| `start_time`, `known_time` | Dates when the estimate was made and the outcome became available. They determine eligibility for the chronological split. |
| `category`, `subcategory`, `solo` | Descriptive metadata. For SiP, `solo = 1` means the sole recorded developer was also the assignee. The models include shared work. |
| `source`, `split`, `generator_batch` | Synthetic-only fields documenting provenance, permitted use and the batch that produced each task. |

The [training commands](../README.md#tests-and-training) download the source tables into `data/raw/SiP/` and write the cleaned table to `data/sip_tasks.csv`. The [encoder](../devestimate/embeddings.py) saves the vectors in `data/sip_embeddings.npy` and a fingerprint of the encoder name, ordered IDs and descriptions in `data/sip_embeddings.txt`. These files stay local. Rebuild the vectors after changing descriptions or row order.

## Synthetic examples

[synthetic_tasks.csv](synthetic_tasks.csv) contains 500 AI-generated software tickets with **simulated estimates and actual times**. The generation brief assumed one developer working in a familiar repository. Three batches covered frontend work (168 tasks), services and data (166), and tooling, testing, mobile and documentation (166). The examples target short tasks. Estimates range from 1 to 90 minutes and simulated actual times from 1 to 157 minutes.

Each row has a unique `SYN-` identifier, a generator batch, source `llm_synthetic` and split `train_only`. Assignee, project and date fields are blank. Training checks IDs, descriptions, positive times and overrun labels, and rejects exact description matches with SiP after trimming whitespace and ignoring case.

Only the duration regression uses synthetic examples, including the control without descriptions. Regularization selection, classifier outcomes and evaluation use real SiP tasks. The [scores](../results/text_model/scores.csv) include a SiP-only comparison on the same folds.

## Evaluation splits

- The **held-out assignee test** assigns each person to one of five test folds. The scores pool all 8,175 predictions, one per task. A contributor to shared work may still appear in training under a different assignee.
- The **chronological split** uses June 9, 2010, the 80th percentile of estimate dates, as the cutoff. Training uses 6,521 tasks estimated and completed before that date. Testing uses 1,639 tasks estimated on or after it. Fifteen earlier estimates were excluded because their outcomes were unavailable before the cutoff.
- The **short-task subset** uses estimates below 15 minutes, a condition known before starting work. Only 48 held-out tasks and three chronological test tasks met that condition, so the [short-task errors](../results/text_model/under_15_minutes.csv) have limited support.
