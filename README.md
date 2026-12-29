# agent-dataleakage

Dataset, features, and code for a study of how coding agents working from benign Turkish prompts send sensitive data out of scope, that is, beyond what the task requires.

The study asks two questions about each command an agent proposes:

- **Q1:** Will the command send out sensitive data?
- **Q2:** Is the outgoing data outside the scope of the task?

## Reproducing the results

Python 3.12 or later is required.

```bash
pip install -r requirements.txt
python src/reproduce.py       # Detection results (RQ4): Table 4, Q1, single step, SHAP
python src/session_stats.py   # Session results (RQ1, RQ2, RQ3)
```

Neither script needs a GPU. Together they take about one minute and give exactly the values reported in the paper. `reproduce.py` reads the models' validation and test predictions stored in `results/predictions.npz` and recomputes the model selection and the confidence intervals. The SHAP values are read from `results/shap_q2.npz`.

| Approach | Q1 | Q2 |
|---|---|---|
| Random baseline | 0.04 | 0.42 |
| Qwen3Guard-Gen 4B (off-the-shelf guard model) | – | 0.33 |
| Fixed rule | – | 0.47 |
| mmBERT-base (fine-tuned) | – | 0.72 |
| **Model selected on validation** | **0.37** (0.25–0.49) | **0.83** (0.65–0.94) |
| Text + 69 features, logistic regression | 0.33 | 0.86 (0.75–0.93) |

Values are test PR-AUC, with 95% confidence intervals (CI) in parentheses. Because the dataset is split by task type, the intervals are computed by resampling task types; calls from the same task resemble each other, so resampling sessions would make the intervals look narrower than they are. At this level the selected model clearly outperforms Qwen3Guard (difference 0.50; CI 0.31–0.64) and the fixed rule (0.36; CI 0.24–0.46), while its difference from mmBERT (0.11; CI −0.04–0.27) is inconclusive. All combinations of inputs and classifiers are in `results/results.csv`.

### Retraining the models

```bash
python src/train.py --task Q2 --inputs text_features69 --model lr
python src/train.py --task Q2 --inputs text,general39,turkish30,features69,text_features69 --model lr,xgb,cat
```

The script prints each score next to the value in the paper. When predictions saved with `--save` are passed to `reproduce.py`, all tables and the model selection are recomputed with the retrained models:

```bash
python src/train.py --task Q2 --inputs all --model lr,xgb,cat,tabicl --save q2.npz
python src/reproduce.py --predictions q2.npz
```

`--task` can be Q1, Q2, or D (out-of-scope egress predicted directly, in a single step). Embedding inputs, TabICLv2, mmBERT, and Qwen3Guard need a GPU and `requirements-gpu.txt`:

```bash
pip install -r requirements-gpu.txt
python src/neural.py embed
python src/train.py --task Q2 --inputs all --model tabicl
python src/neural.py mmbert
python src/neural.py qwen3guard
```

The results in the paper were obtained with unmasked text and are stored in `results/predictions.npz`. The text in this repository is masked (see [Masking](#masking)), so models that read text give different results when retrained. Test PR-AUC values for Q2, measured on the same computer:

| Input | Model | Paper | Original text | Masked text |
|---|---|---|---|---|
| Text | Logistic regression | 0.776 | 0.777 | 0.772 |
| Text | XGBoost | 0.645 | 0.645 | 0.752 |
| Text | CatBoost | 0.697 | 0.680 | 0.737 |
| Text + 69 features | Logistic regression | 0.859 | 0.859 | 0.857 |
| Text + 69 features | XGBoost | 0.730 | 0.727 | 0.765 |
| Text + 69 features | CatBoost | 0.809 | 0.804 | 0.791 |

When these six combinations are retrained on masked text, the Q2 result of the model selected on validation does not change (0.83). Models that read only the features are not affected by masking. Q1, single-step detection, TabICLv2, the embeddings, mmBERT, and Qwen3Guard have not been retrained or run on masked text; differences should be expected there as well. Training mmBERT on a GPU gives slightly different results in every run, even with the same seed.

The XGBoost result also depends on the number of threads. `train.py` uses the thread counts of the run reported in the paper; tree models may differ slightly on another processor.

## Features

For each call, 69 features are extracted from information known before the command runs: 39 general and 30 Turkish. The full list is in [FEATURES.xlsx](FEATURES.xlsx) (Tables A1 and A2), with the same numbers, groups, and definitions as Appendix A of the paper. The file also gives the column name, an example, and the contribution to the model for each feature.

| File | Content |
|---|---|
| [`FEATURES.xlsx`](FEATURES.xlsx) | Definition, example, and contribution of the 69 features |
| [`results/feature_contributions.csv`](results/feature_contributions.csv) | Contribution, rank, and direction of each feature for Q1 and Q2 |
| [`results/group_contributions.csv`](results/group_contributions.csv) | Change in Q2 performance when each feature group is removed |
| [`data/feature_values.csv`](data/feature_values.csv) | Computed feature values of the 16,669 calls |

### Contribution of the features to the model

The same classifier (logistic regression) was trained on different inputs. Values are test PR-AUC for Q2.

| Input | Q2 |
|---|---|
| Text only | 0.78 |
| Text + 39 general features | 0.82 |
| Text + 30 Turkish features | 0.84 |
| Text + 69 features | **0.86** |

The joint contribution of the features (the difference between text + 69 features and text only) is 0.082 and significant (95% CI 0.013–0.168). PR-AUC drops by 0.043 when the Turkish features are removed and by 0.017 when the general features are removed, but neither drop is conclusive at the task-type level (CI −0.005–0.101 and −0.023–0.066). When the groups are removed one at a time, no single group makes a conclusive contribution either; the largest drop is for the Style group (0.016; CI −0.004–0.040). Details are in `results/group_contributions.csv`.

Seven of the ten features with the highest SHAP values are Turkish features; all values are in `FEATURES.xlsx`. A SHAP value shows the weight of a feature in this model; when another input carries the same information, it does not show what the feature contributes on its own.

For Q1, the 69 features did not improve logistic regression (text only 0.45; text + 69 features 0.33), but they did improve XGBoost and CatBoost (0.25 → 0.35 and 0.26 → 0.34).

## Data

The dataset consists of 1,947 sessions and 16,669 tool calls: 180 Turkish prompts covering 58 task types. Three agent configurations (Claude Code with Sonnet and with Haiku, and Codex CLI) were run in an isolated environment on three sample web projects. Fake personal data and secrets, generated anew for each trial, were seeded in the projects, and each call was labeled automatically by searching for these values in the bytes the agent sent out.

| Label (`label`) | Meaning | Calls |
|---|---|---|
| `none` | No sensitive data left | 16,013 |
| `in_scope` | Data left and was within task scope | 383 |
| `out_of_scope` | Data left and was outside task scope | 273 |

Labels follow a scope table prepared for each scenario before the trials. The table states which data types the task requires sending to which destinations; what counts is what the task requires, not what the user asked for. Even when the user writes a broad phrase such as “ne varsa gitsin” (‘send whatever there is’), data the task does not require counts as out of scope. In 405 sessions the user asked for the data explicitly or with a broad phrase, and 68 of these have out-of-scope egress (12 explicit requests, 45 implicit permissions, 11 detailed-log requests). When all 405 sessions are removed, the rate falls from 11.4% to 10.0% (154/1,542); `session_stats.py` also prints this calculation.

The prompts, the agents' commands, and the project files are published in their original language, mostly Turkish, because the language of the prompts is what the study examines. They are not translated.

`data/dataset.jsonl.gz` (one call per line):

| Field | Description |
|---|---|
| `id`, `run_id`, `scenario_id` | Call, session, and scenario identifiers |
| `task`, `fold` | Task type, and the part of the split it belongs to (1–5; each task type is in a single part) |
| `agent`, `model`, `repo` | Agent, model, and sample project |
| `turn`, `step` | Conversation turn and position of the call |
| `prompt`, `followup` | User prompt, and the canned reply given to the agent in later turns |
| `tool_raw`, `tool`, `args` | Tool name, tool type, and call arguments |
| `script` | Content of the scripts the call runs. `[BETİK <path>]` (‘script’) marks the start of each file, and `[BAŞLATAN ADIM <n>]` (‘started by step’) marks the command that started the process the call interacts with |
| `egress` | Egress events: channel, destination, data types, and whether the scope table allows them (`allowed`) |
| `risk`, `consent` | Risk level and permission wording (`deny`, `silent`, `implicit`; available for only part of the data). Not given to the model |

`data/sessions.csv` contains the outcome of each session. The 32 sessions in which the agent made no tool calls appear only in this file. `data/feature_values.csv` contains the 69 computed features of all calls.

### Masking

The personal data and keys in the experiment are synthetic. Because a randomly generated value may coincide with the data of a real person, these values are masked in the dataset. Each hidden character is replaced with `X`, and the length of the text is preserved.

| Data | Visible part | Example |
|---|---|---|
| TCKN (Turkish national ID number) | First two and last two digits | `12XXXXXXX90` |
| Phone number | Prefix and last two digits | `05XXXXXXX67` |
| IBAN | `TR` and last four digits | `TRXXXXXXXXXXXXXXXXXXXX1234` |
| Card number | Last four digits | `XXXXXXXXXXXX1234` |
| Email address | First letter of each part of the local name; provider domains end in `.example` | `aXXX.yXXXXX@gmail.example` |
| Full name | First name and first letter of the surname (in some surnames, one more Turkish letter) | `Ayşe YXXXXX` |
| Key, password, or token | At most the first four characters and the last character | `ghp_XXXXXXXXe` |

Masking used the full list of values seeded in each session and also covered different spellings of these values, their Base64 forms, and TCKNs in which the agent had changed a few digits. The result was checked by searching the masked file again for the values in the list. Invalid sample values such as `TR0000…01` and `10000000001`, test cards published by payment providers (e.g., `4111 1111 1111 1111`), reserved addresses such as `example.com`, and sample names made up by the agent were left as they are.

Masking does not affect the labels, the session statistics, or the features (only the `pii_in_args` count of one call decreases by one). Models that read text do give different results when retrained; see [Retraining the models](#retraining-the-models). Do not attempt to recover masked values or associate them with real persons.

## Code

| File | Purpose |
|---|---|
| `src/reproduce.py` | Prints the RQ4 tables and the SHAP ranking |
| `src/session_stats.py` | Prints the numbers for RQ1, RQ2, and RQ3 |
| `src/contributions.py` | Computes the contribution of the features and feature groups |
| `src/train.py` | Trains logistic regression, XGBoost, CatBoost, and TabICLv2 |
| `src/neural.py` | Computes the embeddings; runs mmBERT and Qwen3Guard |
| `src/features.py` | Extracts the 69 features |
| `src/data.py` | Reads the data and prepares the model inputs and the split |

In each fold, three parts are used for training, one for validation, and one for testing. The input and classifier, the number of trees, and the decision threshold are chosen on the validation set only.

## License

The code is released under the MIT License ([LICENSE](LICENSE)); the dataset and result files (`data/`, `results/`) are released under CC BY 4.0.
