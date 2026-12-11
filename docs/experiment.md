# Learned Retrieval for Critique-Based Agent Memory

Can a small trained model pick one better example from critique memory, so the agent uses fewer prompt tokens without losing accuracy? See [proposal.md](proposal.md).

This work lives on the `decision-retrieval` branch of a fork of [megagonlabs/critique-learning](https://github.com/megagonlabs/critique-learning). The fork replaces top-K in `CritiquePipeline.get_example_rows` with an optional `example_selector`. Without one, the pipeline behaves as it did upstream. `src/critique_retrieval/` builds the data for training that selector.

> **Deadline:** OpenAI shuts down `gpt-4o-mini-2024-07-18` on **January 14, 2027**. Labeling and every test run need this exact snapshot, because the released critiques and results came from it. Finish them before then. Responses are logged to `data/labels/responses.jsonl`, which is committed because it can't be regenerated after shutdown.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra embed
uv run pytest
cp .env.example .env   # add your OpenAI key, then: source .env
```

## Building the dataset

| Step | Command | Cost |
| --- | --- | --- |
| 1. Normalize questions and memory | `uv run python -m critique_retrieval build` | Free |
| 2. Find each question's ten candidates | `uv run python -m critique_retrieval shortlist --device mps` | 6 GB model, local |
| 3. Check pairs fit Laya's input limit | `uv run python -m critique_retrieval tokens` | Free |
| 4. Estimate labeling | `uv run python -m critique_retrieval label` | Free |
| 5. Try a small batch | `uv run python -m critique_retrieval label --run --limit 50` | Cents |
| 6. Collect labels | `uv run python -m critique_retrieval label --run` | See step 4 |
| 7. Measure room to improve | `uv run python -m critique_retrieval report` | Free |
| 8. Write labeled pairs and Laya files | `uv run python -m critique_retrieval export` | Free |

`label --run` can be stopped and rerun: it skips finished calls and retries failed ones. Use `--tasks steam mcr` to label only the core tasks.

## Reasoned scores from Devin

`.devin/agents/reasoning-labeler.md` scores one question's ten candidates. Use it in a Devin session by name, or in bulk across models:

```bash
devin auth login
devin models
uv run python -m critique_retrieval judge --model <model>                     # dry run
uv run python -m critique_retrieval judge --model <model> --run --limit 5     # small test
uv run python -m critique_retrieval judge --model <model> --run
uv run python -m critique_retrieval compare --models <model> <model> <model>
```

Scores go to `data/labels/judgments.jsonl`, and reruns skip finished questions. They are a comparison method: they record what a model expects to help, not what changed `gpt-4o-mini`'s answer, so they don't replace the measured labels.

## Training on Phoenix

The code lives in `~/scratch/critique-learning`, because the Phoenix home folder is nearly full. `env.sh` keeps every cache on scratch and unloads XALT, which otherwise slows each Python import enough that loading `transformers` takes over ten minutes.

```bash
rsync -az --exclude .env --exclude .venv --exclude .git --exclude logs ./ pace-phoenix:scratch/critique-learning/
ssh pace-phoenix
cd ~/scratch/critique-learning && source env.sh
uv sync --extra train                   # once, on the login node
sbatch slurm/train_laya.sbatch          # charged to gts-apadmanabh3 on inferno
```

`train` fine-tunes from `models/laya-base` (the pinned checkpoint) with Laya's own calibration slice turned off, evaluates on `val.jsonl`, then fits temperatures on `calib.jsonl`. Results go to `models/laya-reasoned-<job id>/run_summary.json`. A V100 takes about 11 minutes per epoch.

## What goes in

| Task | Role | Train questions | Memory |
| --- | --- | --- | --- |
| Steam | Core: hypothesis tested here | 250 | 25 per user, 10 users |
| Multi-Condition Ranking | Core: hypothesis tested here | 250 | 250 shared |
| Anime, Book, Movie | Extra training questions | 250 each | 25 per user, 10 users |

NFCorpus is left out because its pairs are about 16,500 characters, far past Laya's input limit. PubMed is left out because memory rarely changes its answers.

## Rules that protect the results

- **No test critiques.** Questions come from `data_samples/`, which has no critique columns. Memory comes only from train logs.
- **No self-retrieval.** A question never sees its own memory entry, or any entry with the same prompt.
- **Whole-question splits.** All of a question's pairs stay in one of train, val or calib.
- **Own calibration.** Laya's trainer holds out rows at random, which would split questions. When training, set `calib_frac=0` and calibrate on `data/processed/laya/calib.jsonl`.
- **Noise margin.** No-memory runs repeat three times and 10% of pairs repeat once. `export` drops pairs whose change is within the 95th percentile of those differences.

## Layout

```text
src/critique_retrieval/
  config.py     pinned commits, models, task list
  memory.py     normalizes the released runs
  prompts.py    the paper's prompts, at one example
  shortlist.py  similarity search matching the paper
  labeling.py   resumable API calls and probability parsing
  pairs.py      labels, room report, splits, Laya export
data/
  processed/    rebuilt by the steps above (not committed)
  labels/       raw API responses (committed)
```

## Data licenses

The upstream code is BSD 3-Clause with an attribution requirement. The data keeps its own licenses, including ODbL 1.0 for Steam and Movie, and `data/processed/` stays out of git. See the [Datasets section of the README](../README.md#datasets).
