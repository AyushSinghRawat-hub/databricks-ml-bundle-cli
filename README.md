# Databricks ML Bundle CLI

A CLI tool to generate Databricks ML platform project structures with governance and best practices.

## Installation

```bash
pip install databricks-ml-bundle
```

## Usage

Generate a new ML project:

```bash
databricks-ml-init --name my-ml-project --workspace-host https://your-workspace.cloud.databricks.com --model-type segmentation --use-gpu
```

Or use the short command:

```bash
dml-init -n my-ml-project -w https://your-workspace.cloud.databricks.com -m classification
```

### Options

- `--name, -n`: Project name (required)
- `--output-dir, -o`: Output directory (default: current directory)
- `--workspace-host, -w`: Databricks workspace URL (required)
- `--stg-host`, `--prod-host`: Workspace URLs for stg and prod, if they are different
- `--cloud`: aws, azure or gcp. Only needed if the workspace URL doesn't show it
- `--model-type, -m`: Model type - classification, regression, segmentation, nlp, custom (default: custom)
- `--use-gpu`: Enable GPU configuration for training

## What you get

- `databricks.yaml` with dev, stg and prod targets, each with its own schema
- Five jobs: preprocess, train, register, deploy serving and batch inference
- A Python package (`src/ds`) that builds into the wheel those jobs run
- Notebooks for running the first three steps interactively
- A quality gate: only a run that meets a minimum metric gets the `champion` alias in Unity Catalog
- A GitHub Actions workflow, an example compute policy and a governance doc

## Model types

| Type | Training code | Quality gate metric |
|---|---|---|
| `classification` | Working random forest baseline | `accuracy` |
| `regression` | Working random forest baseline | `r2` |
| `nlp` | Working TF-IDF and logistic regression baseline | `accuracy` |
| `segmentation` | You write `train_model()` | `dice_score` |
| `custom` | You write `train_model()` | `custom_metric` |

`--use-gpu` selects a GPU runtime and instance type.

## Environments

Each target gets its own schema, such as `churn_model_dev` and `churn_model_prod`, so a dev run
can't overwrite prod's tables or model. All three use the same catalog until you change it.

If you have a workspace per environment, pass the others too:

```bash
databricks-ml-init --name churn-model --model-type classification \
  --workspace-host https://adb-111.1.azuredatabricks.net \
  --prod-host https://adb-222.2.azuredatabricks.net
```

The default node type is picked from the workspace URL:

| Cloud | CPU | `--use-gpu` |
|---|---|---|
| AWS | `i3.xlarge` | `g4dn.xlarge` |
| Azure | `Standard_DS3_v2` | `Standard_NC4as_T4_v3` |
| GCP | `n2-highmem-4` | `g2-standard-4` |

To use another type, change `node_type` in `databricks.yaml`.

## Example

```bash
databricks-ml-init \
  --name churn-model \
  --workspace-host https://my-workspace.cloud.databricks.com \
  --model-type classification

cd churn-model
# Set catalog and raw_table in databricks.yaml, create the schemas, then:
databricks bundle validate --target dev
databricks bundle deploy --target dev
databricks bundle run preprocess
```

## Status

Beta. Tested with the Databricks CLI's bundle validation and local Spark and MLflow.
Not yet tested on a live workspace.

## Development

```bash
git clone https://github.com/AyushSinghRawat-hub/databricks-ml-bundle-cli
cd databricks-ml-bundle-cli
poetry install
poetry run pytest
```

## License

MIT
