# Elliott Wave Scorer

This repository contains a Jupyter notebook (`main.ipynb`) that builds an end-to-end pipeline for generating features from Elliott-wave-style data, experimenting with XGBoost models (including Optuna tuning), and pushing a training job + deployment to AWS SageMaker.

This README explains the repository layout, local setup, how to run the notebook, and how the SageMaker flow is implemented in the notebook.

## Repository layout

- `main.ipynb` — primary analysis and workflow notebook. It contains the full pipeline: data download, Spark data processing, feature engineering, sampling, model tuning (Optuna), local model sanity checks, packaging `train.py` and requirements for SageMaker, uploading artifacts to S3, and launching a SageMaker training job + endpoint.
- `data/` — directory where datasets are downloaded (the notebook writes or downloads data here).
- `train.py` — written dynamically by the notebook (cell uses `%%writefile train.py`). This is the script used for SageMaker training jobs.

(Note: `train.py` is created by the notebook; check the corresponding cell that uses `%%writefile train.py`.)

## What the model does

The notebook trains and evaluates a binary classifier that scores how well an observed Elliott-wave pattern matches expected (valid) Elliott-wave structure. At a high level:

- Inputs: precomputed numerical features derived from wave geometry and ratios (e.g., geo_0..geo_4), distances to Fibonacci levels, nearest Fibonacci level indices, one-hot encodings for wave `rule` types, and engineered ratios such as `W3_vs_W5`.
- Output: a probability score (0.0–1.0) that represents the model's confidence the input represents a valid Elliott wave. The notebook also writes a hard label prediction column when needed.
- Model type: XGBoost (gradient-boosted trees) trained with scikit-learn API (`xgboost.XGBClassifier`). The notebook supports hyperparameter tuning via Optuna and cross-validation for robust selection.
- Evaluation: the pipeline reports AUC (ROC) on a hold-out split as the primary validation metric and prints classification reports for additional diagnostics.

Design notes and intended use:

- The model is intended as a scorer to prioritize or filter candidate Elliott-wave patterns. It is not a substitute for domain expert review. Use the probability score as a ranking signal or for thresholded alerts.
- Because training data are synthetic or labelled according to project conventions, verify generalization on any new market or symbol before deploying to production.
- The `train.py` script produced by the notebook can be used inside SageMaker training containers to reproduce the same training logic at scale.


## High-level notebook flow (important cells)

Run the notebook cells in order from top to bottom. The main sections are:

1. Imports and environment setup (first notebook cell)
   - Imports pandas, numpy, dask, pyspark and other packages.
   - Sets environment variables for PySpark and `JAVA_HOME` (macOS Homebrew path: `/opt/homebrew/opt/openjdk@17`).

2. Data download from Hugging Face Hub
   - Uses `hf_hub_download` to download `training_dataset.parquet` into `./data` (requires `HF_TOKEN` environment variable set if private).

3. Create Spark session
   - Notebook builds a local SparkSession. If using line continuations, ensure there are no trailing spaces after `\` or use parentheses instead.
   - Example recommended pattern:

```python
spark = (
    SparkSession.builder
    .appName("ElliottWaveScorer")
    .master("local[8]")
    .config("spark.driver.memory", "16g")
    .config("spark.sql.shuffle.partitions", "32")
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .config("spark.driver.maxResultSize", "4g")
    .getOrCreate()
)
```

4. Data processing & feature engineering
   - Reads the Parquet file into a Spark DataFrame, computes UDFs for Fibonacci distances and nearest levels, creates ratio features and one-hot encodings for `rule` values, then selects a feature set.

5. Train/test split and write to parquet
   - Writes `./data/train.parquet` and `./data/test.parquet` for downstream use.

6. Dask sampling & Optuna tuning
   - Loads the train parquet with Dask, samples a subset for quick hyperparameter tuning with Optuna. The tuning cell runs cross-validated `xgboost.XGBClassifier` fits.

7. Local model sanity check
   - Uses the best hyperparameters to train a local model and compute holdout AUC.

8. Prepare SageMaker artifacts
   - Notebook creates `train.py` and writes a minimal `requirements.txt`. It then packages these into `sourcedir.tar.gz` and uploads artifacts to S3.

9. SageMaker / AWS steps
   - Uploads data to S3, creates a training job (via low-level `boto3` or using `sagemaker` SDK estimator), polls job status, registers the model, creates endpoint config, and deploys an endpoint. It also contains an example of invoking the deployed endpoint.

## Prerequisites (local machine)

- macOS with Homebrew recommended.
- Python 3.9+ (the notebook environment uses a virtualenv at `.venv` in this repo in the current workspace).
- Java JDK 17 installed (PySpark requires a JDK). Example using Homebrew:

```bash
brew install openjdk@17
# then add to your shell env (zsh):
# echo 'export JAVA_HOME="$(/usr/libexec/java_home -v17)"' >> ~/.zshrc
# source ~/.zshrc
```

- Git, AWS CLI configured (if interacting with AWS). AWS credentials must be available to boto3 / SageMaker calls (via `~/.aws/credentials` or environment variables).

## Recommended local setup steps

1. Create and activate a virtual environment (example using built-in venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Upgrade pip and install core packages (you can iterate from the notebook if packages are missing):

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install pandas numpy dask pyarrow pyspark xgboost scikit-learn optuna boto3 sagemaker huggingface-hub
```

Note: If you prefer installing from a `requirements.txt`, create one with the packages you need. The notebook itself writes a minimal `requirements.txt` for the SageMaker training image (used inside the training container), but for local use you may want additional packages.

3. If running the notebook in Jupyter, make sure the kernel uses the venv's Python. In Jupyter you can register the kernel:

```bash
python -m ipykernel install --user --name=.venv --display-name "ewt"
```

Then pick the `ewt` kernel in Jupyter or VS Code.

## Notebook-specific notes and gotchas

- Installing packages from within notebook cells: use `%pip` magic (or `!{sys.executable} -m pip install ...`) to target the kernel's interpreter. Example cell replacement for the bottom-of-notebook pip lines:

```python
%pip install --upgrade pip setuptools wheel
%pip install --upgrade sagemaker boto3
```

- Java / PySpark: set `JAVA_HOME` appropriately before creating the Spark session. In the notebook the following lines set the env for macOS/Homebrew:

```python
import os, sys
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
os.environ['JAVA_HOME'] = '/opt/homebrew/opt/openjdk@17'
os.environ['PATH'] = f"/opt/homebrew/opt/openjdk@17/bin:{os.environ['PATH']}"
```

- Line continuation with backslashes: ensure there are no trailing spaces after `\` (these cause SyntaxError). Prefer parentheses for multi-line builder expressions.

- If `sagemaker` import fails in the notebook, verify which Python executable the kernel uses with `import sys; print(sys.executable)` and install into that interpreter.

## How the SageMaker flow works in the notebook

The notebook implements a complete SageMaker flow by:

1. Writing `train.py` (the training script) using a `%%writefile` cell.
2. Creating a `requirements.txt` and packaging both into `sourcedir.tar.gz`.
3. Uploading the tarball and training data to an S3 bucket `ewt-xgboost`.
4. Either using the `sagemaker` Python SDK (`SKLearn` estimator) or calling the low-level `boto3` `create_training_job` endpoint to launch training.
5. Polling training status and, once complete, registering the model via `sm.create_model` and creating an endpoint config + endpoint for real-time inference.
6. Example code for invoking the endpoint via `boto3` `sagemaker-runtime` is included (constructs CSV payloads from `X_test`).

### Important AWS notes

- The notebook uses `role_arn = "arn:aws:iam::152332767046:role/SageMakerExecutionRole"`. Make sure you replace this ARN with an IAM role in your account that has the necessary SageMaker and S3 permissions.
- Ensure the S3 bucket name `ewt-xgboost` exists (or change the variable to your bucket).

## Troubleshooting

- ModuleNotFoundError when importing `sagemaker` from the notebook:
  - Install `sagemaker` into the kernel's Python using `%pip install sagemaker` in a notebook cell or run the venv python with `-m pip install sagemaker` from terminal.

- Java gateway errors with PySpark (e.g., Java gateway process exited):
  - Ensure `JAVA_HOME` points to a valid JDK (JDK 17 recommended) and that the JDK's `bin` directory is on `PATH`.

- Build wheel errors for packages like `cryptography`:
  - Upgrade pip/wheel and make sure OS-level dependencies are available. On macOS `brew install openssl` and set `LDFLAGS`/`CPPFLAGS` accordingly before pip installing.

- SageMaker training fails with permission or resource errors:
  - Check the IAM role permissions, S3 URI accessibility, and limits for the chosen instance types. Inspect `describe_training_job` response for `FailureReason`.

## Quick verification steps (after setup)

1. Start notebook, make sure kernel uses your venv Python:

```python
import sys
print(sys.executable)
```

2. Install `sagemaker` into the kernel if not present:

```python
%pip install -U sagemaker boto3
```

3. Run the import and simple instantiation cell (the one that does `import sagemaker` and defines `role_arn`, `bucket`, `job_name`) to confirm imports succeed.

4. Run the data-download and Spark cells, then the processing cells. If any cell fails, inspect the traceback and fix missing packages or environment settings.

## Where to edit if you customize

- `role_arn`, `bucket`, and `job_name` are defined in the notebook before launching SageMaker steps. Replace these with your account-specific values.
- The training hyperparameters and instance types are defined either in the `SKLearn` estimator cell or the `create_training_job` call; edit there to tune resource usage.

## Next steps and suggestions

- Add a repository-level `requirements.txt` with pinned versions you use locally, so reproducing the environment is straightforward.
- Consider splitting the notebook into smaller scripts for production (e.g., a dedicated data-prep script, a training script, and a deployment script).
- Add unit tests for `train.py` (small runnable tests using a tiny CSV sample) to verify training logic before launching large SageMaker jobs.

---

If you want, I can:

- Add a `requirements.txt` with versions matching the notebook and a `make` or small shell script to create the venv and install packages.
- Edit `main.ipynb` to replace raw `pip` commands with `%pip` cells and to fix any backslash continuation issues.

Tell me which follow-up you'd like and I will implement it.
