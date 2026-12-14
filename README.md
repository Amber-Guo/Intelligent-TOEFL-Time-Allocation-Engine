# TOEFL Study Time Optimization System (toefl-time-strategy)

> A TOEFL preparation time allocation engine built on AWS machine learning infrastructure. It trains a base model (section-level learning curves) on cohort data from a large population of test takers and estimates personalized parameters from sparse individual study records. For the remaining preparation period, the engine provides an optimal allocation of study hours across Listening, Speaking, Reading, and Writing (0–30 points per section, 120 points in total), a weekly study plan, predicted score gains, and confidence intervals.

## 1. Core Approach in Three Steps

1. **Cohort-based model:** Fit hierarchical learning curves to study-hour and score-gain observations across sections and preparation stages for thousands of students. Estimate each section's asymptotic gain ceiling A_m, half-saturation hours B_m, and proficiency sensitivity γ_m, together with the distribution of latent student learning efficiency r_s ~ N(0, σ_r²).
2. **Personalized parameters:** Estimate an individual student's latent learning efficiency r̂ and posterior uncertainty from sparse study records using **partial pooling and Laplace approximation**. With fewer individual observations, the estimate shrinks more strongly toward the population mean.
3. **Water-filling optimization:** Use efficiency coefficients w_m adjusted for personalization and score saturation to allocate the total remaining study hours T across the four sections. Solve the separable concave maximization problem using the KKT water-filling solution, and return the optimal allocation, weekly plan, predicted gains, and 90% confidence intervals.

## 2. Architecture Overview

```mermaid
flowchart LR
    subgraph Inputs
        C1[Cohort study data<br/>Cohort CSV / pre-collected data] --> T[Base model training<br/>Block coordinate descent + empirical Bayes]
        C2[Sparse individual study data<br/>personal_rows] --> P[Personalization<br/>Partial pooling + Laplace approximation]
    end
    T --> P
    P --> O[Water-filling optimization<br/>KKT / bisection for λ + cap clamping]
    O --> R[Recommendation results<br/>Allocation / weekly plan / confidence intervals]
    R --> API[FastAPI /v1/*]
    API --> UI[Web demo interface: web/index.html]
```

Local workflow: `Training (POST /v1/train) → Personalization + optimization (POST /v1/recommend) → Result rendering (web page)`; AWS deployment workflow: `S3 data → SageMaker training → Lambda model loading + DynamoDB student profiles → Recommendation result persistence`. See [docs/architecture.md](docs/architecture.md) for details.

## 3. Directory Structure

```
toefl-time-strategy/
├── README.md                      # Project overview (this file)
├── pyproject.toml                 # Packaging, dependencies, and CLI entry points: toefl-train / toefl-demo / toefl-serve
├── requirements.txt               # Core runtime dependencies (numpy/scipy/pandas/pydantic/fastapi/uvicorn/pytest)
├── src/
│   └── toefl_ml/                  # Core package (layers: data → models → optimize → api)
│       ├── config.py              # Global configuration: sections, field names, default limits (40 h/week, section caps, etc.)
│       ├── data/
│       │   ├── schema.py          # Data schemas, CSV I/O, validation, and individual data normalization
│       │   └── dataset.py         # Data preparation: processing pre-collected data (REFERENCE_PARAMS, cohort and individual datasets)
│       ├── models/
│       │   ├── base.py            # Base model: hierarchical learning curves, block coordinate descent, empirical Bayes
│       │   └── personalize.py     # Personalization: partial pooling, Laplace posterior approximation, posterior sampling of r
│       ├── optimize/
│       │   └── allocator.py       # Optimal allocation: water-filling (KKT), weekly plans, equal-allocation baseline comparison
│       ├── api/
│       │   ├── app.py             # FastAPI application (/v1/health, /v1/model, /v1/train, /v1/recommend) and web UI mounting
│       │   ├── schemas.py         # Pydantic request/response schemas (TrainRequest / RecommendRequest)
│       │   └── service.py         # Service orchestration: training and recommendations (shared by local API and AWS Lambda)
│       └── scripts/
│           ├── train_local.py     # Local training: prepare/load pre-collected data → train → save artifact and evaluation report
│           └── run_demo.py        # End-to-end demo: data → training → personalization → optimal allocation across scenarios
├── aws/
│   ├── lambda/
│   │   ├── recommend.py           # Lambda recommendation handler: read S3 model + DynamoDB profile → recommend → persist history
│   │   ├── train_trigger.py       # Lambda training trigger: API / S3 events / EventBridge schedule → launch SageMaker
│   │   └── requirements.txt       # Lambda dependencies (boto3 is provided by the runtime)
│   └── sagemaker/
│       ├── train.py               # SageMaker script-mode entry point (read SM_CHANNEL_TRAIN, write SM_MODEL_DIR)
│       └── requirements.txt       # Training container dependencies
├── web/
│   └── index.html                 # Single-page demo: train → enter individual data → get recommendations (calls /v1/*)
├── data/
│   └── generated/                 # Processed pre-collected demo datasets (excluded via .gitignore)
│       ├── cohort_demo.csv        # Cohort data (3,000 students by default)
│       ├── personal_demo.csv      # Demo client study records (client, six sparse observations)
│       └── reference_params.json  # Reference parameters for validating parameter recovery
├── artifacts/
│   └── model.json                 # Trained base model artifact (JSON, loadable by the API)
└── tests/                         # pytest suite (conftest fixtures and three test modules)
    ├── conftest.py
    ├── test_dataset.py            # Data preparation: schemas, score bounds, gain consistency, saturation behavior
    ├── test_model.py              # Base model fit quality, parameter recovery, personalization shrinkage
    └── test_allocator.py          # Optimizer: budget utilization, marginal gain equalization, cap clamping, weekly plans
```

## 4. Quick Start

The following commands use the project's virtual environment `.venv` (already included in the repository).

### 4.1 Installation

If system pip is unavailable, bootstrap pip using `get-pip.py`:

```bash
python3 -m venv --without-pip .venv
.venv/bin/python /tmp/get-pip.py
```

In a standard environment, install the dependencies directly:

```bash
pip install -r requirements.txt
```

Then install the project in editable mode, which also registers the three CLI entry points `toefl-train`, `toefl-demo`, and `toefl-serve`:

```bash
.venv/bin/pip install -e .
```

> Tip: If `.venv` already exists, skip environment creation and run `pip install -r requirements.txt` and `pip install -e .` directly.

### 4.2 Run Tests

```bash
.venv/bin/python -m pytest tests/
```

### 4.3 Train the Base Model

```bash
.venv/bin/python -m toefl_ml.scripts.train_local --n-students 3000
```

Process pre-collected cohort data for 3,000 students and train the base model. The model is saved to `artifacts/model.json`, and the evaluation report is saved to `artifacts/training_report.json`. An existing CSV can also be loaded:

```bash
.venv/bin/python -m toefl_ml.scripts.train_local --cohort data/generated/cohort_demo.csv
```

### 4.4 Run the End-to-End Demo

```bash
.venv/bin/python -m toefl_ml.scripts.run_demo
# Optional arguments: --n-students 5000 --weeks 4 --hours 20
```

The demo prints the following in sequence: data preparation → base model fitting (R²/RMSE and section-level A/B/γ) → personalization (r̂, σ_post, shrinkage) → optimal allocation table (current scores / allocated hours / predicted gains / marginal gains / weekly hours) → 90% confidence intervals.

### 4.5 Launch the API and Web Demo

```bash
.venv/bin/python -m toefl_ml.api.app
```

After launching the application, open **http://127.0.0.1:8000/** (FastAPI documentation is available at http://127.0.0.1:8000/docs). The web interface workflow is as follows (button labels are translated here):

1. **① Base model training:** Select pre-collected data or upload a cohort CSV, then click "Train Base Model."
2. **② Personalization and recommendations:** Enter the proficiency level (1–6), remaining weeks, weekly study hours, and current section scores. Optionally click "Load Example Data" to load the demo individual records, then click "Get Optimal Allocation."
3. **③④ Results:** View a bar chart of the optimal allocation across sections, a weekly study plan, 90% confidence intervals for predicted gains, personalized parameters (r̂ / σ_post / shrinkage), and advisory messages.

## 5. API Reference

| Endpoint | Method | Purpose | Description |
| --- | --- | --- | --- |
| `/v1/health` | GET | Health check | Returns `status`, `model_loaded`, `model_fingerprint`, and `artifact` |
| `/v1/model` | GET | Inspect the base model | Returns model parameters in JSON (section-level A/B/γ, σ_r, σ_Δ, etc.); returns 404 if the model has not been trained |
| `/v1/train` | POST | Train the base model | Request body: `TrainRequest`; supports pre-collected data, inline rows, or a local CSV; returns a training summary with status 201 (`s3_uri` is not implemented in the local API and returns 501; AWS uses the SageMaker training channel) |
| `/v1/recommend` | POST | Personalized recommendations | Request body: `RecommendRequest`; returns allocations, weekly plans, confidence intervals, and related results |

### 5.1 POST /v1/recommend — Example Request

```json
{
  "level": 4,
  "remaining_weeks": 6,
  "hours_per_week": 20,
  "max_hours_per_week": 40,
  "caps_per_week": null,
  "current_scores": {
    "listening": 27.98,
    "speaking": 18.0,
    "reading": 29.97,
    "writing": 20.33
  },
  "personal_rows": [
    {"module": "reading",   "stage": 1, "stage_weeks": 2, "hours": 14.34, "score_before": 19.0,  "score_after": 25.66},
    {"module": "listening", "stage": 1, "stage_weeks": 2, "hours": 16.49, "score_before": 18.36, "score_after": 25.45},
    {"module": "writing",   "stage": 1, "stage_weeks": 2, "hours": 9.38,  "score_before": 16.67, "score_after": 20.33},
    {"module": "reading",   "stage": 2, "stage_weeks": 2, "hours": 23.0,  "score_before": 25.66, "score_after": 29.19},
    {"module": "listening", "stage": 2, "stage_weeks": 2, "hours": 16.87, "score_before": 25.45, "score_after": 27.98},
    {"module": "reading",   "stage": 3, "stage_weeks": 3, "hours": 26.61, "score_before": 29.19, "score_after": 29.97}
  ],
  "seed": 0
}
```

### 5.2 POST /v1/recommend — Example Response

The following is the actual output obtained by invoking `recommend_service` with the model artifact bundled in the repository (`artifacts/model.json`) and the request above (the warning message is translated into English):

```json
{
  "personal_params": {
    "r_hat": 0.6091,
    "sigma_r_post": 0.02138,
    "shrinkage": 0.9963,
    "n_obs": 6,
    "level": 4.0,
    "a_effective": {
      "listening": 12.7282,
      "speaking": 9.2073,
      "reading": 12.9956,
      "writing": 11.3464
    }
  },
  "current_scores": {
    "listening": 27.98,
    "speaking": 18.0,
    "reading": 29.97,
    "writing": 20.33
  },
  "remaining_weeks": 6.0,
  "budget_hours": 120.0,
  "allocation": {
    "hours": {
      "listening": 9.11,
      "speaking": 55.43,
      "reading": 0.0,
      "writing": 55.46
    },
    "gains": {
      "listening": 0.81,
      "speaking": 7.4,
      "reading": 0.0,
      "writing": 7.53
    },
    "marginals": {
      "listening": 0.0575,
      "speaking": 0.0575,
      "reading": 0.003,
      "writing": 0.0575
    },
    "total_hours": 120.0,
    "total_gain": 15.73,
    "baseline_hours": {
      "listening": 30.0,
      "speaking": 30.0,
      "reading": 30.0,
      "writing": 30.0
    },
    "baseline_gain": 12.78,
    "improvement_vs_baseline": 2.96,
    "budget_unused": 0.0,
    "lambda_star": 0.057522
  },
  "schedule_per_week": {
    "listening": 1.52,
    "speaking": 9.24,
    "reading": 0.0,
    "writing": 9.24
  },
  "schedule_total_per_week": 20.0,
  "confidence": {
    "total_gain": {"p5": 15.24, "p50": 15.72, "p95": 16.27},
    "per_module": {
      "listening": {"p5": 0.78, "p50": 0.81, "p95": 0.84},
      "speaking": {"p5": 7.17, "p50": 7.39, "p95": 7.65},
      "reading": {"p5": 0.0, "p50": 0.0, "p95": 0.0},
      "writing": {"p5": 7.29, "p50": 7.52, "p95": 7.79}
    }
  },
  "model_fingerprint": "c524759ebb94",
  "warnings": [
    "Sections ['listening', 'reading'] are already close to full marks (≥27), leaving very little room for improvement. Allocating substantial additional study time to these sections is not recommended."
  ]
}
```

> Numerical values depend on the current model artifact (`model_fingerprint` changes after retraining). The response field structure matches the implementation of `recommend_service` in `service.py`.

## 6. AWS Deployment Overview

The `aws/` directory contains a complete one-command deployment solution:

| Path | Description |
| --- | --- |
| `aws/cloudformation/infrastructure.yaml` | CloudFormation template (22 resources: S3 data lake and model buckets, DynamoDB student and recommendation tables, IAM roles, two Lambda functions, API Gateway, and EventBridge scheduled retraining) |
| `aws/deploy/deploy.sh` | One-command deployment script: package Lambda functions (dependencies + `src/toefl_ml` service package) → upload deployment packages → `cloudformation deploy` → upload sample data → print API URL |
| `aws/lambda/recommend.py` | Recommendation handler: read S3 model + DynamoDB profile → reuse the local `recommend_service` implementation → persist results in the history table |
| `aws/lambda/train_trigger.py` | Training trigger: S3 upload events / API / EventBridge schedule → launch a SageMaker Training Job |
| `aws/sagemaker/train.py` | SageMaker script-mode training entry point (read `SM_CHANNEL_TRAIN`, write `SM_MODEL_DIR`) |
| `aws/scripts/upload_student.py` | Write student profiles (proficiency level + individual study records) to DynamoDB |
| `aws/scripts/publish_model.py` | Extract the training artifact `model.tar.gz` and publish it as `model/model.json` for the recommendation Lambda function |

**Training → deployment → invocation workflow:**

1. Deploy: Run `bash aws/deploy/deploy.sh` (AWS credentials must already be configured). The script creates or updates the stack and prints the API URL and bucket names.
2. Upload data: Upload the cohort CSV to the data lake bucket (default key: `cohort/cohort.csv`) and use `upload_student.py` to write student profiles.
3. Trigger training: An S3 event generated by uploading the cohort CSV (or the `/v1/train` API endpoint or the monthly EventBridge schedule) invokes `train_trigger`, which launches a SageMaker Training Job with the `train` input channel (one `ml.m5.large` instance, network isolation enabled).
4. Publish the model: After training, SageMaker packages `model.json` into `model.tar.gz` and uploads it to `model-output/`. Run `aws/scripts/publish_model.py --bucket <model-bucket>` to extract and publish it to `model/model.json`.
5. Invoke recommendations: The client sends `POST /v1/recommend` through API Gateway (with `student_id` in the request body). Lambda retrieves the student profile, loads the model, performs personalization and water-filling allocation, writes the results to `toefl_recommendations`, and returns the response.

## 7. Model and Algorithm Overview

**Learning curve (base model)** — for section m, student s, and preparation stage k:

$$\Delta_{s,m,k} = A_m \cdot \exp\big(r_s + \gamma_m (\text{level}_s - \text{level\_center})\big) \cdot \ln\Big(1 + \frac{h_{s,m,k}}{B_m}\Big) \cdot \Big(1 - \frac{s_{s,m,k}}{C_m}\Big) + \varepsilon$$

In short, the score gain over a single stage equals the section's asymptotic gain ceiling × individual learning efficiency × proficiency adjustment × logarithmic return on study hours × a saturation discount as the score approaches full marks, plus noise. Fitting uses **block coordinate descent** (closed-form ordinary least squares through the origin for the student step and L-BFGS-B for the section step) and **empirical Bayes** to estimate σ_r and σ_Δ.

**Personalization (partial pooling)** — posterior mode and Laplace approximation for an individual student:

$$r̂ = \arg\max_r \log P(r \mid \text{individual data}, \text{model}), \qquad \sigma_{\text{post}}^2 = \frac{1}{\sum_k \frac{(\partial \mu_k / \partial r)^2}{\sigma_\Delta^2} + \frac{1}{\sigma_r^2}}$$

With fewer individual observations, the posterior is pulled more strongly toward the population mean (shrinkage). With more observations, the estimate approaches the individual-data maximum likelihood estimate (MLE).

**Optimal allocation (water-filling optimization):**

$$\max \sum_m w_m \ln\Big(1 + \frac{t_m}{B_m}\Big) \quad \text{s.t.} \quad \sum_m t_m \le T,\ t_m \ge 0,\ t_m \le cap_m$$

Here, $w_m = A'_m(1 - s_m / C_m)$ is the efficiency coefficient adjusted for personalization and score saturation. The KKT conditions yield the water-filling solution $t_m(\lambda) = \max(0, w_m/\lambda - B_m)$. Bisection is used to find the water level λ, with iterative clamping when section caps apply.

See [docs/architecture.md](docs/architecture.md) for detailed derivations and implementation.

## 8. Testing and Demo Output

**Tests** (`.venv/bin/python -m pytest tests/`, three test modules):

| Test File | Coverage |
| --- | --- |
| `test_dataset.py` | Completeness of the pre-collected data schema; scores within [0,30]; `improvement = score_after − score_before`; increasing score gains with study hours and saturation behavior; rejection of invalid sections; sparsity of individual data |
| `test_model.py` | Successful fitting and reasonable metrics (RMSE < 1.5, R² > 0.5, σ_r ∈ (0.1, 0.8)); fitted parameters close to `REFERENCE_PARAMS` (log-scale tolerance); section difficulty ordering (Reading is easier to improve); predicted gains approaching zero near full marks; r̂=0 and posterior equal to prior without individual data; r̂ converging to the true r=0.6 with sufficient data; consistent JSON model serialization and deserialization |
| `test_allocator.py` | Full budget utilization without caps; equal marginal gains at the optimum; cap compliance with remaining hours recorded as `budget_unused`; zero-budget behavior; allocation of a small budget entirely to the best section; monotonic gains with budget; outperformance of the equal-allocation baseline; weekly scheduling and compression logic; deterministic results |

**Demo output** (`run_demo`) prints four stages in sequence:

1. `[1/4] Data`: Number of cohort students and data rows, number of individual records, and number of sections covered.
2. `[2/4] Base Model`: R², RMSE, σ_r, and section-level A (asymptotic ceiling), B (half-saturation hours), and γ (proficiency sensitivity).
3. `[3/4] Personalization`: Individual r̂, posterior standard deviation σ_post, shrinkage, number of observations, and the learning efficiency multiplier relative to the population mean of 0 (exp(r̂)).
4. `[4/4] Optimal Allocation`: Current scores / allocated hours / predicted gains / marginal gains / weekly hours by section, total predicted score gain, comparison with the equal-allocation baseline, optimization benefit, and a 90% interval for total score gain (p5/p50/p95) based on 2,000 posterior samples.

## 9. Roadmap

- **Real-world data integration:** The current implementation uses pre-collected data (the reference relationships in `REFERENCE_PARAMS` in `data/dataset.py`) to validate the end-to-end pipeline. As more real-world study records become available, CSV files conforming to `COHORT_COLUMNS` can seamlessly replace the training input (local `--cohort` / API `rows` / AWS S3 + SageMaker).
- **XGBoost baseline comparison:** Use gradient-boosted trees as a nonlinear baseline and compare RMSE/R² and recommendation gains against the hierarchical learning curve model to evaluate the sample-efficiency benefits of the structured functional prior.
- **Full Bayesian inference with MCMC:** Replace the current Laplace approximation (Gaussian posterior) for personalization with full posterior sampling using NUTS/HMC to obtain more accurate confidence intervals at a higher computational cost.
- **A/B validation:** Use equal allocation (`allocation.baseline_hours`) as the control group to evaluate the total score improvement achieved by water-filling recommendations in real-world test preparation (`improvement_vs_baseline`).
- Other directions: expanded multi-level features, model version management and online updates, rolling weekly retraining, robustness to anomalous individual data, multilingual support, and mobile integration.

## Reference Documentation

- [docs/architecture.md](docs/architecture.md) — Detailed architecture and algorithm design (mathematical modeling, AWS components, data flow).
- [docs/data_schema.md](docs/data_schema.md) — Data field specifications (CSV schemas, pre-collected data processing, cohort vs. individual data).
