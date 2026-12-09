# Vehicle Re-Sale Price Prediction (Regression)

Predicting the re-sale prices of used vehicles in Australia from their features. The project compares a baseline model, Multivariate Linear Regression, ElasticNet and K-Nearest Neighbors.

> **Course:** 36106 – Machine Learning Algorithms and Applications (Assessment 1)
> **Program:** Master of Data Science and Innovation, University of Technology Sydney (UTS), Autumn 2026

---

## Business Problem

Car dealerships and vehicle sales platforms need fast, consistent and fair price estimates for used vehicles. Overpricing drives buyers away, and underpricing causes revenue loss.

The goal of this project is to build a **regression model that predicts vehicle re-sale prices** for three uses:

- **Price prediction automation:** fast, consistent price recommendations
- **Market analysis and revenue forecasting:** understanding market trends and estimating sales revenue
- **Customer trust:** fair, realistic prices for buyers and sellers

**Stakeholders:** dealerships and sellers, customers, sales and CRM teams.

---

## Repository Structure

```
.
├── notebooks/
│   ├── a-EDA.ipynb             # Exploratory Data Analysis
│   ├── b-Preparation.ipynb     # Feature selection, cleaning, feature engineering, scaling
│   ├── c-Baseline.ipynb        # Baseline model (DummyRegressor)
│   ├── d-experiment-1.ipynb    # Multivariate Linear Regression
│   ├── e-experiment-2.ipynb    # ElasticNet Regression
│   └── f-experiment-3.ipynb    # K-Nearest Neighbors Regressor
├── images/                     # Charts used in REPORT.md
├── REPORT.md                   # Short project report with visuals
└── README.md
```

The notebooks are meant to be run **in order** (a → f). The Preparation notebook creates the processed datasets that the modelling notebooks use.

---

## Dataset

- **Training set:** 8,774 rows, 29 columns
- **Validation set:** 2,615 rows
- **Test set:** 2,647 rows
- **Target variable:** `price` (stored as text in the raw data and converted to numeric; non-numeric values such as "POA" removed)

The raw data includes vehicle features (manufacturing year, kilometres, engine, fuel, body type, etc.) **and personal information** (names, email addresses, phone numbers, addresses, gender).

> ⚠️ **The dataset is not included in this repository.** It was provided by the course and contains personal data.

---

## Methodology

### 1. Exploratory Data Analysis (`a-EDA`)
- `price` is **right-skewed** with high-value outliers (mean ≈ 24,733, median ≈ 19,990)
- Price tends to rise with newer manufacturing years, more cylinders and larger engines (not fully linear)
- Price tends to fall as kilometres driven increase
- Imbalanced categories: almost all vehicles are *used*, most are front-wheel drive, and some body types are rare

### 2. Data Preparation (`b-Preparation`)

**Feature selection**
- **Pearson correlation** for numerical features, with multicollinearity identified (e.g. `engine_cylinders` and `engine_capacity`)
- **Chi-square test** for categorical features
- Dropped: personal or identifying fields (`first_name`, `last_name`, `email`, `phone_number`, address fields, `building_number`, `prefix`), **`gender`** (ethical and bias reasons) and `vehicle_brand` (too many categories)

**Data cleaning**
- Converted text fields to numeric values (e.g. `"4 cyl., 1.3 L"`, `"L/100km"`, `"4 doors"`, `"5 seats"`)
- Missing values: **median** for numerical features, **mode** for categorical features

**Feature engineering**
- `vehicle_age`: current year − manufacturing year
- `km_per_year`: kilometres driven ÷ vehicle age
- `engine_power_per_cylinder`: engine capacity ÷ engine cylinders

**Transformation**
- **One-hot encoding** for `fuel_type`, `drive_type`, `transmission_type`, `vehicle_condition` and `body_type`
- **StandardScaler**, fitted on the training set only to avoid data leakage

The final feature set has 36 features.

### 3. Modelling and Evaluation

All models are evaluated with **RMSE (Root Mean Squared Error)**. RMSE penalises large errors more heavily, which matters for a skewed price distribution with high-value vehicles.

| Notebook | Model | Hyperparameters tuned |
|---|---|---|
| `c-Baseline` | DummyRegressor (mean) | – |
| `d-experiment-1` | Multivariate Linear Regression | `fit_intercept` ∈ {True, False} |
| `e-experiment-2` | ElasticNet | `alpha` ∈ {0.0001 … 1}, `l1_ratio` ∈ {0.2, 0.5, 0.8} |
| `f-experiment-3` | K-Nearest Neighbors | `n_neighbors` ∈ {1 … 20}, `metric` ∈ {euclidean, manhattan} |

---

## Results

📊 **See [REPORT.md](REPORT.md) for the full report with EDA charts and model visuals.**

![Model comparison](images/08_model_comparison.png)

| Model | Best Configuration | Train RMSE | Validation RMSE | Test RMSE |
|---|---|---:|---:|---:|
| Baseline (Dummy) | mean | 26,147 | 37,419 | 70,635 |
| Multivariate Linear Regression | `fit_intercept=True` | 21,753 | 29,540 | 55,418 |
| **ElasticNet** | `alpha=0.1`, `l1_ratio=0.2` | 22,067 | 29,037 | **53,105** |
| KNN | `euclidean`, `k=1` | 18 | 22,790 | 66,940 |

### Key Findings
- **All models beat the baseline.** ElasticNet achieved the lowest test RMSE.
- **ElasticNet ≈ Multivariate Linear Regression.** Regularisation stabilised the coefficients and handled correlated features, but did not substantially reduce error.
- **KNN** had the lowest validation RMSE but a much higher test RMSE. It overfits (near-zero training error at `k=1`) and generalises poorly to unseen vehicles.
- The large gap between validation and test errors across all models suggests that **extreme prices and outliers** are hard to predict.

### Business Impact
Prediction errors are still large relative to the average vehicle price (~24,733), so the models should **support** pricing decisions rather than replace them. Better accuracy would likely need richer features (e.g. damage history, equipment details) or more advanced non-linear models.

---

## Ethics and Privacy
- Personal identifiers (names, email addresses, phone numbers, addresses) were **excluded** from modelling.
- **Gender** was excluded to avoid discriminatory pricing.
- **Address** fields were excluded because they could act as a proxy for socioeconomic or demographic characteristics.

---

## How to Run

The notebooks were developed in **Google Colab** and use the course helper package `utstd`, which mounts Google Drive and sets the data folder (`at.folder_path`).

### Option 1: Google Colab (recommended)
1. Open a notebook in Colab: **File → Open notebook → GitHub** and paste the repository URL.
2. Place the raw data files in your Google Drive at:
   ```
   MyDrive/36106/assignment/AT1/data/
   ├── vehicles_price_training.csv
   ├── vehicles_price_validation.csv
   └── vehicles_price_testing.csv
   ```
3. Run the notebooks in order: `a-EDA` → `b-Preparation` → `c-Baseline` → `d` → `e` → `f`.

   `b-Preparation` saves `X_train`, `y_train`, `X_val`, `y_val`, `X_test` and `y_test` as CSV files in the same folder, and the modelling notebooks read them from there.

### Option 2: Local (Jupyter)
1. Install the dependencies:
   ```bash
   pip install pandas numpy scikit-learn scipy matplotlib seaborn altair jupyter
   ```
2. Replace the `utstd` setup cell with a local path:
   ```python
   from pathlib import Path
   class AT: folder_path = Path("data")
   at = AT()
   ```
   Also remove the `print_tile(...)` calls, or replace them with `print(...)`.
3. Put the CSV files in a `data/` folder and run the notebooks in order.

---

## Tech Stack
- **Python**: pandas, NumPy, SciPy
- **scikit-learn**: DummyRegressor, LinearRegression, ElasticNet, KNeighborsRegressor, StandardScaler
- **Visualisation**: Matplotlib, Seaborn, Altair
- **Environment**: Google Colab / Deepnote
