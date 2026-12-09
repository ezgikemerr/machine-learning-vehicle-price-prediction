# Project Report: Vehicle Re-Sale Price Prediction

A short summary of the analysis, data preparation and modelling results. The full code is in the [`notebooks/`](notebooks/) folder.

---

## 1. Objective

The goal was to build a regression model that predicts the re-sale price of used vehicles in Australia. Dealerships could use it to price vehicles quickly, consistently and fairly. Models are compared with **RMSE**, which penalises large errors more heavily. This matters here because the price distribution contains many high-value vehicles.

---

## 2. Exploratory Data Analysis

### Target variable: `price`
The price distribution is **strongly right-skewed** (skewness ≈ 24.5). Most vehicles cost under 50,000, while a few luxury vehicles go up to 1.5M. The mean (24,733) is well above the median (19,990), which confirms that outliers pull the average up.

![Price distribution](images/01_price_distribution.png)

### Manufacturing year
Most vehicles were built between 2010 and 2016, with a few going back to 1940. Newer vehicles generally sell for more, although the relationship is not fully linear.

![Manufacturing year](images/02_manufacturing_year.png)

### Kilometres driven
Kilometres driven is right-skewed and has a **negative relationship** with price: the more a vehicle has been driven, the lower its price.

![Kilometres driven](images/03_kilometres_driven.png)

### Engine cylinders and engine capacity
Most vehicles have 4 cylinders, followed by 6 and 8. Price tends to rise with more cylinders and larger engine capacity, and high-end vehicles have much wider price ranges.

![Engine cylinders](images/04_engine_cylinders.png)
![Engine capacity](images/05_engine_capacity.png)

### Vehicle brand
Toyota is the most common brand. Mercedes-Benz has a higher median price and many outliers. The large number of brand categories was one reason `vehicle_brand` was left out of the model.

![Price by brand](images/06_price_by_brand.png)

### Correlation between numerical features
The heatmap shows strong **multicollinearity** between `engine_cylinders` and `engine_capacity` (0.86), and between engine features and `fuel_consumption`. This motivated testing ElasticNet, which handles correlated predictors better.

![Correlation heatmap](images/07_correlation_heatmap.png)

---

## 3. Data Preparation (Summary)

| Step | What was done |
|---|---|
| **Cleaning** | Converted text values to numbers (e.g. `"4 cyl., 1.3 L"`, `"L/100km"`, `"5 seats"`) and removed non-numeric prices such as "POA" |
| **Missing values** | Median for numerical features, mode for categorical features |
| **Feature selection** | Pearson correlation (numerical) and Chi-square test (categorical). Personal data, `gender` and `vehicle_brand` removed |
| **Feature engineering** | `vehicle_age`, `km_per_year`, `engine_power_per_cylinder` |
| **Encoding and scaling** | One-hot encoding, then StandardScaler fitted on the training set only |

---

## 4. Modelling Results

![Model comparison](images/08_model_comparison.png)

| Model | Best Configuration | Validation RMSE | Test RMSE |
|---|---|---:|---:|
| Baseline (Dummy) | mean | 37,419 | 70,635 |
| Multivariate Linear Regression | `fit_intercept=True` | 29,540 | 55,418 |
| **ElasticNet** ⭐ | `alpha=0.1`, `l1_ratio=0.2` | 29,037 | **53,105** |
| KNN | `euclidean`, `k=1` | 22,790 | 66,940 |

### Best model: ElasticNet
ElasticNet achieved the **lowest test RMSE**, about 25% better than the baseline. The heatmap shows how validation RMSE changed with the hyperparameters. Very small `alpha` values behave like plain linear regression, `alpha = 0.1` gave the best balance, and `alpha = 1` started to underfit.

![ElasticNet tuning](images/09_elasticnet_tuning.png)

### Why not KNN?
KNN had the best validation score but performed much worse on the test set. With `k=1`, its training error was almost zero (RMSE ≈ 18), which is a clear sign of **overfitting**. The actual-vs-predicted plot shows that it predicts low and mid-range prices well but badly underestimates expensive vehicles.

![KNN actual vs predicted](images/10_knn_actual_vs_predicted.png)

---

## 5. Ethical Considerations

- **Personal data** (names, email addresses, phone numbers, addresses) was excluded from modelling.
- **Gender** was excluded so that prices would not be set unfairly based on who the seller is.
- **Address** fields were excluded because they could act as a proxy for socioeconomic or demographic background.

---

## 6. Conclusion

- All models outperformed the baseline, and **ElasticNet generalised best**.
- Regularisation stabilised the coefficients but gave only a small improvement over Multivariate Linear Regression.
- All models still have high errors for **expensive and rare vehicles**, so predictions should support pricing decisions rather than replace them.
- **Next steps:** richer features (damage history, equipment details), a log-transformed target to handle skewness, and tree-based models such as Random Forest or Gradient Boosting.
