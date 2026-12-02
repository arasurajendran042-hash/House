"""
Build website data: runs full analysis pipeline on housing.csv and exports
all results to website/data.js as a single JS object.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
os.makedirs('website', exist_ok=True)

def to_native(obj):
    """Recursively convert numpy types to Python native types."""
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 2)
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return 0
        return round(obj, 2)
    return obj


# ============================================================
# LOAD RAW DATA
# ============================================================
df_raw = pd.read_csv('dataset/housing.csv')
original_shape = list(df_raw.shape)
original_columns = list(df_raw.columns)
sample_rows = df_raw.head(5).to_dict(orient='records')

city_dist = df_raw['City'].value_counts().to_dict()
proptype_dist = df_raw['Property_Type'].value_counts().to_dict()

price_stats_raw = {
    'min': int(df_raw['House_Price'].min()),
    'max': int(df_raw['House_Price'].max()),
    'mean': round(float(df_raw['House_Price'].mean()), 2),
    'median': round(float(df_raw['House_Price'].median()), 2),
}

# ============================================================
# PREPROCESSING
# ============================================================
missing_before = df_raw.isnull().sum().to_dict()
duplicates_count = int(df_raw.duplicated().sum())

neg_ages_count = int((df_raw['Property_Age'] < 0).sum())
zero_areas_count = int((df_raw['Area_SqFt'] <= 0).sum())

df = df_raw.copy()

imputation_values = {
    'Bathrooms_median': round(float(df['Bathrooms'].median()), 1),
    'Property_Age_median': round(float(df['Property_Age'].median()), 1),
    'Parking_median': round(float(df['Parking'].median()), 1),
    'Furnishing_mode': str(df['Furnishing'].mode()[0]),
}

df['Bathrooms'] = df['Bathrooms'].fillna(df['Bathrooms'].median())
df['Property_Age'] = df['Property_Age'].fillna(df['Property_Age'].median())
df['Parking'] = df['Parking'].fillna(df['Parking'].median())
df['Furnishing'] = df['Furnishing'].fillna(df['Furnishing'].mode()[0])

df = df.drop_duplicates(keep='first').reset_index(drop=True)
df['Property_Age'] = df['Property_Age'].abs()

zero_mask = df['Area_SqFt'] <= 0
for idx in df[zero_mask].index:
    pt = df.loc[idx, 'Property_Type']
    med = df.loc[~zero_mask & (df['Property_Type'] == pt), 'Area_SqFt'].median()
    df.loc[idx, 'Area_SqFt'] = int(med)

df['Bathrooms'] = df['Bathrooms'].astype(int)
df['Parking'] = df['Parking'].astype(int)
df['Property_Age'] = df['Property_Age'].astype(int)

clean_shape = list(df.shape)
df_clean = df.copy()  # save clean copy with original categories

preprocessing = {
    'missingValues': {k: int(v) for k, v in missing_before.items()},
    'duplicatesCount': duplicates_count,
    'incorrectValues': {
        'negativeAges': neg_ages_count,
        'zeroAreas': zero_areas_count,
    },
    'imputationValues': imputation_values,
}

# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================
prices = df['House_Price']

# Central tendency
price_mode_val = float(prices.mode().iloc[0]) if len(prices.mode()) > 0 else float(prices.median())
central_tendency = {
    'mean': round(float(prices.mean()), 2),
    'median': round(float(prices.median()), 2),
    'mode': round(price_mode_val, 2),
}

# Dispersion
q1 = float(prices.quantile(0.25))
q2 = float(prices.quantile(0.50))
q3 = float(prices.quantile(0.75))
iqr = q3 - q1

dispersion = {
    'variance': round(float(prices.var()), 2),
    'std': round(float(prices.std()), 2),
    'range': round(float(prices.max() - prices.min()), 2),
    'Q1': round(q1, 2),
    'Q2': round(q2, 2),
    'Q3': round(q3, 2),
    'IQR': round(iqr, 2),
}

# Skewness and kurtosis for all numerical columns
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
skewness_kurtosis = []
for col in num_cols:
    skewness_kurtosis.append({
        'feature': col,
        'skewness': round(float(df[col].skew()), 4),
        'kurtosis': round(float(df[col].kurtosis()), 4),
    })

# Price histogram
counts, bin_edges = np.histogram(prices, bins=25)
price_histogram = {
    'labels': [f'{int(bin_edges[i]/100000)}-{int(bin_edges[i+1]/100000)}L' for i in range(len(counts))],
    'values': [int(c) for c in counts],
}

# Price boxplot stats
p_min = float(prices.min())
p_max = float(prices.max())
whisker_low = max(p_min, q1 - 1.5 * iqr)
whisker_high = min(p_max, q3 + 1.5 * iqr)
outliers = prices[(prices < whisker_low) | (prices > whisker_high)].tolist()

price_boxplot = {
    'min': round(p_min, 2),
    'q1': round(q1, 2),
    'median': round(q2, 2),
    'q3': round(q3, 2),
    'max': round(p_max, 2),
    'whiskerLow': round(whisker_low, 2),
    'whiskerHigh': round(whisker_high, 2),
    'outliers': [round(float(v), 2) for v in sorted(outliers)],
}

# Feature distribution histograms
feature_histograms = {}
for feat in ['Area_SqFt', 'Bedrooms', 'Bathrooms', 'Property_Age']:
    c, e = np.histogram(df[feat], bins=min(25, df[feat].nunique()))
    feature_histograms[feat] = {
        'labels': [f'{round(e[i],1)}-{round(e[i+1],1)}' for i in range(len(c))],
        'values': [int(x) for x in c],
    }

# Outlier detection
iqr_lower = q1 - 1.5 * iqr
iqr_upper = q3 + 1.5 * iqr
iqr_outlier_count = int(((prices < iqr_lower) | (prices > iqr_upper)).sum())

z_scores = np.abs(stats.zscore(prices))
z_outlier_count = int((z_scores > 3).sum())

outlier_detection = {
    'iqr': {'count': iqr_outlier_count, 'pct': round(iqr_outlier_count / len(prices) * 100, 2)},
    'zscore': {'count': z_outlier_count, 'pct': round(z_outlier_count / len(prices) * 100, 2)},
}

descriptive = {
    'centralTendency': central_tendency,
    'dispersion': dispersion,
    'skewnessKurtosis': skewness_kurtosis,
    'priceHistogram': price_histogram,
    'priceBoxplot': price_boxplot,
    'featureHistograms': feature_histograms,
    'outlierDetection': outlier_detection,
}

# ============================================================
# INFERENTIAL STATISTICS
# ============================================================
population_mean = float(prices.mean())

# Sampling experiments (30 iterations each)
simple_means = []
systematic_means = []
stratified_means = []

for i in range(30):
    rng = np.random.RandomState(i)
    # Simple random sampling
    sample = df.sample(n=100, random_state=i)
    simple_means.append(round(float(sample['House_Price'].mean()), 2))

    # Systematic sampling (every kth)
    k = len(df) // 100
    start = rng.randint(0, k)
    idx = list(range(start, len(df), k))[:100]
    systematic_means.append(round(float(df.iloc[idx]['House_Price'].mean()), 2))

    # Stratified sampling by City
    strat_parts = []
    for _, grp in df.groupby('City'):
        n_sample = max(1, int(len(grp) / len(df) * 100))
        strat_parts.append(grp.sample(n=n_sample, random_state=i))
    strat_sample = pd.concat(strat_parts)
    stratified_means.append(round(float(strat_sample['House_Price'].mean()), 2))

sampling = {
    'populationMean': round(population_mean, 2),
    'simple': simple_means,
    'systematic': systematic_means,
    'stratified': stratified_means,
}

# Law of Large Numbers
sample_sizes = list(range(10, len(df) + 1, 10))
shuffled = df['House_Price'].sample(frac=1, random_state=42).values
cumulative_means = [round(float(shuffled[:n].mean()), 2) for n in sample_sizes]

lln = {
    'sampleSizes': sample_sizes,
    'cumulativeMeans': cumulative_means,
}

# Probability
threshold = float(prices.median())
p_above = round(float((prices > threshold).mean()), 4)

mumbai_prices = df[df['City'] == 'Mumbai']['House_Price']
p_above_given_mumbai = round(float((mumbai_prices > threshold).mean()), 4)

p_mumbai = round(float((df['City'] == 'Mumbai').mean()), 4)
p_mumbai_given_above = round(float(p_above_given_mumbai * p_mumbai / p_above), 4) if p_above > 0 else 0

probability = {
    'threshold': round(threshold, 2),
    'pAboveThreshold': p_above,
    'pAboveGivenMumbai': p_above_given_mumbai,
    'pMumbai': p_mumbai,
    'pMumbaiGivenAbove': p_mumbai_given_above,
}

# Hypothesis testing: Welch's t-test Mumbai vs Chennai
mumbai_p = df[df['City'] == 'Mumbai']['House_Price']
chennai_p = df[df['City'] == 'Chennai']['House_Price']
t_stat, p_value = stats.ttest_ind(mumbai_p, chennai_p, equal_var=False)

conclusion = (
    "Reject the null hypothesis: There is a statistically significant difference "
    "in mean house prices between Mumbai and Chennai."
    if p_value < 0.05 else
    "Fail to reject the null hypothesis: No statistically significant difference "
    "in mean house prices between Mumbai and Chennai."
)

hypothesis = {
    'group1': 'Mumbai',
    'group2': 'Chennai',
    'group1Mean': round(float(mumbai_p.mean()), 2),
    'group2Mean': round(float(chennai_p.mean()), 2),
    'group1Count': int(len(mumbai_p)),
    'group2Count': int(len(chennai_p)),
    'tStatistic': round(float(t_stat), 4),
    'pValue': round(float(p_value), 6),
    'alpha': 0.05,
    'conclusion': conclusion,
}

inferential = {
    'sampling': sampling,
    'lln': lln,
    'probability': probability,
    'hypothesis': hypothesis,
}

# ============================================================
# ENCODE FOR MODELLING
# ============================================================
df_model = df.copy()

# Label encode Furnishing (ordinal)
furnishing_map = {'Unfurnished': 0, 'Semi-Furnished': 1, 'Fully Furnished': 2}
df_model['Furnishing_Encoded'] = df_model['Furnishing'].map(furnishing_map)

# Target encode Location
location_price_map = df_model.groupby('Location')['House_Price'].median().to_dict()
df_model['Location_Encoded'] = df_model['Location'].map(location_price_map)

# One-hot encode City and Property_Type
df_model = pd.get_dummies(df_model, columns=['City', 'Property_Type'], drop_first=True, dtype=int)
df_model = df_model.drop(columns=['Location', 'Furnishing'])

# ============================================================
# CORRELATION ANALYSIS
# ============================================================
corr_cols = [c for c in df_model.columns if c != 'House_Price'] + ['House_Price']
df_corr = df_model[corr_cols]

pearson_matrix = df_corr.corr(method='pearson')
spearman_matrix = df_corr.corr(method='spearman')

corr_labels = list(pearson_matrix.columns)
pearson_vals = [[round(float(v), 4) for v in row] for row in pearson_matrix.values]
spearman_vals = [[round(float(v), 4) for v in row] for row in spearman_matrix.values]

# Top features by absolute Pearson correlation with House_Price
price_corr = pearson_matrix['House_Price'].drop('House_Price').abs().sort_values(ascending=False)
top_features = [{'feature': f, 'correlation': round(float(pearson_matrix.loc[f, 'House_Price']), 4)}
                for f in price_corr.index]

correlation = {
    'labels': corr_labels,
    'pearsonMatrix': pearson_vals,
    'spearmanMatrix': spearman_vals,
    'topFeatures': top_features,
}

# ============================================================
# REGRESSION
# ============================================================
feature_columns = [c for c in df_model.columns if c != 'House_Price']
X_all = df_model[feature_columns].values
y_all = df_model['House_Price'].values

X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42)

# -- Simple Linear Regression (Area_SqFt only) --
area_idx = feature_columns.index('Area_SqFt')
X_simple_train = X_train[:, area_idx].reshape(-1, 1)
X_simple_test = X_test[:, area_idx].reshape(-1, 1)

slr = LinearRegression()
slr.fit(X_simple_train, y_train)
slr_train_pred = slr.predict(X_simple_train)
slr_test_pred = slr.predict(X_simple_test)

# scatter data (subsample test to 200)
n_scatter = min(200, len(X_simple_test))
scatter_x = X_simple_test[:n_scatter, 0].tolist()
scatter_y = y_test[:n_scatter].tolist()

x_line_min = float(X_simple_test[:, 0].min())
x_line_max = float(X_simple_test[:, 0].max())
y_line_min = float(slr.predict([[x_line_min]])[0])
y_line_max = float(slr.predict([[x_line_max]])[0])

simple_regression = {
    'feature': 'Area_SqFt',
    'coefficient': round(float(slr.coef_[0]), 4),
    'intercept': round(float(slr.intercept_), 2),
    'equation': f'House_Price = {round(float(slr.coef_[0]), 2)} × Area_SqFt + {round(float(slr.intercept_), 2)}',
    'scatter': {
        'x': [round(float(v), 1) for v in scatter_x],
        'y': [round(float(v), 2) for v in scatter_y],
    },
    'line': {
        'x': [round(x_line_min, 1), round(x_line_max, 1)],
        'y': [round(y_line_min, 2), round(y_line_max, 2)],
    },
    'trainMetrics': {
        'mae': round(float(mean_absolute_error(y_train, slr_train_pred)), 2),
        'rmse': round(float(np.sqrt(mean_squared_error(y_train, slr_train_pred))), 2),
        'r2': round(float(r2_score(y_train, slr_train_pred)), 4),
    },
    'testMetrics': {
        'mae': round(float(mean_absolute_error(y_test, slr_test_pred)), 2),
        'rmse': round(float(np.sqrt(mean_squared_error(y_test, slr_test_pred))), 2),
        'r2': round(float(r2_score(y_test, slr_test_pred)), 4),
    },
}

# -- Multiple Linear Regression --
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlr = LinearRegression()
mlr.fit(X_train_scaled, y_train)
mlr_train_pred = mlr.predict(X_train_scaled)
mlr_test_pred = mlr.predict(X_test_scaled)

n_pts = min(200, len(y_test))
residuals = (y_test[:n_pts] - mlr_test_pred[:n_pts]).tolist()

mlr_coefficients = {feature_columns[i]: round(float(mlr.coef_[i]), 4)
                    for i in range(len(feature_columns))}

multiple_regression = {
    'features': feature_columns,
    'coefficients': mlr_coefficients,
    'intercept': round(float(mlr.intercept_), 2),
    'trainMetrics': {
        'mae': round(float(mean_absolute_error(y_train, mlr_train_pred)), 2),
        'rmse': round(float(np.sqrt(mean_squared_error(y_train, mlr_train_pred))), 2),
        'r2': round(float(r2_score(y_train, mlr_train_pred)), 4),
    },
    'testMetrics': {
        'mae': round(float(mean_absolute_error(y_test, mlr_test_pred)), 2),
        'rmse': round(float(np.sqrt(mean_squared_error(y_test, mlr_test_pred))), 2),
        'r2': round(float(r2_score(y_test, mlr_test_pred)), 4),
    },
    'actualVsPredicted': {
        'actual': [round(float(v), 2) for v in y_test[:n_pts]],
        'predicted': [round(float(v), 2) for v in mlr_test_pred[:n_pts]],
    },
    'residuals': [round(float(v), 2) for v in residuals],
}

regression = {
    'simple': simple_regression,
    'multiple': multiple_regression,
}

# ============================================================
# LINEAR ALGEBRA
# ============================================================
X_sample = X_train_scaled[:5]
y_sample = y_train[:5]
weights = mlr.coef_
manual_preds = X_sample @ weights + mlr.intercept_

linear_algebra = {
    'featureMatrixSample': [[round(float(v), 4) for v in row] for row in X_sample],
    'featureNames': feature_columns,
    'targetVectorSample': [round(float(v), 2) for v in y_sample],
    'weights': [round(float(v), 4) for v in weights],
    'manualPredictions': [round(float(v), 2) for v in manual_preds],
    'dimensions': {
        'X': [5, len(feature_columns)],
        'y': [5, 1],
        'w': [len(feature_columns), 1],
    },
}

# ============================================================
# GRADIENT DESCENT (simple regression: Area_SqFt → House_Price)
# ============================================================
gd_scaler_x = StandardScaler()
gd_scaler_y = StandardScaler()

gd_x = gd_scaler_x.fit_transform(X_simple_train)
gd_y = gd_scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

learning_rate = 0.01
iterations = 100
n_gd = len(gd_x)

weight = 0.0
bias = 0.0

cost_history = []
weight_history = []
bias_history = []

for it in range(iterations):
    y_pred_gd = gd_x.ravel() * weight + bias
    error = y_pred_gd - gd_y
    cost = float(np.mean(error ** 2))
    cost_history.append(round(cost, 6))
    weight_history.append(round(float(weight), 6))
    bias_history.append(round(float(bias), 6))

    dw = (2 / n_gd) * np.dot(gd_x.ravel(), error)
    db = (2 / n_gd) * np.sum(error)
    weight -= learning_rate * dw
    bias -= learning_rate * db

gradient_descent = {
    'learningRate': learning_rate,
    'iterations': iterations,
    'costHistory': cost_history,
    'weightHistory': weight_history,
    'biasHistory': bias_history,
    'finalWeight': round(float(weight), 6),
    'finalBias': round(float(bias), 6),
}

# ============================================================
# MODEL EVALUATION
# ============================================================
models_list = [
    ('Linear Regression', LinearRegression()),
    ('Decision Tree', DecisionTreeRegressor(random_state=42)),
    ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
]

eval_results = []
best_model_name = None
best_r2 = -np.inf
best_pred = None

for name, model in models_list:
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    mae = float(mean_absolute_error(y_test, pred))
    mse = float(mean_squared_error(y_test, pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, pred))
    eval_results.append({
        'name': name,
        'mae': round(mae, 2),
        'mse': round(mse, 2),
        'rmse': round(rmse, 2),
        'r2': round(r2, 4),
    })
    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_pred = pred

# Cross-validation on Linear Regression
lr_cv = LinearRegression()
cv_scores = cross_val_score(lr_cv, X_train_scaled, y_train, cv=5, scoring='r2')

# Residual histogram for best model
best_residuals = y_test - best_pred
res_counts, res_edges = np.histogram(best_residuals, bins=25)

# Actual vs Predicted for best model
n_eval = min(200, len(y_test))

evaluation = {
    'models': eval_results,
    'bestModel': best_model_name,
    'crossValidation': {
        'method': '5-fold',
        'scores': [round(float(s), 4) for s in cv_scores],
        'mean': round(float(cv_scores.mean()), 4),
        'std': round(float(cv_scores.std()), 4),
    },
    'residualHistogram': {
        'labels': [f'{int(res_edges[i]/100000)}-{int(res_edges[i+1]/100000)}L'
                   for i in range(len(res_counts))],
        'values': [int(c) for c in res_counts],
    },
    'actualVsPredicted': {
        'actual': [round(float(v), 2) for v in y_test[:n_eval]],
        'predicted': [round(float(v), 2) for v in best_pred[:n_eval]],
    },
}

# ============================================================
# PREDICTION SETUP
# ============================================================
all_cities = sorted(df_clean['City'].unique().tolist())
dropped_city = all_cities[0]  # first alphabetically, dropped by drop_first=True
all_prop_types = sorted(df_clean['Property_Type'].unique().tolist())
dropped_prop_type = all_prop_types[0]

# Location prices grouped by city
location_prices_by_city = {}
for city in all_cities:
    city_locs = df_clean[df_clean['City'] == city]['Location'].unique().tolist()
    location_prices_by_city[city] = {
        loc: round(float(location_price_map[loc]), 2) for loc in sorted(city_locs)
    }

prediction = {
    'coefficients': [round(float(c), 4) for c in mlr.coef_],
    'intercept': round(float(mlr.intercept_), 2),
    'featureNames': feature_columns,
    'scalerMeans': [round(float(m), 4) for m in scaler.mean_],
    'scalerStds': [round(float(s), 4) for s in scaler.scale_],
    'cities': all_cities,
    'droppedCity': dropped_city,
    'propertyTypes': all_prop_types,
    'droppedPropertyType': dropped_prop_type,
    'furnishingMap': furnishing_map,
    'locationPrices': location_prices_by_city,
}

# ============================================================
# ASSEMBLE AND WRITE
# ============================================================
data = {
    'dataset': {
        'originalShape': original_shape,
        'cleanShape': clean_shape,
        'columns': original_columns,
        'sampleRows': sample_rows,
        'cityDistribution': city_dist,
        'propertyTypeDistribution': proptype_dist,
        'priceRange': price_stats_raw,
    },
    'preprocessing': preprocessing,
    'descriptive': descriptive,
    'inferential': inferential,
    'correlation': correlation,
    'regression': regression,
    'linearAlgebra': linear_algebra,
    'gradientDescent': gradient_descent,
    'evaluation': evaluation,
    'prediction': prediction,
}

data = to_native(data)

js_content = f"const PROJECT_DATA = {json.dumps(data, indent=2, default=str)};\n"
with open('website/data.js', 'w') as f:
    f.write(js_content)

size_kb = os.path.getsize('website/data.js') / 1024
print(f"website/data.js generated: {size_kb:.1f} KB")
print(f"Top-level keys: {list(data.keys())}")
print(f"Evaluation best model: {data['evaluation']['bestModel']}")
print(f"MLR test R²: {data['regression']['multiple']['testMetrics']['r2']}")
print(f"GD final cost: {data['gradientDescent']['costHistory'][-1]}")
print(f"Prediction feature count: {len(data['prediction']['featureNames'])}")
