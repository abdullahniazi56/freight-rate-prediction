import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from clean import clean_features, remove_outliers

df = pd.read_csv("data/train_test.csv", parse_dates=["date"])
df = remove_outliers(clean_features(df))
df["equipment"] = df["equipment"].astype("category")
df["month"] = df["date"].dt.month

base = ["distance", "equipment", "weight"]

for month in [4, 8, 9]:
    train = df[df["month"] < month]
    test = df[df["month"] == month]
    for name, features in [("base", base), ("base + quote_signal", base + ["quote_signal"])]:
        model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=42)
        model.fit(train[features], train["posted_rate"])
        mae = mean_absolute_error(test["posted_rate"], model.predict(test[features]))
        print("Month", month, "|", name, ":", round(mae, 1))
