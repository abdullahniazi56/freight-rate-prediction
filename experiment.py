import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from clean import clean_features, remove_outliers


df = pd.read_csv("data/train_test.csv", parse_dates=["date"])
df = clean_features(df)
df["equipment"] = df["equipment"].astype("category")


train = remove_outliers(df[df["date"] < "2025-09-01"])
test = remove_outliers(df[df["date"] >= "2025-09-01"])


base = ["distance", "equipment", "weight"]
location = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

experiments = {
    "distance only": ["distance"],
    "base": base,
    "base + market_index": base + ["market_index"],
    "base + quote_signal": base + ["quote_signal"],
    "base + location": base + location,
}


for name, features in experiments.items():
    model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=42)
    model.fit(train[features], train["posted_rate"])
    prediction = model.predict(test[features])
    mae = mean_absolute_error(test["posted_rate"], prediction)
    print(name, ":", round(mae, 2))