import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from clean import clean_features, remove_outliers

df = pd.read_csv("data/train_test.csv", parse_dates=["date"])
df = clean_features(df)
df["equipment"] = df["equipment"].astype("category")

train = remove_outliers(df[df["date"] < "2025-09-01"])
test = remove_outliers(df[df["date"] >= "2025-09-01"])

features = ["distance", "equipment", "weight",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "day_of_week"]

y_train = train["posted_rate"] / train["distance"]


model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=42)
model.fit(train[features], y_train)

prediction = model.predict(test[features]) * test["distance"]
print("Model MAE:", round(mean_absolute_error(test["posted_rate"], prediction), 2))