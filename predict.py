import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from clean import clean_features, remove_outliers

features = ["distance", "equipment", "weight",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "day_of_week"]
trucks = ["Dry Van", "Flatbed", "Reefer"]


def prepare(df):
    df = clean_features(df)
    df["equipment"] = pd.Categorical(df["equipment"], categories=trucks)
    return df


data = pd.read_csv("data/train_test.csv", parse_dates=["date"])
data = remove_outliers(prepare(data))

model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=42)
model.fit(data[features], data["posted_rate"] / data["distance"])

validation = prepare(pd.read_csv("data/validation.csv", parse_dates=["date"]))
validation["predicted_rate"] = (model.predict(validation[features]) * validation["distance"]).round(2)

template = pd.read_csv("data/validation_predictions_template.csv")
result = template[["load_id"]].merge(validation[["load_id", "predicted_rate"]], on="load_id")
result.to_csv("validation_predictions.csv", index=False)
print("Validation predictions:", len(result))

december = pd.read_csv("data/december_chart_inputs.csv")
dec = december.copy()
dec["date"] = pd.to_datetime(dec["date"])

pickup = data[data["pickup"] == "Lexington"].iloc[0]
delivery = data[data["delivery"] == "Fort Wayne"].iloc[0]
dec["pickup_lat"] = pickup["pickup_lat"]
dec["pickup_lon"] = pickup["pickup_lon"]
dec["delivery_lat"] = delivery["delivery_lat"]
dec["delivery_lon"] = delivery["delivery_lon"]

dec = prepare(dec)
december["predicted_rate"] = (model.predict(dec[features]) * dec["distance"]).round(2)
december.to_csv("data/december_chart_inputs.csv", index=False)
print("December predictions:", len(december))