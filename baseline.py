import pandas as pd 
from sklearn.metrics import mean_absolute_error

from clean import clean_features, remove_outliers

df = pd.read_csv("data/train_test.csv", parse_dates=["date"])
df = clean_features(df)

train = df[df["date"] < "2025-09-01"]
test = df[df["date"] >= "2025-09-01"]
train = remove_outliers(train)
test = remove_outliers(test)
print("Train:", len(train),  "Test:", len(test))

rpm = (train["posted_rate"] / train["distance"]).median()
print("Median rate per mile:", round(rpm, 2))

prediction = test["distance"] * rpm
mae = mean_absolute_error(test["posted_rate"], prediction)
print("Baseline MAE:", round(mae, 2))
