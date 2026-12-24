import pandas as pd 


df = pd.read_csv("data/train_test.csv", parse_dates=["date"])
df["rpm"] = df["posted_rate"] / df["distance"]
df["month"] = df["date"].dt.month


print(df["rpm"].describe(percentiles=[.01, .05, .5, .95, .99]))
print((df["weight"] < 0). sum())


print("Month | correlation: quote_signal vs rate per mile")

for m, g in df.groupby("month"):
    print(m, round(g["rpm"].corr(g["quote_signal"], method="spearman"), 2))

for limit in [3, 4, 5, 6, 7]:
    print("rpm >", limit, ":", (df["rpm"] > limit).sum())

for limit in [1.5, 1.25, 1, 0.75]:
    print("rpm <", limit, ":", (df["rpm"] < limit).sum())