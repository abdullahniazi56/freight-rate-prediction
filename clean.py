import pandas as pd 

def clean_features(df):
    df =df.copy()
    df["weight"] = df["weight"].abs()
    df["day_of_week"] = df["date"].dt.dayofweek
    return df
    

def remove_outliers(df):
    rpm = df["posted_rate"] / df["distance"]
    return df[rpm.between(1.25, 5)]




if __name__ == "__main__":
    train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    print("before:", (train["weight"] < 0).sum())

    train = clean_features(train)
    print("after:", (train["weight"] < 0).sum())

    print("rows before:", len(train))
    train = remove_outliers(train)
    print("rows after:", len(train))