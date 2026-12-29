import pandas as pd

def add_label(file_open, label_val, file_save):
    df_csv = pd.read_csv(f"./{file_open}")
    df_csv.drop('category', axis=1, errors='ignore', inplace=True)
    df_csv.drop('id', axis=1, errors='ignore', inplace=True)

    df_csv["label"] = label_val
    df_csv.to_csv(file_save, index=False)

add_label("../data/raw/test.csv", 1, "../data/raw/test.csv")
