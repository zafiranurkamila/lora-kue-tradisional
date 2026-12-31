import re
import pandas as pd

df = pd.read_csv("eval/clip_scores.csv")
df["prompt"] = df["file"].str.extract(r"_p(\d)_s")[0].map(
    {"1": "p1 deskriptif", "2": "p2 deskriptif", "3": "p3 nama saja"})

print("Per jenis prompt:")
print(df.groupby(["prompt", "model"])["skor"].mean().unstack().round(4))
print("\nPer kue dan jenis prompt:")
print(df.groupby(["kue", "prompt", "model"])["skor"].mean().unstack().round(4))