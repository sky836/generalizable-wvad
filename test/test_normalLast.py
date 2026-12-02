import pandas as pd

df = pd.read_csv('list/FAD/FAD_clip_rgbtest.csv')

df_sorted = df.sort_values(by="label", ascending=False)
df_sorted.to_csv("FAD_clip_rgbtest_normalLast.csv", index=False)