import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import pandas as pd

path = r'list\ucf_CLIP_rgbtest.csv'

df = pd.read_csv(path)

features = []
y = []

for i in range(len(df)):
    f = np.load(df.loc[i]['path'])
    label = df.loc[i]['label']
    features.append(f)
    
    if label == 'Normal':
        y += [0] * f.shape[0]
    elif label == 'Abuse':
        y += [1] * f.shape[0]
    elif label == 'Arrest':
        y += [2] * f.shape[0]
    elif label == 'Arson':
        y += [3] * f.shape[0]
    elif label == 'Assault':
        y += [4] * f.shape[0]
    elif label == 'Burglary':
        y += [5] * f.shape[0]
    elif label == 'Explosion':
        y += [6] * f.shape[0]
    elif label == 'Fighting':
        y += [7] * f.shape[0]
    elif label == 'RoadAccidents':
        y += [8] * f.shape[0]
    elif label == 'Robbery':
        y += [9] * f.shape[0]
    elif label == 'Shooting':
        y += [10] * f.shape[0]
    elif label == 'Shoplifting':
        y += [11] * f.shape[0]
    elif label == 'Stealing':
        y += [12] * f.shape[0]
    elif label == 'Vandalism':
        y += [13] * f.shape[0]

features = np.concatenate(features, axis=0)

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
f_tsne = tsne.fit_transform(features)

# Visualization
plt.figure(figsize=(8, 6))
plt.scatter(f_tsne[:, 0], f_tsne[:, 1], c=y, cmap='tab10', alpha=0.6)
plt.colorbar(label='Class')
plt.title('t-SNE Visualization of Digits Dataset')
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.show()
