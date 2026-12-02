import numpy as np
from sklearn.linear_model import Ridge

def preprocess_and_sample(data, max_samples=500):
    if len(data.shape) == 3:
        data = data.reshape(-1, data.shape[-1])
    if data.shape[0] > max_samples:
        idx = np.random.choice(data.shape[0], max_samples, replace=False)
        data = data[idx]
    return data

sigmas = np.exp(np.linspace(np.log(1.2), np.log(5e-2), 10))
real_f_n = np.load('extracted_features_normal.npy')
real_f_a = np.load('extracted_features_anomaly.npy')
gen_f_n = np.load('gen_Normal_real_c0_100.npy')
gen_f_a = np.load('gen_Anomaly_real_c0_100.npy')
gen_f_a_c = np.load('gen_Anomaly_real_c0_100_wCond.npy')

# gen_f_n = real_f_n + np.random.randn(*real_f_n.shape) * sigmas[0]
# gen_f_a = real_f_a + np.random.randn(*real_f_a.shape) * sigmas[0]

x = preprocess_and_sample(gen_f_n)
X = x[:-1]
Y = x[1:]

model = Ridge(alpha=1.0).fit(X, Y)
r2 = model.score(X, Y)

print(r2)
