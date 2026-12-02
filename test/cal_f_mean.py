import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import pandas as pd
import numpy as np


test_data = pd.read_csv('list/ucf_CLIP_rgb.csv')
train_data = pd.read_csv('list/ucf_CLIP_rgbtest.csv')



l = len(train_data)
f_l = 0
for i in range(l):
    f = np.load(train_data.iloc[i]['path'])
    f_l += f.shape[0]

m_f_l = f_l / l
print(m_f_l)


l_test = len(test_data)
for i in range(l_test):
    f = np.load(test_data.iloc[i]['path'])
    f_l += f.shape[0]

m_f_l = f_l / l
print(m_f_l)
