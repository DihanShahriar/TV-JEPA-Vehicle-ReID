import numpy as np

file = r"C:\Users\Administrator\.gemini\antigravity\brain\da715e67-6bee-4b8a-a2ab-5e1a24b1458c\scratch\smoke_processed\train\tracklets\train_S01_c001_trk1.npz"

data = np.load(file, allow_pickle=False)

print(data.files)

for key in data.files:
    print(key, data[key].shape, data[key].dtype)