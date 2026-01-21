import numpy as np

def label_flipping(y, ratio=0.3, num_classes=8):
    y = y.copy()
    idx = np.random.choice(len(y), int(len(y)*ratio), replace=False)
    for i in idx:
        y[i] = np.random.choice([c for c in range(num_classes) if c != y[i]])
    return y

def scale_weights(weights, factor=5.0):
    return [w * factor for w in weights]
