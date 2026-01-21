import numpy as np

def non_iid_split(y, num_clients, alpha=0.5, seed=42):
    """
    Generate non-IID splits using Dirichlet distribution.
    Returns a list of indices for each client.
    """
    np.random.seed(seed)
    labels = np.unique(y)
    idx = np.arange(len(y))
    client_idx = [[] for _ in range(num_clients)]

    for label in labels:
        label_idx = idx[y == label]
        proportions = np.random.dirichlet([alpha]*num_clients)
        splits = (proportions * len(label_idx)).astype(int)

        #Adjust rounding error
        while splits.sum() < len(label_idx):
            splits[np.argmax(splits)] += 1
        while splits.sum() > len(label_idx):
            splits[np.argmax(splits)] -= 1

        start = 0
        for i, s in enumerate(splits):
            client_idx[i].extend(label_idx[start:start+s])
            start += s

    return client_idx
