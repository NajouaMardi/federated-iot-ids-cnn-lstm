import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

#Chimp optimization algorithm for feature selection
def chimp_feature_selection(X, y, n_chimps=10, n_iter=10):
    n_features = X.shape[1]
    pop = np.random.randint(0, 2, (n_chimps, n_features))

    def fitness(mask):
        Xs = X[:, mask == 1]
        if Xs.shape[1] == 0:
            return 0
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.3)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(Xtr, ytr)
        return f1_score(yte, clf.predict(Xte), average="weighted")

    for _ in range(n_iter):
        scores = np.array([fitness(c) for c in pop])
        best = pop[np.argsort(scores)[-4:]]

        for i in range(n_chimps):
            guide = best[np.random.randint(4)]
            mask = np.random.rand(n_features) < 0.5
            pop[i][mask] = guide[mask]

    return pop[np.argmax([fitness(c) for c in pop])]
