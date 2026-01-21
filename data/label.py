import joblib

#To see labels
encoder = joblib.load("label_encoder.pkl")
for i, label in enumerate(encoder.classes_):
    print(f"{i} -> {label}")
