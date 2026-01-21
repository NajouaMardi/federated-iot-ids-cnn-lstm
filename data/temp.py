import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
#Label Encoder Generator

df = pd.read_csv("CICIOT2023_PARENT.csv")

le = LabelEncoder()
le.fit(df["Label"])

joblib.dump(le, "label_encoder.pkl")

print("NUM_CLASSES =", len(le.classes_))
print(le.classes_)
