import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# incarcare datelor
date = pd.read_csv("date_procesate.csv")
date = date.select_dtypes(include=["number"]).dropna()

X = date.drop("label_frauda", axis=1)
y = date["label_frauda"]

# impartirea in train (80%) si test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# a ntrenarea modelului
model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# evaluarea
y_pred = model.predict(X_test)
print("Acuratețe:", round(accuracy_score(y_test, y_pred), 2))
print("F1-Score:", round(f1_score(y_test, y_pred), 2))
print("Matricea de confuzie:\n", confusion_matrix(y_test, y_pred))

# salvarea modelului pentru aplicatia Flask
joblib.dump(model, "best_model.pkl")