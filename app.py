import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2

df = pd.read_csv("dataset.csv")

X = df.drop("result", axis=1)
y = df["result"]

selector = SelectKBest(score_func=chi2, k=4)
X_selected = selector.fit_transform(X, y)

model = RandomForestClassifier(random_state=42)
model.fit(X_selected, y)

def extract_features(url):
    return [[
        len(url),
        1 if url.startswith("https") else 0,
        url.count("."),
        1 if "-" in url else 0
    ]]

url = input("Enter Website URL: ")

features = extract_features(url)

prediction = model.predict(features)

if prediction[0] == 1:
    print("Fake Website Detected")
else:
    print("Legitimate Website")
