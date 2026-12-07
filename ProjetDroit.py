import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv("HR-Employee-Attrition.csv")
df.head()
df.shape
df.info()
print("Valeurs manquantes: ", df.isnull().sum())
print("Nombre de doublons: ", df.duplicated().sum())
print(df["Attrition"].value_counts())

from sklearn.model_selection import train_test_split

df = df.drop(columns=["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"])

x = df.drop("Attrition", axis=1)
y = df["Attrition"]

x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.40, random_state = 42, stratify = y)
x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.50, random_state = 42, stratify = y_temp)

print("Train :", x_train.shape, y_train.shape)
print("Validation :", x_val.shape, y_val.shape)
print("Test :", x_test.shape, y_test.shape)

num_cols = x_train.select_dtypes(include=np.number).columns
cat_cols = x_train.select_dtypes(exclude=np.number).columns

print("Variables numériques :", list(num_cols))
print("Variables catégorielles :", list(cat_cols))

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer([("num", StandardScaler(), num_cols),("cat", OneHotEncoder(handle_unknown = "ignore"), cat_cols)])
x_train_prep = preprocessor.fit_transform(x_train)

x_val_prep = preprocessor.transform(x_val)
x_test_prep = preprocessor.transform(x_test)

print("Dimensions avant :", x_train.shape)
print("Dimensions après :", x_train_prep.shape)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators = 100, random_state = 42, class_weight = "balanced")
model.fit(x_train_prep, y_train)

y_val_pred = model.predict(x_val_prep)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt

print("Accuracy :", accuracy_score(y_val, y_val_pred))
print("Precision :", precision_score(y_val, y_val_pred, pos_label="Yes"))
print("Recall :", recall_score(y_val, y_val_pred, pos_label="Yes"))
print("F1-score :", f1_score(y_val, y_val_pred, pos_label="Yes"))


print("\nMatrice de confusion :")
print(confusion_matrix(y_val, y_val_pred))

print("\nRapport de classification :")
print(classification_report(y_val, y_val_pred))

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight="balanced"
)

model.fit(x_train_prep, y_train)

y_val_pred = model.predict(x_val_prep)

print("Accuracy :", accuracy_score(y_val, y_val_pred))
print("Precision :", precision_score(y_val, y_val_pred, pos_label="Yes"))
print("Recall :", recall_score(y_val, y_val_pred, pos_label="Yes"))
print("F1-score :", f1_score(y_val, y_val_pred, pos_label="Yes"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score

score_f1 = make_scorer(f1_score, pos_label="Yes")

parametres = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4, 6],
    "max_features": ["sqrt", "log2"],
    "class_weight": ["balanced", "balanced_subsample"]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

recherche = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    parametres,
    n_iter=30,
    scoring=score_f1,
    cv=cv,
    random_state=42,
    n_jobs=-1,
    error_score="raise"
)

recherche.fit(x_train_prep, y_train)


model = recherche.best_estimator_

print("Meilleur score F1 :", recherche.best_score_)
print("Meilleurs paramètres :", recherche.best_params_)

y_val_pred = model.predict(x_val_prep)

print("Accuracy :", accuracy_score(y_val, y_val_pred))
print("Precision :", precision_score(y_val, y_val_pred, pos_label="Yes"))
print("Recall :", recall_score(y_val, y_val_pred, pos_label="Yes"))
print("F1-score :", f1_score(y_val, y_val_pred, pos_label="Yes"))

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

indice_yes = list(model.classes_).index("Yes")
proba = model.predict_proba(x_val_prep)[:, indice_yes]

for seuil in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:

    y_pred = np.where(proba >= seuil, "Yes", "No")

    precision = precision_score(y_val, y_pred, pos_label="Yes")
    recall = recall_score(y_val, y_pred, pos_label="Yes")
    f1 = f1_score(y_val, y_pred, pos_label="Yes")

    print("\nSeuil :", seuil)
    print("Precision :", round(precision, 3))
    print("Recall :", round(recall, 3))
    print("F1-score :", round(f1, 3))

seuils = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
precision = [0.175, 0.201, 0.235, 0.3, 0.368, 0.403, 0.511]
recall = [1.0, 0.979, 0.917, 0.875, 0.729, 0.604, 0.5]
f1 = [0.297, 0.333, 0.374, 0.447, 0.49, 0.483, 0.505]

plt.plot(seuils, precision, marker="o", label="Precision")
plt.plot(seuils, recall, marker="o", label="Recall")
plt.plot(seuils, f1, marker="o", label="F1-score")

plt.xlabel("Seuil")
plt.ylabel("Score")
plt.title("Comparaison des performances selon le seuil")
plt.legend()
plt.grid()
plt.show()

y_test_pred = model.predict(x_test_prep)

print("Accuracy :", accuracy_score(y_test, y_test_pred))
print("Precision :", precision_score(y_test, y_test_pred, pos_label="Yes"))
print("Recall :", recall_score(y_test, y_test_pred, pos_label="Yes"))
print("F1-score :", f1_score(y_test, y_test_pred, pos_label="Yes"))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_test_pred))

import shap
import lime
import lime.lime_tabular

feature_names = preprocessor.get_feature_names_out()

x_train_array = (
    x_train_prep.toarray()
    if hasattr(x_train_prep, "toarray")
    else np.asarray(x_train_prep)
)

x_test_array = (
    x_test_prep.toarray()
    if hasattr(x_test_prep, "toarray")
    else np.asarray(x_test_prep)
)

print("Nombre de variables :", len(feature_names))
print("Train :", x_train_array.shape)
print("Test :", x_test_array.shape)

explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=x_train_array,
    feature_names=list(feature_names),
    class_names=["No", "Yes"],
    mode="classification"
)

i = 0

explication = explainer.explain_instance(
    x_test_array[i],
    model.predict_proba,
    num_features=10
)
explication.show_in_notebook(show_table=True)

y_test_pred = model.predict(x_test_prep)

indices = np.where(y_test_pred == "Yes")[0]

print("Employés prédits comme partants :", len(indices))

shap_importance = np.abs(valeurs_yes).mean(axis=0)

importance_df = pd.DataFrame({
    "Variable": feature_names,
    "Importance SHAP": shap_importance
})

importance_df = importance_df.sort_values(
    by="Importance SHAP",
    ascending=False
)

display(importance_df.head(10))


