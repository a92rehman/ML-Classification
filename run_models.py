"""Run all 12 models and save results to results/model_results.json"""
import sys, os, json, warnings, time
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from utils.helpers import *
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Load and preprocess
df_raw = load_data()
df = preprocess_data(df_raw)
X_train, X_test, y_train, y_test = split_data(df, scale=False)
X_full = df[FEATURE_COLS]
y_full = df[TARGET_COL]
X_train_s, X_test_s, y_train_s, y_test_s, scaler = split_data(df, scale=True)
X_full_s = pd.DataFrame(scaler.transform(X_full), columns=FEATURE_COLS)

results = {}

# 1. Logistic Regression
t0 = time.time()
lr = LogisticRegression(random_state=42, max_iter=1000, C=1, penalty='l2', solver='liblinear')
lr.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(lr, X_test_s, y_test_s, 'Logistic Regression',
    cv_model=LogisticRegression(random_state=42, max_iter=1000, C=1, penalty='l2', solver='liblinear'),
    X_full=X_full_s, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Logistic Regression'] = m
print(f"1. Logistic Regression: {m['accuracy']}")

# 2. Naive Bayes
t0 = time.time()
nb = GaussianNB()
nb.fit(X_train, y_train)
m, _, _ = evaluate_model(nb, X_test, y_test, 'Naive Bayes',
    cv_model=GaussianNB(), X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Naive Bayes'] = m
print(f"2. Naive Bayes: {m['accuracy']}")

# 3. LDA
t0 = time.time()
lda = LinearDiscriminantAnalysis()
lda.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(lda, X_test_s, y_test_s, 'Linear Discriminant Analysis',
    cv_model=LinearDiscriminantAnalysis(), X_full=X_full_s, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Linear Discriminant Analysis'] = m
print(f"3. LDA: {m['accuracy']}")

# 4. Decision Tree
t0 = time.time()
dt = DecisionTreeClassifier(random_state=42, max_depth=5, criterion='gini', min_samples_split=5, min_samples_leaf=2)
dt.fit(X_train, y_train)
m, _, _ = evaluate_model(dt, X_test, y_test, 'Decision Tree',
    cv_model=DecisionTreeClassifier(random_state=42, max_depth=5), X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Decision Tree'] = m
print(f"4. Decision Tree: {m['accuracy']}")

# 5. Random Forest
t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, max_features='sqrt')
rf.fit(X_train, y_train)
m, _, _ = evaluate_model(rf, X_test, y_test, 'Random Forest',
    cv_model=RandomForestClassifier(n_estimators=100, random_state=42), X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Random Forest'] = m
print(f"5. Random Forest: {m['accuracy']}")

# 6. Gradient Boosting
t0 = time.time()
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', learning_rate=0.1, max_depth=5)
xgb.fit(X_train, y_train)
m, _, _ = evaluate_model(xgb, X_test, y_test, 'Gradient Boosting',
    cv_model=XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'), X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Gradient Boosting'] = m
print(f"6. Gradient Boosting: {m['accuracy']}")

# 7. AdaBoost
t0 = time.time()
ada = AdaBoostClassifier(n_estimators=100, random_state=42, learning_rate=0.1)
ada.fit(X_train, y_train)
m, _, _ = evaluate_model(ada, X_test, y_test, 'AdaBoost',
    cv_model=AdaBoostClassifier(n_estimators=100, random_state=42), X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['AdaBoost'] = m
print(f"7. AdaBoost: {m['accuracy']}")

# 8. KNN
t0 = time.time()
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(knn, X_test_s, y_test_s, 'K-Nearest Neighbors',
    cv_model=Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=5, weights='distance'))]),
    X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['K-Nearest Neighbors'] = m
print(f"8. KNN: {m['accuracy']}")

# 9. SVM
t0 = time.time()
svm = SVC(random_state=42, probability=True, C=10, kernel='rbf', gamma='scale')
svm.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(svm, X_test_s, y_test_s, 'Support Vector Machine',
    cv_model=Pipeline([('scaler', StandardScaler()), ('svc', SVC(random_state=42, probability=True, C=10, kernel='rbf'))]),
    X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Support Vector Machine'] = m
print(f"9. SVM: {m['accuracy']}")

# 10. Neural Network (sklearn MLPClassifier for results generation; notebook uses Keras)
t0 = time.time()
from sklearn.neural_network import MLPClassifier
mlp = MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation='relu', solver='adam',
                    max_iter=500, random_state=42, early_stopping=True, validation_fraction=0.2)
mlp.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(mlp, X_test_s, y_test_s, 'Neural Network',
    cv_model=Pipeline([('scaler', StandardScaler()), ('mlp', MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation='relu', solver='adam', max_iter=500, random_state=42, early_stopping=True))]),
    X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Neural Network'] = m
print(f"10. Neural Network: {m['accuracy']}")

# 11. Voting Classifier
t0 = time.time()
est_v = [
    ('lr', LogisticRegression(random_state=42, max_iter=1000)),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('svc', SVC(random_state=42, probability=True)),
    ('gb', GradientBoostingClassifier(random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]
vc = VotingClassifier(estimators=est_v, voting='soft')
vc.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(vc, X_test_s, y_test_s, 'Voting Classifier',
    cv_model=Pipeline([('scaler', StandardScaler()), ('vc', VotingClassifier(estimators=est_v, voting='soft'))]),
    X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Voting Classifier'] = m
print(f"11. Voting Classifier: {m['accuracy']}")

# 12. Stacking Classifier
t0 = time.time()
base_est = [
    ('lr', LogisticRegression(random_state=42, max_iter=1000)),
    ('dt', DecisionTreeClassifier(random_state=42, max_depth=5)),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('svc', SVC(random_state=42, probability=True)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]
sc = StackingClassifier(estimators=base_est, final_estimator=LogisticRegression(random_state=42), cv=5)
sc.fit(X_train_s, y_train_s)
m, _, _ = evaluate_model(sc, X_test_s, y_test_s, 'Stacking Classifier',
    cv_model=Pipeline([('scaler', StandardScaler()), ('sc', StackingClassifier(estimators=base_est, final_estimator=LogisticRegression(random_state=42), cv=5))]),
    X_full=X_full, y_full=y_full)
m['training_time'] = round(time.time() - t0, 4)
results['Stacking Classifier'] = m
print(f"12. Stacking Classifier: {m['accuracy']}")

# Save
with open('results/model_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nAll {len(results)} models saved to results/model_results.json")
