# coding: utf-8
# =========================================
# UCI Wine Quality (red/white) - 3모델 비교
# Logistic Regression / Naive Bayes / Random Forest
# - 클래스 불균형 대응
# - 표준화 파이프라인
# - 교차검증 + 혼동행렬 + ROC-AUC
# - 파일 내 코멘트(과적합/편향 포인트 표시)
# =========================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42

# ----------------------------
# 1) 데이터 불러오기
# ----------------------------
# UCI에서 받은 두 파일을 같은 폴더에 두고 사용:
#   - winequality-red.csv
#   - winequality-white.csv
# 구분자는 ; 이고, 마지막 컬럼이 quality
def load_wine_quality(path_red="winequality-red.csv", path_white="winequality-white.csv"):
    if not (os.path.exists(path_red) and os.path.exists(path_white)):
        raise FileNotFoundError(
            "winequality-red.csv / winequality-white.csv 파일을 같은 폴더에 두고 실행해줘."
        )
    red = pd.read_csv(path_red, sep=';')
    white = pd.read_csv(path_white, sep=';')
    red["type"] = "red"
    white["type"] = "white"
    df = pd.concat([red, white], axis=0, ignore_index=True)
    return df

df = load_wine_quality()

# ----------------------------
# 2) 타겟 설계 (이진분류)
# ----------------------------
# 품질 7점 이상을 '좋은 와인(1)', 그 미만을 '보통(0)'으로 단순화.
# - 이유: 원본 quality는 3~8(혹은 9) 사이 클래스 불균형이 심함.
# - 다중분류를 그대로 쓰면 소수 클래스 학습이 잘 안 되고 baseline 비교가 어려움.
df["target"] = (df["quality"] >= 7).astype(int)

# 피처/타겟 분리
features = [c for c in df.columns if c not in ["quality", "target"]]
X = df[features].copy()
y = df["target"].copy()

# 원-핫 가능 컬럼: 'type'만 범주형, 나머지는 전부 수치형
num_cols = [c for c in X.columns if c != "type"]
cat_cols = ["type"]

# ----------------------------
# 3) 데이터 분리(계층적) + 불균형 체크
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

print(">> 클래스 분포(학습):", np.bincount(y_train), "(0=보통, 1=좋음)")
print(">> 클래스 분포(테스트):", np.bincount(y_test))
# 코멘트: 1(좋음) 클래스가 상대적으로 적음 -> 정확도만 보면 착시가 생김(편향 위험)

# ----------------------------
# 4) 전처리 파이프라인
# ----------------------------
# - 수치형: 표준화(StandardScaler)
# - 범주형: 원-핫 인코딩 대신 단순 바이너리(white/red -> 0/1)로 바꿔도 되지만,
#   여기선 안전하게 pandas.get_dummies를 ColumnTransformer 없이 처리
#   (sklearn OneHotEncoder를 써도 무방)
X_train_proc = X_train.copy()
X_test_proc  = X_test.copy()

X_train_proc = pd.get_dummies(X_train_proc, columns=cat_cols, drop_first=True)
X_test_proc  = pd.get_dummies(X_test_proc, columns=cat_cols, drop_first=True)

# 열 정렬(원-핫 열 정합)
X_test_proc = X_test_proc.reindex(columns=X_train_proc.columns, fill_value=0)

# 표준화 스케일러(로지스틱/나이브에 유리)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_proc[num_cols + ["type_white"]])
X_test_scaled  = scaler.transform(X_test_proc[num_cols + ["type_white"]])

# ----------------------------
# 5) 모델 정의
# ----------------------------
# (1) 로지스틱 회귀: 불균형 대응 위해 class_weight='balanced'
log_clf = LogisticRegression(
    random_state=RANDOM_STATE, max_iter=2000, class_weight="balanced", n_jobs=None
)

# (2) 가우시안 나이브 베이즈: 연속변수 가정에 맞음(스케일에 민감 X)
#     다만 feature 간 상관 높은 데이터에서 성능이 떨어질 수 있음(나이브 가정 때문)
nb_clf = GaussianNB()

# (3) 랜덤 포레스트: 비선형/상호작용 잘 잡음. 과적합 시 train>test 스코어 갭 ↑
rf_clf = RandomForestClassifier(
    n_estimators=400, max_depth=None, min_samples_leaf=2,
    class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
)

# ----------------------------
# 6) 학습
# ----------------------------
log_clf.fit(X_train_scaled, y_train)
nb_clf.fit(X_train_scaled, y_train)
rf_clf.fit(X_train_proc, y_train)  # 트리기반은 스케일 불필요, 원-핫만 적용된 버전 사용

# ----------------------------
# 7) 평가 함수
# ----------------------------
def evaluate(name, y_true, y_pred, y_proba=None):
    print(f"\n==== {name} ====")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall   :", recall_score(y_true, y_pred, zero_division=0))
    print("F1-score :", f1_score(y_true, y_pred, zero_division=0))
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba)
            print("ROC-AUC  :", auc)
        except Exception:
            pass
    print("\n[Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
    print("\n[Classification Report]\n", classification_report(y_true, y_pred, digits=4))

# ----------------------------
# 8) 예측 + 평가
# ----------------------------
# Logistic
log_pred = log_clf.predict(X_test_scaled)
log_proba = log_clf.predict_proba(X_test_scaled)[:, 1]
evaluate("Logistic Regression", y_test, log_pred, log_proba)

# Naive Bayes
nb_pred = nb_clf.predict(X_test_scaled)
nb_proba = nb_clf.predict_proba(X_test_scaled)[:, 1]
evaluate("Gaussian Naive Bayes", y_test, nb_pred, nb_proba)

# Random Forest
rf_pred = rf_clf.predict(X_test_proc)
rf_proba = rf_clf.predict_proba(X_test_proc)[:, 1]
evaluate("Random Forest", y_test, rf_pred, rf_proba)

# 코멘트: 만약 RandomForest가 Accuracy만 유독 높고 Recall(=재현율, 특히 소수 클래스 1)이 낮으면
# -> 과적합 + 다수 클래스 쏠림(편향)일 가능성 큼. class_weight/leaf 크기/트리 수 조정 필요.

# ----------------------------
# 9) 교차검증(데이터 누수 방지용으로 스케일 포함 파이프라인 예시)
# ----------------------------
def cv_with_pipeline(estimator, use_scaler=True):
    if use_scaler:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", estimator)
        ])
        X_in = X_train_proc[num_cols + ["type_white"]].values  # 숫자 + 바이너리
    else:
        pipe = Pipeline([("clf", estimator)])
        X_in = X_train_proc.values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipe, X_in, y_train, scoring="f1", cv=skf, n_jobs=-1)
    return scores

log_cv = cv_with_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE), use_scaler=True)
nb_cv  = cv_with_pipeline(GaussianNB(), use_scaler=True)
# 트리 기반은 스케일 불필요
rf_cv  = cross_val_score(rf_clf, X_train_proc, y_train, scoring="f1", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1)

print("\n[5-Fold CV F1] Logistic:", np.round(log_cv.mean(), 4), "+/-", np.round(log_cv.std(), 4))
print("[5-Fold CV F1] NaiveBayes:", np.round(nb_cv.mean(), 4), "+/-", np.round(nb_cv.std(), 4))
print("[5-Fold CV F1] RandomForest:", np.round(rf_cv.mean(), 4), "+/-", np.round(rf_cv.std(), 4))

# 코멘트: CV F1 대비 테스트 F1이 확 떨어지면 -> 데이터에 과적합되었거나,
# 데이터 분할 운에 따른 분산이 큼. 특히 소수 클래스 적으면 Fold별 편차 커짐.

# ----------------------------
# 10) 랜덤 포레스트 피처 중요도(설명)
# ----------------------------
importances = pd.Series(rf_clf.feature_importances_, index=X_train_proc.columns).sort_values(ascending=False)
print("\n[Top-10 Feature Importances (RF)]\n", importances.head(10))

# 코멘트:
# - 랜덤 포레스트 feature_importances_가 특정 몇 개 변수에만 과도하게 쏠리면
#   그 변수에 의존한 분기가 많다는 뜻. max_depth를 낮추거나 min_samples_leaf를 키워 일반화 유도.
# - 로지스틱 회귀는 계수(sign/크기)로 방향성과 스케일 표준화 후의 상대적 영향 해석 가능.
# - 나이브 베이즈는 조건부 독립 가정이라 상관 높은 변수들이 많으면 한쪽 클래스 확률을 과대추정(=편향)할 수 있음.

# ----------------------------
# 11) 간단한 과적합 체크(Train vs Test 성능 차)
# ----------------------------
def quick_gap_check(name, model, Xtr, ytr, Xte, yte):
    # F1 기준으로 간단 비교
    tr_pred = model.predict(Xtr)
    te_pred = model.predict(Xte)
    tr_f1 = f1_score(ytr, tr_pred)
    te_f1 = f1_score(yte, te_pred)
    print(f"\n[{name}] Train F1={tr_f1:.4f} / Test F1={te_f1:.4f} / Gap={tr_f1 - te_f1:+.4f}")
    # 코멘트: Gap이 +0.1 이상으로 크면 과적합 의심 -> 규제(로지스틱 C↓), 
    #   랜덤포레스트는 깊이/리프/트리 수 조정, 데이터 증강/언더샘플링/오버샘플링 고려.

quick_gap_check("Logistic", log_clf, X_train_scaled, y_train, X_test_scaled, y_test)
quick_gap_check("NaiveBayes", nb_clf, X_train_scaled, y_train, X_test_scaled, y_test)
quick_gap_check("RandomForest", rf_clf, X_train_proc, y_train, X_test_proc, y_test)

# ----------------------------
# 12) 추가 팁 (실무 튜닝 가이드)
# ----------------------------
# - 클래스 불균형 완화:
#   1) threshold 조절(ROC 곡선 보고 F1/Recall 최대점으로 컷오프 이동)
#   2) class_weight(이미 적용), 혹은 RandomUnder/OverSampler(SMOTE 등)
# - 로지스틱: C를 줄이면 규제가 강해져 과적합↓, 해석력↑.
# - RF: max_depth, min_samples_leaf 키우면 일반화↑. n_estimators 늘리면 분산↓(시간↑).
# - NB: 변수 상관성 높으면 성능↓. PCA 같은 차원축소로 상관 완화 시도 가능.
