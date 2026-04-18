# ─────────────────────────────────────────────────────────────────────────────
#  MindLens · train_model.py  (v3)
#  Run: python train_model.py
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd, numpy as np, pickle, json, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.base import BaseEstimator, ClassifierMixin
from model_utils import EnsembleModel

print("="*60); print("  MindLens · Training Pipeline v3"); print("="*60)

df = pd.read_csv('depression_dataset_reddit_cleaned.csv')
print(f"\n✅ Loaded {len(df)} samples | Labels: {df['is_depression'].value_counts().to_dict()}")

POSITIVE = ['happy','grateful','excited','loved','peaceful','joyful','amazing',
            'wonderful','great','awesome','blessed','thankful','proud','motivated',
            'calm','better','hopeful','cheerful','content','pleased','delighted']
NEGATIVE  = ['hopeless','worthless','empty','numb','exhausted','miserable','suicidal',
             'desperate','lonely','guilty','ashamed','failure','depressed','anxious',
             'useless','helpless','trapped','broken','meaningless','pointless']

def augment(text):
    if not isinstance(text, str): return text
    w = text.lower().split()
    dep = sum(1 for x in w if x in NEGATIVE)
    pos = sum(1 for x in w if x in POSITIVE)
    r = text
    r += (' STRONGDEP' * min(dep*3, 9))
    r += (' STRONGPOS' * min(pos*3, 9))
    return r

df['aug'] = df['clean_text'].apply(augment)
print("✅ Feature augmentation applied")

X_train, X_test, y_train, y_test = train_test_split(
    df['aug'], df['is_depression'], test_size=0.2, random_state=42, stratify=df['is_depression'])
print(f"✅ Split: {len(X_train)} train | {len(X_test)} test")

vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), sublinear_tf=True,
                              min_df=2, max_df=0.92, strip_accents='unicode',
                              token_pattern=r'\b[a-zA-Z]{2,}\b')
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)
print(f"✅ TF-IDF: {Xtr.shape[1]} features · ngrams (1–2)")

print("\n🔄 Training Logistic Regression...")
lr = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', solver='saga')
lr.fit(Xtr, y_train)

print("🔄 Training LinearSVC (calibrated)...")
svc = CalibratedClassifierCV(LinearSVC(C=0.8, max_iter=2000, class_weight='balanced'), cv=3)
svc.fit(Xtr, y_train)



model = EnsembleModel(lr, svc)
preds = model.predict(Xte)
proba = model.predict_proba(Xte)[:,1]
acc=accuracy_score(y_test,preds); f1=f1_score(y_test,preds); auc=roc_auc_score(y_test,proba)
print(f"\n📊 Accuracy:{round(acc*100,2)}% F1:{round(f1*100,2)}% AUC:{round(auc*100,2)}%")
print(classification_report(y_test,preds,target_names=['Non-depressed','Depressed']))

with open('model.pkl','wb') as f: pickle.dump(model,f)
with open('tfidf_vectorizer.pkl','wb') as f: pickle.dump(vectorizer,f)
with open('model_stats.json','w') as f:
    json.dump({'accuracy':round(acc*100,2),'f1':round(f1*100,2),'auc':round(auc*100,2),
               'samples':len(df),'features':Xtr.shape[1],'model':'Ensemble LR+SVC v3'},f,indent=2)
print("✅ Saved all files\n🚀 Run: python app.py")
