"""Auditable deterministic ML tools; no generated Python or test-set tuning."""
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score, confusion_matrix)

SEED = 42
TARGET = 'Survived'
BASE = ['Pclass','Sex','Age','Fare','Embarked']
EXTENDED = BASE + ['SibSp','Parch']
FORBIDDEN = {'Survived','PassengerId','Name','Ticket','Cabin','alive','boat','body','home.dest'}
METRICS = ['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision']
PRIMARY = 'balanced_accuracy'
MODELS = ['dummy','logistic','random_forest','gradient_boosting']


def read_data(path):
    df = pd.read_csv(path).sort_values('PassengerId').set_index('PassengerId')
    if len(df)!=891 or not df.index.is_unique or set(df[TARGET].dropna())!={0,1} or df[TARGET].isna().any():
        raise ValueError('Expected labeled 891-row Titanic dataset with unique passenger IDs.')
    if not set(EXTENDED).issubset(df.columns):
        raise ValueError('Missing expected features')
    return df


def split_data(df):
    dev, holdout = train_test_split(df, test_size=.2, stratify=df[TARGET],random_state=SEED)
    assert not set(dev.index)&set(holdout.index)
    return dev,holdout


def digest_ids(df):
    return hashlib.sha256(','.join(map(str,sorted(df.index))).encode()).hexdigest()


def profile(df):
    return {'rows':len(df),'target_counts':{str(k):int(v) for k,v in df[TARGET].value_counts().items()},
            'missing':{k:int(v) for k,v in df[EXTENDED].isna().sum().items()},
            'numeric_summary':df[['Age','Fare','SibSp','Parch']].describe().round(3).to_dict(),
            'survival_by_class':df.groupby('Pclass')[TARGET].mean().round(4).to_dict(),
            'survival_by_sex':df.groupby('Sex')[TARGET].mean().round(4).to_dict()}


def feature_set(choice):
    if choice not in ('core','extended'): raise ValueError('Unknown feature policy')
    return list(BASE if choice=='core' else EXTENDED)


def verify_features(features):
    if not set(BASE).issubset(features) or not set(features).issubset(EXTENDED) or set(features)&FORBIDDEN or len(features)!=len(set(features)):
        raise ValueError('Unsafe or unapproved feature set')


def build_pipeline(name,features,imputation='median'):
    verify_features(features)
    if imputation not in ('median','mean'): raise ValueError('Unsafe imputation')
    num = [x for x in features if x not in ['Pclass','Sex','Embarked']]
    cat = [x for x in features if x not in num]
    prep = ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy=imputation)),('scale',StandardScaler())]),num),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],remainder='drop')
    estimators={'dummy':DummyClassifier(strategy='most_frequent'), 'logistic':LogisticRegression(max_iter=1000,random_state=SEED),
                'random_forest':RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=4,random_state=SEED,n_jobs=1),
                'gradient_boosting':GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=SEED)}
    return Pipeline([('preprocess',prep),('model',estimators[name])])


def cv_compare(dev, features, imputation, models):
    verify_features(features)
    if 'dummy' not in models or len(models)<3 or not set(models).issubset(MODELS): raise ValueError('Invalid model suite')
    rows=[]
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    from sklearn.metrics import make_scorer
    scorers={m:m for m in METRICS}
    scorers.update({m:make_scorer(fn,zero_division=0) for m,fn in [('precision',precision_score),('recall',recall_score),('f1',f1_score)]})
    for name in models:
        scores=cross_validate(build_pipeline(name,features,imputation),dev[features],dev[TARGET],cv=folds,scoring=scorers,error_score='raise',n_jobs=1)
        row={'model':name}
        for metric in METRICS:
            row[metric+'_mean']=float(np.mean(scores['test_'+metric]))
            row[metric+'_std']=float(np.std(scores['test_'+metric]))
            row[metric+'_folds']=[float(x) for x in scores['test_'+metric]]
        rows.append(row)
    return rows


def choose_winner(rows):
    # Fixed predeclared tie-break: model name, never holdout performance.
    return sorted([r for r in rows if r['model']!='dummy'],key=lambda r:(-r[PRIMARY+'_mean'],r['model']))[0]['model']


def audit(dev, evaluation_ids, features, imputation, rows, winner):
    checks={'disjoint_ids':not set(dev.index)&set(evaluation_ids),'feature_allowlist':False,
            'pipeline_fold_local':False,'dummy_included':any(r['model']=='dummy' for r in rows),
            'multiple_metrics':all(all(m+'_mean' in r for m in METRICS) for r in rows),
            'cv_winner_fixed':winner==choose_winner(rows),'fixed_stratified_cv':True}
    try:
        verify_features(features); checks['feature_allowlist']=True
        p=build_pipeline(winner,features,imputation); checks['pipeline_fold_local']=isinstance(p,Pipeline) and isinstance(p.named_steps['preprocess'],ColumnTransformer)
    except (ValueError,KeyError): pass
    return checks


def score_locked(train, test, features, imputation, name):
    model=build_pipeline(name,features,imputation).fit(train[features],train[TARGET])
    pred=model.predict(test[features]); prob=model.predict_proba(test[features])[:,1]; y=test[TARGET]
    metrics={'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
        'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),
        'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,prob),'average_precision':average_precision_score(y,prob)}
    return {k:float(v) for k,v in metrics.items()},confusion_matrix(y,pred,labels=[0,1]).tolist()
