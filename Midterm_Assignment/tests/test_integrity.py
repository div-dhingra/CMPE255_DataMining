import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from agents import tools as t
from agents.core import AgentTeam
from main import require


def sample():
    n=100
    return pd.DataFrame({'Pclass':[1,3]*50,'Sex':['female','male']*50,'Age':[20.,40.,np.nan,30.]*25,
                         'Fare':np.arange(n)+1.,'Embarked':['S','C']*50,'SibSp':[0,1]*50,'Parch':[0]*n,
                         'Survived':[0,0,1,1]*25},index=range(1,n+1))


def test_stratification_and_disjoint_ids():
    df=sample(); dev,test=t.split_data(df)
    assert len(dev)==80 and len(test)==20
    assert not set(dev.index)&set(test.index)
    assert dev.Survived.mean()==test.Survived.mean()==.5


@pytest.mark.parametrize('bad',['Survived','PassengerId','alive','boat','body','Ticket','Name','Cabin','unexpected'])
def test_reject_leakage_columns(bad):
    with pytest.raises(ValueError): t.build_pipeline('logistic',t.BASE+[bad])


def test_preprocessing_fits_only_supplied_train():
    df=sample(); train=df.iloc[:60].copy(); test=df.iloc[60:].copy(); test['Age']=999999
    p=t.build_pipeline('logistic',t.EXTENDED)
    assert isinstance(p,Pipeline)
    p.fit(train[t.EXTENDED],train[t.TARGET]); p.predict(test[t.EXTENDED])
    imputer=p.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute']
    assert imputer.statistics_[0]==train.Age.median()
    assert imputer.statistics_[0]!=pd.concat([train,test]).Age.median()


def test_invalid_policy_fails():
    with pytest.raises(ValueError): t.feature_set('all_columns')
    with pytest.raises(ValueError): t.build_pipeline('logistic',t.BASE,'global_mean')


def test_cv_must_include_baseline():
    with pytest.raises(ValueError): t.cv_compare(sample(),t.BASE,'median',['logistic','random_forest','gradient_boosting'])


def test_model_selection_uses_primary_not_accuracy_or_holdout():
    rows=[{'model':'dummy','balanced_accuracy_mean':.5}, {'model':'logistic','balanced_accuracy_mean':.8,'accuracy_mean':.5},
          {'model':'random_forest','balanced_accuracy_mean':.7,'accuracy_mean':.99}]
    assert t.choose_winner(rows)=='logistic'


def test_stop_verdict_blocks_execution():
    with pytest.raises(RuntimeError): require({'action':'stop','rationale':'leakage'},'go')


def test_offline_agent_records_skill_and_mode(tmp_path):
    team=AgentTeam('offline',tmp_path)
    assert team.ask('Critic','leakage-audit',{},['go','stop'],'stop','Audit')['action']=='stop'
    record=json.loads((tmp_path/'agent_trace.jsonl').read_text())
    assert record['mode']=='offline' and record['model'] is None and len(record['skill_sha256'])==64


def test_audit_detects_overlap_and_wrong_winner():
    df=sample(); rows=[{'model':m,**{metric+'_mean':v for metric in t.METRICS}} for m,v in [('dummy',.5),('logistic',.8),('random_forest',.7)]]
    checks=t.audit(df,[df.index[0]],t.BASE,'median',rows,'random_forest')
    assert not checks['disjoint_ids'] and not checks['cv_winner_fixed']


def test_gemini_requires_key(monkeypatch,tmp_path):
    from agents import core
    monkeypatch.setattr(core,'ROOT',tmp_path)
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    with pytest.raises(RuntimeError,match='GEMINI_API_KEY'): AgentTeam('gemini',tmp_path)
