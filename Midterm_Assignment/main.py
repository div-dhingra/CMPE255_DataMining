"""Run an auditable multi-agent Titanic experiment. Default mode is real Gemini."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import urllib.request
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from agents.core import AgentTeam, ROOT
from agents import tools as t

URL='https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str)+'\n')


def get_data(path):
    if path: return Path(path)
    local=ROOT/'_private'/'titanic.csv'
    if local.exists(): return local
    local=ROOT/'data'/'titanic.csv'
    if not local.exists():
        print('Downloading public Titanic CSV mirror...',flush=True)
        with urllib.request.urlopen(URL,timeout=30) as response: local.write_bytes(response.read())
    return local


def require(decision, action):
    if decision['action']!=action: raise RuntimeError('Agent stopped workflow: '+decision['rationale'])


def charts(train, rows, scores, out, emphasis):
    fig,ax=plt.subplots(figsize=(8,4))
    if emphasis=='missingness':
        train[t.EXTENDED].isna().mean().mul(100).sort_values().plot.barh(ax=ax)
        ax.set(xlabel='Missing values (%)',title='Training-only missingness')
    else:
        train.groupby(['Pclass','Sex'])[t.TARGET].mean().unstack().plot.bar(ax=ax)
        ax.set(ylabel='Survival proportion',title='Training-only survival by class and sex',ylim=(0,1))
    fig.tight_layout(); fig.savefig(out/'eda.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar([r['model'] for r in rows],[r[t.PRIMARY+'_mean'] for r in rows],yerr=[r[t.PRIMARY+'_std'] for r in rows],capsize=4)
    ax.set(title='5-fold training CV: mean ± fold SD',ylabel='Balanced accuracy',ylim=(0,1)); ax.tick_params(axis='x',rotation=15)
    fig.tight_layout(); fig.savefig(out/'cv_comparison.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); cm=np.array(scores['selected']['confusion_matrix']); im=ax.imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual',title='Locked-model evaluation confusion matrix'); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=160); plt.close(fig)


def report(out, manifest, rows, scores, reporting):
    lines=['# Experiment report','',f"Mode: **{manifest['mode']}** — {manifest['evaluation_scope']}", '',f"Training rows: {manifest['train_rows']}; evaluation rows: {manifest['evaluation_rows']}. Primary selection metric: balanced accuracy. Locked model: **{manifest['winner']}**.",'', '## Development cross-validation (mean ± fold SD)','', '| Model | '+ ' | '.join(t.METRICS)+' |','|---|'+'---:|'*len(t.METRICS)]
    for r in rows: lines.append('| '+r['model']+' | '+' | '.join(f"{r[m+'_mean']:.3f} ± {r[m+'_std']:.3f}" for m in t.METRICS)+' |')
    lines += ['', '## Locked evaluation','', '| Model | '+' | '.join(t.METRICS)+' |','|---|'+'---:|'*len(t.METRICS)]
    for key,result in scores.items(): lines.append('| '+key+' ('+result['model']+') | '+' | '.join(f"{result['metrics'][m]:.3f}" for m in t.METRICS)+' |')
    lines += ['', '## Safeguards and limitations','', 'No test-set model selection or threshold tuning. The baseline and selected pipeline were refit on training data and evaluated once. All preprocessing was fold-local. Row-level stratification does not isolate family or ticket groups; these dependencies may inflate estimates. The historical dataset is small, nonrepresentative and not causal; no external validation is claimed. Precision is defined as zero when no positives are predicted. Fold SD is not a confidence interval.', '', '## Reporting agent decision','',reporting['rationale'],'', 'See `agent_trace.jsonl`, `audit.json`, `model_lock.json`, `cv_metrics.json`, `evaluation.json` and the PNG charts for evidence.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def run(args):
    out=ROOT/'artifacts'/args.mode
    out.mkdir(parents=True,exist_ok=True)
    # Fail closed on completed or attempted final evaluation; do not erase the marker.
    if args.mode=='gemini' and (out/'evaluation_started.json').exists():
        raise RuntimeError('Final evaluation already started. Do not reuse the holdout for tuning. See README.')
    if (out/'agent_trace.jsonl').exists(): (out/'agent_trace.jsonl').unlink()
    team=AgentTeam(args.mode,out)
    path=get_data(args.data); raw=t.read_data(path); dev,final=t.split_data(raw)
    if args.mode=='offline':
        train,eval_set=train_test_split(dev,test_size=.2,stratify=dev[t.TARGET],random_state=73)
        scope='Offline deterministic smoke run on an inner development split; final holdout untouched; no Gemini API calls.'
    else:
        train,eval_set=dev,final
        scope='Gemini-directed experiment with reserved outer 20% holdout.'
    # Only row IDs (not features/labels) are used to verify the boundary before lock.
    split={'full_rows':len(raw),'development_rows':len(dev),'reserved_outer_rows':len(final),'train_rows':len(train),'evaluation_rows':len(eval_set),
           'development_ids_sha256':t.digest_ids(dev),'outer_ids_sha256':t.digest_ids(final),'train_ids_sha256':t.digest_ids(train),'evaluation_ids_sha256':t.digest_ids(eval_set),
           'outer_seed':t.SEED,'inner_seed':73 if args.mode=='offline' else None,'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    write(out/'split_manifest.json',split)
    require(team.ask('Supervisor','planning',{'objective':'predict Titanic survival from pre-outcome passenger information','primary':t.PRIMARY,'split': 'fixed stratified 80/20 outer split','mode':args.mode},['proceed','stop'],'proceed','Approve fixed scientific contract.'),'proceed')
    p=t.profile(train); write(out/'training_profile.json',p)
    require(team.ask('Data','data-profiling',p,['accept','stop'],'accept','Validate training data.'),'accept')
    eda=team.ask('EDA','exploratory-analysis',p,['missingness','subgroups'],'missingness','Select training-only visualization emphasis.')['action']
    imputation=team.ask('Preprocessing','preprocessing',p,['median','mean'],'median','Select numeric imputation.')['action']
    features=t.feature_set(team.ask('Feature engineering','feature-engineering',p,['core','extended'],'extended','Select feature policy.')['action'])
    suite=team.ask('Modeling','model-selection',{'training_profile':p,'features':features,'primary':t.PRIMARY},['all','linear_and_forest'],'all','Select candidate suite before CV.')['action']
    models=t.MODELS if suite=='all' else t.MODELS[:3]
    rows=t.cv_compare(train,features,imputation,models); write(out/'cv_metrics.json',rows)
    winner=t.choose_winner(rows)
    checks=t.audit(train,eval_set.index,features,imputation,rows,winner)
    write(out/'audit.json',{'checks':checks,'all_passed':all(checks.values()),'known_limitations':['row-level split may share family/ticket groups','feature allowlist is not proof of absence of every proxy']})
    if not all(checks.values()): raise RuntimeError('Deterministic audit failed.')
    require(team.ask('Independent critic','leakage-audit',{'checks':checks,'features':features,'imputation':imputation,'winner':winner,'cv':rows,'limitations':'row-level stratification; related passengers may cross splits'},['go','stop'],'go','Independently audit before holdout access.'),'go')
    lock={'winner':winner,'features':features,'imputation':imputation,'models':models,'primary':t.PRIMARY,'seed':t.SEED,'threshold':0.5,'training_ids_sha256':t.digest_ids(train)}
    write(out/'model_lock.json',lock)
    require(team.ask('Evaluation','holdout-evaluation',{'lock':lock,'checks':checks,'critic':'go'},['release','stop'],'release','Authorize only the locked winner and fixed baseline.'),'release')
    # Marker precedes scoring, even if process is interrupted.
    if args.mode=='gemini':
        with (out/'evaluation_started.json').open('x') as f: json.dump({'lock_sha256':hashlib.sha256((out/'model_lock.json').read_bytes()).hexdigest()},f)
    scores={}
    for key,name in [('selected',winner),('baseline','dummy')]:
        metrics,cm=t.score_locked(train,eval_set,features,imputation,name)
        scores[key]={'model':name,'metrics':metrics,'confusion_matrix':cm}
    write(out/'evaluation.json',scores)
    manifest={**split,**lock,'mode':args.mode,'evaluation_scope':scope,'gemini_model':team.model,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'matplotlib':matplotlib.__version__}
    write(out/'run_manifest.json',manifest)
    charts(train,rows,scores,out,eda)
    # Reporting is after the lock and cannot trigger re-training. Numeric results already persisted.
    try:
        decision=team.ask('Reporting','reporting',{'cv':rows,'evaluation':scores,'mode':args.mode},['concise','detailed'],'detailed','Summarize results, without tuning or changing them.')
    except Exception as exc:
        decision={'action':'concise','rationale':'Reporting agent failed; deterministic report generated from already saved metrics. No holdout rerun.'}
        print(f'Reporting agent failed ({type(exc).__name__}); retaining results.',file=sys.stderr)
        write(out/'reporting_error.json',{'error_type':type(exc).__name__})
    report(out,manifest,rows,scores,decision)
    print(f'Complete: {out.relative_to(ROOT)} / {winner} / balanced accuracy {scores["selected"]["metrics"][t.PRIMARY]:.3f}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['gemini','offline'],default='gemini')
    parser.add_argument('--data',help='Path to labeled 891-row Titanic CSV; default local private copy or public mirror.')
    run(parser.parse_args())
