from pathlib import Path
import json, numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
FIELDS={'tenth':('10th percentage',0,100),'twelfth':('12th percentage',0,100),'cgpa':('CGPA',0,10),'internships':('Internships',0,10),'projects':('Projects',0,20),'technical':('Technical skills',0,100),'communication':('Communication skills',0,100),'aptitude':('Aptitude score',0,100),'coding':('Coding skills',0,100),'certifications':('Certifications',0,20),'backlogs':('Active backlogs',0,20)}
def generate():
    rng=np.random.default_rng(42); n=1500
    d=pd.DataFrame({k:np.round(np.clip(rng.normal(68,15,n),0,100),1) for k in ['tenth','twelfth','technical','communication','aptitude','coding']})
    d['cgpa']=np.round(np.clip(rng.normal(7,1.2,n),0,10),2)
    for k,m in [('internships',2),('projects',3),('certifications',2),('backlogs',1)]: d[k]=np.minimum(rng.poisson(m,n),FIELDS[k][2])
    z=(d.cgpa-7)*.65+(d.technical-68)*.035+(d.communication-68)*.035+(d.coding-68)*.035+(d.aptitude-68)*.025+(d.tenth-68)*.008+(d.twelfth-68)*.01+.3*(d.internships-2)+.18*(d.projects-3)+.1*(d.certifications-2)-.55*(d.backlogs-1)
    d['placed']=rng.binomial(1,1/(1+np.exp(-z)))
    return d[list(FIELDS)+['placed']]
def train():
    path=ROOT/'dataset'/'students.csv'
    if not path.exists(): generate().to_csv(path,index=False)
    d=pd.read_csv(path); X=d[list(FIELDS)]; y=d.placed
    a,b,c,e=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    candidates={'Logistic Regression':(LogisticRegression(max_iter=1000),{'logisticregression__C':[.1,1,10]}),'Decision Tree':(DecisionTreeClassifier(random_state=42),{'decisiontreeclassifier__max_depth':[3,5,8]}),'Random Forest':(RandomForestClassifier(n_estimators=100,random_state=42),{'randomforestclassifier__max_depth':[4,8,None]}),'KNN':(KNeighborsClassifier(),{'kneighborsclassifier__n_neighbors':[5,15,25]}),'SVM':(SVC(probability=True,random_state=42),{'svc__C':[.1,1,10]}),'Naive Bayes':(GaussianNB(),{'gaussiannb__var_smoothing':[1e-9,1e-7]})}
    results=[]; best=None; score=-1
    for name,(est,params) in candidates.items():
        search=GridSearchCV(make_pipeline(SimpleImputer(),StandardScaler(),est),params,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='roc_auc'); search.fit(a,c)
        p=search.predict(b); prob=search.predict_proba(b)[:,1]; fpr,tpr,_=roc_curve(e,prob)
        results.append(dict(name=name,cv=float(search.best_score_),accuracy=accuracy_score(e,p),precision=precision_score(e,p,zero_division=0),recall=recall_score(e,p,zero_division=0),f1=f1_score(e,p),auc=roc_auc_score(e,prob),matrix=confusion_matrix(e,p).tolist(),roc=[fpr.tolist(),tpr.tolist()]))
        if search.best_score_>score: best=search.best_estimator_; score=search.best_score_; winner=name
    joblib.dump(best,ROOT/'models'/'model.joblib')
    imp=permutation_importance(best,b,e,n_repeats=5,random_state=42,scoring='roc_auc')
    groups={k:[{'label':str(i),'rate':float(v.placed.mean()),'n':len(v)} for i,v in d.groupby(pd.cut(d[k],bins=bins,include_lowest=True),observed=True)] for k,bins in [('cgpa',[0,6,7,8,9,10]),('internships',[-1,0,1,2,3,10]),('technical',[0,40,60,80,100])]}
    report=dict(total=len(d),placed=int(y.sum()),winner=winner,models=results,importance=[{'label':FIELDS[k][0],'value':float(v)} for k,v in zip(FIELDS,imp.importances_mean)],groups=groups)
    (ROOT/'models'/'metrics.json').write_text(json.dumps(report,indent=2)); print(winner,score)
if __name__=='__main__': train()
