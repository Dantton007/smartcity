import numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,roc_auc_score,roc_curve


def calcular(y,p,classes,prob=None):
    ids=np.arange(len(classes))
    pr,re,f,_=precision_recall_fscore_support(y,p,labels=ids,zero_division=0)
    m={'accuracy':float(accuracy_score(y,p)),'f1_macro':float(f.mean()),'precision_macro':float(pr.mean()),'recall_macro':float(re.mean()),'classes':{c:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f[i])} for i,c in enumerate(classes)},'matriz':confusion_matrix(y,p,labels=ids).tolist()}
    if prob is not None and len(classes)==2 and len(np.unique(y))==2:
        fpr,tpr,_=roc_curve(y,prob); m.update(auc=float(roc_auc_score(y,prob)),roc={'fpr':fpr.tolist(),'tpr':tpr.tolist()})
    return m


def subgrupos(y,p,grupos,classes):
    return {str(g):{'n':int(sum(grupos==g)),**calcular(np.asarray(y)[grupos==g],np.asarray(p)[grupos==g],classes)} for g in np.unique(grupos)}
