import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

def accuracy(preds, labels):
    return (preds == labels).mean()

def macro_prf(preds, labels):
    p = precision_score(labels, preds, average='macro', zero_division=0)
    r = recall_score(labels, preds, average='macro', zero_division=0)
    f = f1_score(labels, preds, average='macro', zero_division=0)
    return p, r, f
