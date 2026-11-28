from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.pipeline import Pipeline
import joblib
BASE=Path(__file__).resolve().parent
OUT=BASE/'resultados'; OUT.mkdir(exist_ok=True)

def evaluar(m,X,y):
    p=m.predict(X); prob=m.predict_proba(X)[:,1]; tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(Exactitud=accuracy_score(y,p),Precisión=precision_score(y,p,zero_division=0),Sensibilidad=recall_score(y,p,zero_division=0),Especificidad=tn/(tn+fp),F1=f1_score(y,p,zero_division=0),ROC_AUC=roc_auc_score(y,prob),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def guardar(fig,n):
    fig.tight_layout(); fig.savefig(OUT/(n+'.png'),dpi=180); plt.close(fig)

def graficos(m,X,y):
    fig,ax=plt.subplots(1,2,figsize=(9,4)); ConfusionMatrixDisplay.from_estimator(m,X,y,display_labels=['0','1'],cmap='Blues',colorbar=False,ax=ax[0]); ax[0].set_title('Matriz de confusión · prueba'); RocCurveDisplay.from_estimator(m,X,y,ax=ax[1]); ax[1].plot([0,1],[0,1],'--',color='gray'); ax[1].set_title('Curva ROC · prueba'); guardar(fig,'evaluacion')
    pd.DataFrame({'real':y,'predicho':m.predict(X),'score_clase_1':m.predict_proba(X)[:,1]}).to_csv(OUT/'predicciones.csv',index=False)

def conteo(y): return {str(k):int(v) for k,v in y.value_counts().sort_index().items()}
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def ejecutar():
    df=pd.read_csv(BASE/'ai4i2020.csv'); cols=['Type','Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']; X=df[cols]; y=df['Machine failure']
    assert not df.isna().any().any() and df.UDI.is_unique
    tr,te,yr,yt=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    # Balanceo por pesos inversos a frecuencia; no genera categorías artificiales.
    pre=ColumnTransformer([('tipo',OneHotEncoder(categories=[['L','M','H']],drop='first',handle_unknown='error',sparse_output=False),['Type']),('num','passthrough',cols[1:])],verbose_feature_names_out=False)
    pipe=Pipeline([('prep',pre),('arbol',DecisionTreeClassifier(random_state=42,class_weight='balanced',min_samples_leaf=15))])
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    busqueda=GridSearchCV(pipe,{'arbol__max_depth':[2,3,4,5,6]},scoring='f1',cv=cv,refit=True); busqueda.fit(tr,yr); m=busqueda.best_estimator_
    arbol=m.named_steps['arbol']; nombres=list(m.named_steps['prep'].get_feature_names_out()); fig,ax=plt.subplots(figsize=(11,5.5)); etiquetas=['Tipo M','Tipo H','Aire (K)','Proceso (K)','Velocidad (rpm)','Torque (Nm)','Desgaste (min)']; plot_tree(arbol,feature_names=etiquetas,class_names=['Sin falla','Falla'],filled=True,rounded=True,max_depth=2,fontsize=10,ax=ax); guardar(fig,'arbol')
    reglas=export_text(arbol,feature_names=nombres); (OUT/'reglas.txt').write_text(reglas,encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,3.7)); imp=pd.Series(arbol.feature_importances_,index=nombres).sort_values(); imp.plot.barh(ax=ax); ax.set_xlabel('Importancia Gini'); guardar(fig,'importancia')
    graficos(m,te,yt); joblib.dump(m,OUT/'modelo.joblib')
    nuevo=pd.DataFrame([['L',300.,310.,1300,65.,100]],columns=cols); score=float(m.predict_proba(nuevo)[0,1]); vals=m.named_steps['prep'].transform(nuevo)[0]; t=arbol.tree_; nodo=0; ruta=[]
    while t.children_left[nodo]!=t.children_right[nodo]:
        j=t.feature[nodo]; limite=t.threshold[nodo]; izq=vals[j]<=limite; ruta.append(dict(nodo=int(nodo),variable=nombres[j],valor=float(vals[j]),umbral=float(limite),rama='Sí' if izq else 'No')); nodo=t.children_left[nodo] if izq else t.children_right[nodo]
    pesos={k:len(yr)/(2*v) for k,v in conteo(yr).items()}
    # Comparación de referencia logística con idéntico test y pesos balanceados.
    prep_rl=ColumnTransformer([('tipo',OneHotEncoder(categories=[['L','M','H']],drop='first',sparse_output=False),['Type']),('num',StandardScaler(),cols[1:])]); rl=Pipeline([('prep',prep_rl),('modelo',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42))]).fit(tr,yr)
    r=dict(n=len(df),nulos=int(df.isna().sum().sum()),duplicados=int(df.duplicated().sum()),original=conteo(y),train_count=conteo(yr),test_count=conteo(yt),pesos=pesos,train=evaluar(m,tr,yr),test=evaluar(m,te,yt),logistica=evaluar(rl,te,yt),depth=arbol.get_depth(),hojas=arbol.get_n_leaves(),cv=[{'profundidad':int(a),'F1_medio':float(b)} for a,b in zip(busqueda.cv_results_['param_arbol__max_depth'],busqueda.cv_results_['mean_test_score'])],importancia=dict(imp),rangos=tr[cols[1:]].agg(['min','max']).to_dict(),nuevo=nuevo.iloc[0].to_dict(),score=score,clase=int(score>=.5),ruta=ruta,hoja=int(nodo))
    (OUT/'metricas.json').write_text(json.dumps(r,indent=2,ensure_ascii=False,default=lambda x:x.item()),encoding='utf-8'); print(json.dumps(r,indent=2,ensure_ascii=False,default=lambda x:x.item()))
if __name__=='__main__': ejecutar()
