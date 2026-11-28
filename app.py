from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
st.set_page_config(page_title='Árbol de decisiones: mantenimiento predictivo',layout='wide')
BASE=Path(__file__).resolve().parent
OUT=BASE/'resultados'
if not (OUT/'metricas.json').exists():
    st.error('Faltan los resultados del entrenamiento. Sube la carpeta resultados/ completa o ejecuta python modelo.py.'); st.stop()
r=json.loads((OUT/'metricas.json').read_text(encoding='utf-8'))
@st.cache_resource
def cargar_modelo(ruta):
    return joblib.load(ruta)  # cargar solo modelos propios de este repositorio
st.title("Árbol de decisión: mantenimiento predictivo")
st.caption('Módulo III · Metodología CRISP-DM · Prototipo académico')
st.markdown('Revisa el modelo entrenado y utiliza el simulador con datos de ejemplo. Clase 1 significa alerta; clase 0 significa sin alerta.')
st.subheader('Balance y resultados')
st.dataframe(pd.DataFrame([{'Conjunto':et,'Clase 0 (sin falla)':r[k]['0'],'Clase 1 (falla)':r[k]['1']} for k,et in [('original','Original'),('train_count','Entrenamiento'),('test_count','Prueba')]]),hide_index=True)
st.caption('El árbol asigna mayor peso a la clase de falla; no crea filas adicionales.')
metricas=['Exactitud','Precisión','Sensibilidad','Especificidad','F1','ROC_AUC']
st.dataframe(pd.DataFrame({f:{k:r[f][k] for k in metricas} for f in ['train','test']}).style.format('{:.2%}'))
st.caption('Exactitud: aciertos totales. Precisión: alertas correctas. Sensibilidad: positivos detectados. Especificidad: negativos detectados. F1: equilibrio entre precisión y sensibilidad. ROC-AUC: capacidad de ordenar positivos por encima de negativos.')
st.image(str(OUT/'evaluacion.png'))
st.image(str(OUT/'arbol.png')); st.image(str(OUT/'importancia.png'))
st.caption('Árbol visual primeros tres niveles de nodos; reglas completas abajo.')
with st.expander('Reglas del árbol completo'): st.code((OUT/'reglas.txt').read_text(encoding='utf-8'))
st.subheader('Simulador')
val={}
val['Type']=st.selectbox('Tipo',['L','M','H'])
for k,v in r['rangos'].items():
    labels={'Air temperature [K]':'Temperatura del aire (K)','Process temperature [K]':'Temperatura del proceso (K)','Rotational speed [rpm]':'Velocidad de rotación (rpm)','Torque [Nm]':'Torque (Nm)','Tool wear [min]':'Desgaste (min)'}
    tipo=int if k in ['Rotational speed [rpm]','Tool wear [min]'] else float
    val[k]=st.number_input(labels[k],min_value=tipo(v['min']),max_value=tipo(v['max']),value=tipo(r['nuevo'][k]))
for k in ['Rotational speed [rpm]','Tool wear [min]']: val[k]=int(val[k])
m=cargar_modelo(OUT/'modelo.joblib'); X=pd.DataFrame([val]); score=float(m.predict_proba(X)[0,1]); umbral=st.slider('Umbral de alerta',0.0,1.0,.5,.05)
st.metric('Puntuación clase positiva',f'{score:.2%}'); st.write('Alerta (1)' if score>=umbral else 'Sin alerta (0)'); st.caption('Puntuación orientativa, no probabilidad real calibrada. Las métricas históricas corresponden al umbral 0.5; cambiar el umbral solo modifica la alerta de este ejemplo.')
t=m.named_steps['arbol'].tree_; vals=m.named_steps['prep'].transform(X)[0]; names=m.named_steps['prep'].get_feature_names_out(); node=0; ruta=[]
while t.children_left[node]!=t.children_right[node]:
    j=t.feature[node]; lim=t.threshold[node]; left=vals[j]<=lim; ruta.append({'Variable':names[j],'Valor':vals[j],'Umbral':lim,'Rama':'Sí' if left else 'No'}); node=t.children_left[node] if left else t.children_right[node]
st.dataframe(pd.DataFrame(ruta),hide_index=True); st.write('Hoja:',node)
