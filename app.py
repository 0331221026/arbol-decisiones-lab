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

st.subheader('Cómo interpretar los errores y aciertos')
test=r['test']; tn,fp,fn,tp=(test[k] for k in ('TN','FP','FN','TP')); total=tn+fp+fn+tp
st.dataframe(pd.DataFrame([{'Real / Predicho':'Clase 0', 'Predicho 0':tn,'Predicho 1':fp},{'Real / Predicho':'Clase 1','Predicho 0':fn,'Predicho 1':tp}]),hide_index=True)
st.write(f'En {total} registros de prueba hubo {tp} verdaderos positivos (alertas correctas), {tn} verdaderos negativos (casos normales correctamente identificados), {fp} falsos positivos (alertas innecesarias) y {fn} falsos negativos (casos positivos que no se detectaron).')
st.dataframe(pd.DataFrame([
    ['Exactitud',f'({tp} + {tn}) / {total}',test['Exactitud'],'Proporción de aciertos entre todos los registros.'],
    ['Precisión',f'{tp} / ({tp} + {fp})',test['Precisión'],'De las alertas emitidas, cuántas fueron correctas.'],
    ['Sensibilidad',f'{tp} / ({tp} + {fn})',test['Sensibilidad'],'De todos los positivos reales, cuántos fueron detectados.'],
    ['Especificidad',f'{tn} / ({tn} + {fp})',test['Especificidad'],'De los negativos reales, cuántos se reconocieron correctamente.'],
    ['F1',f'2 × {tp} / (2 × {tp} + {fp} + {fn})',test['F1'],'Resume el equilibrio entre precisión y sensibilidad.'],
    ['ROC-AUC','Área bajo la curva ROC',test['ROC_AUC'],'Capacidad para ordenar positivos por encima de negativos; 0.5 equivale al azar.']
],columns=['Métrica','Cálculo en prueba','Resultado','Interpretación']).style.format({'Resultado':'{:.2%}'}),hide_index=True)
st.write(f'El modelo detectó {tp} de {tp+fn} fallas reales. Las {fn} fallas no detectadas son un riesgo de parada, mientras que las {fp} falsas alarmas podrían provocar revisiones innecesarias.')
st.subheader('Selección de la profundidad del árbol')
st.dataframe(pd.DataFrame(r['cv']).rename(columns={'profundidad':'Profundidad máxima','F1_medio':'F1 promedio de validación'}).style.format({'F1 promedio de validación':'{:.2%}'}),hide_index=True)
st.write(f"Se seleccionó la profundidad {r['depth']} porque obtuvo el mayor F1 promedio entre las alternativas ensayadas mediante validación cruzada de cinco particiones del entrenamiento. El árbol tiene {r['hojas']} hojas. El conjunto de prueba se reservó para la evaluación final.")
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
st.subheader('Recorrido de decisiones para esta máquina')
st.write('El árbol comienza en el nodo raíz y compara el valor de una variable con un límite aprendido durante el entrenamiento. Si se cumple la condición ≤, sigue la rama izquierda; si no, la derecha. Se repite hasta llegar a una hoja terminal.')
t=m.named_steps['arbol'].tree_; vals=m.named_steps['prep'].transform(X)[0]; names=m.named_steps['prep'].get_feature_names_out(); node=0; ruta=[]
while t.children_left[node]!=t.children_right[node]:
    j=t.feature[node]; lim=t.threshold[node]; left=vals[j]<=lim; siguiente=int(t.children_left[node] if left else t.children_right[node]); ruta.append({'Paso':len(ruta)+1,'Nodo':node,'Variable':names[j],'Valor':float(vals[j]),'Límite':float(lim),'Rama':'Sí (izquierda)' if left else 'No (derecha)','Siguiente nodo':siguiente}); node=siguiente
st.dataframe(pd.DataFrame(ruta).style.format({'Valor':'{:.4f}','Límite':'{:.4f}'}),hide_index=True)
for fila in ruta:
    st.write(f"Paso {fila['Paso']} — nodo {fila['Nodo']}: {fila['Variable']} = {fila['Valor']:.4f}. ¿Es menor o igual a {fila['Límite']:.4f}? {fila['Rama']}. Continuar al nodo {fila['Siguiente nodo']}.")
st.markdown(f'**Hoja final: {node}**')
st.write(f"En esta hoja hay {t.n_node_samples[node]} registros originales de entrenamiento. Gini = {t.impurity[node]:.4f}; mide qué tan mezcladas están las clases (0 significa una hoja pura).")
st.write(f"Puntuación ponderada de falla: {score:.2%}. Umbral elegido: {umbral:.2%}. Decisión final: {'Alerta de falla (1)' if score>=umbral else 'Sin alerta (0)'}. El peso de clase influye en esta puntuación, que no debe interpretarse como frecuencia real calibrada de fallas.")
st.caption('Modificar el umbral no modifica el recorrido por el árbol: solo la regla final que convierte la puntuación en alerta.')

# Explicación del entorno de despliegue (no modifica el modelo entrenado).
with st.expander('¿Cómo funciona la aplicación publicada?'):
    st.write('GitHub conserva el código, datos, métricas y modelos entrenados. Streamlit Community Cloud ejecuta app.py e instala las dependencias de requirements.txt. Python carga los modelos desde resultados/ y transforma las entradas en una predicción. No se requiere Supabase porque no se guardan nuevas observaciones ni historiales. Las predicciones no reentrenan el modelo.')
