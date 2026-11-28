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
st.markdown('Esta aplicación ayuda a anticipar el riesgo de falla y priorizar acciones. Los resultados se expresan directamente en el contexto de máquinas.')
st.subheader('Balance y resultados')
st.dataframe(pd.DataFrame([{'Conjunto':et,'Sin falla registrada':r[k]['0'],'Falla registrada':r[k]['1']} for k,et in [('original','Original'),('train_count','Entrenamiento'),('test_count','Prueba')]]),hide_index=True)
st.caption('El árbol asigna mayor peso a la clase de falla; no crea filas adicionales.')
metricas=['Exactitud','Precisión','Sensibilidad','Especificidad','F1','ROC_AUC']
st.dataframe(pd.DataFrame({f:{k:r[f][k] for k in metricas} for f in ['train','test']}).rename(columns={'train':'Entrenamiento','test':'Prueba'}).style.format('{:.2%}'))
st.caption('Exactitud: proporción de máquinas clasificados correctamente. Sensibilidad: proporción de fallas reales detectados. Precisión: proporción de alertas que correspondieron a un falla real.')
st.image(str(OUT/'evaluacion.png'))
st.image(str(OUT/'arbol.png')); st.image(str(OUT/'importancia.png'))
st.caption('Árbol visual primeros tres niveles de nodos; reglas completas abajo.')
with st.expander('Reglas del árbol completo'): st.code((OUT/'reglas.txt').read_text(encoding='utf-8'))

st.subheader('Cómo interpretar los errores y aciertos')
test=r['test']; tn,fp,fn,tp=(test[k] for k in ('TN','FP','FN','TP')); total=tn+fp+fn+tp
st.dataframe(pd.DataFrame([{'Situación real':'Máquina sin falla', 'Sin alerta':tn,'Alerta de falla':fp},{'Situación real':'Máquina con falla','Sin alerta':fn,'Alerta de falla':tp}]),hide_index=True)
st.write(f'**VP (verdaderos positivos):** {tp} máquinas con falla real que recibieron una alerta. **VN (verdaderos negativos):** {tn} máquinas sin falla correctamente identificados.')
st.write(f'**FP (falsos positivos):** {fp} alertas de falla que no correspondieron a un evento real. **FN (falsos negativos):** {fn} máquinas con falla real que el sistema no detectó.')
st.subheader('Fórmulas y resultados en la prueba')
for titulo,formula,resultado,explicacion in [
 ('Exactitud',r'\frac{VP+VN}{VP+VN+FP+FN}',test['Exactitud'],f'{tp+tn} de {total} máquinas fueron clasificados correctamente.'),
 ('Precisión de las alertas',r'\frac{VP}{VP+FP}',test['Precisión'],f'De {tp+fp} alertas, {tp} correspondieron a fallas reales.'),
 ('Sensibilidad (recall)',r'\frac{VP}{VP+FN}',test['Sensibilidad'],f'De {tp+fn} fallas reales, se detectaron {tp}; {fn} quedaron sin detectar.'),
 ('Especificidad',r'\frac{VN}{VN+FP}',test['Especificidad'],f'De {tn+fp} máquinas sin falla, se reconocieron correctamente {tn}.'),
 ('F1',r'\frac{2VP}{2VP+FP+FN}',test['F1'],'Resume la precisión de las alertas y la detección de eventos reales. No equivale a la exactitud.'),
 ('ROC-AUC',r'AUC=\int_0^1 TPR(FPR)\,dFPR',test['ROC_AUC'],'Mide la capacidad de ordenar casos con mayor riesgo por encima de casos sin evento; 0,5 representa el azar. TPR = sensibilidad; FPR = tasa de falsas alarmas.')]:
    st.markdown(f'**{titulo}: {resultado:.2%}**'); st.latex(formula); st.write(explicacion)
st.latex(r'\text{Tasa de error}=\frac{FP+FN}{VP+VN+FP+FN}')
st.write(f'Tasa de error = ({fp} + {fn}) / {total} = {(fp+fn)/total:.2%}. Se cometieron {fp+fn} errores en {total} máquinas de prueba.')
st.latex(r'FNR=\frac{FN}{VP+FN},\qquad FPR=\frac{FP}{VN+FP}')
st.write(f'Se omitió el {fn/(tp+fn):.2%} de los fallas reales y se alertó incorrectamente al {fp/(tn+fp):.2%} de los máquinas sin falla.')
st.subheader('¿Qué tan confiable es para tomar decisiones?')
st.write(f'El modelo acierta en {test["Exactitud"]:.2%} de la prueba, detecta {tp} de {tp+fn} fallas reales y solo {tp} de {tp+fp} alertas corresponden a eventos reales. La exactitud por sí sola no basta: un sistema que siempre dijera que no habrá falla acertaría en {(tn+fp)/total:.2%}, pero no detectaría ningún falla.')
st.write(f'Comparación ajuste/prueba: sensibilidad {r["train"]["Sensibilidad"]:.2%} / {test["Sensibilidad"]:.2%}; F1 {r["train"]["F1"]:.2%} / {test["F1"]:.2%}. La diferencia indica que el rendimiento puede disminuir en observaciones nuevas; una sola partición no garantiza generalización.')
st.warning('Útil como apoyo para priorizar programar una inspección técnica y revisar las condiciones de operación; no debe usarse como diagnóstico definitivo. Las falsas alarmas generan trabajo adicional y los eventos omitidos pueden causar pérdidas. Las métricas provienen de una prueba histórica y no son una garantía futura.')
st.subheader('Selección de la profundidad del árbol')
st.dataframe(pd.DataFrame(r['cv']).rename(columns={'profundidad':'Profundidad máxima','F1_medio':'F1 promedio de validación'}).style.format({'F1 promedio de validación':'{:.2%}'}),hide_index=True)
st.write(f"Se seleccionó la profundidad {r['depth']} porque obtuvo el mayor F1 promedio entre las alternativas ensayadas mediante validación cruzada de cinco particiones del entrenamiento. El árbol tiene {r['hojas']} hojas. El conjunto de prueba se reservó para la evaluación final.")
st.subheader('Evaluación de una máquina: predicción de falla')
val={}
val['Type']=st.selectbox('Tipo',['L','M','H'])
for k,v in r['rangos'].items():
    labels={'Air temperature [K]':'Temperatura del aire (K)','Process temperature [K]':'Temperatura del proceso (K)','Rotational speed [rpm]':'Velocidad de rotación (rpm)','Torque [Nm]':'Torque (Nm)','Tool wear [min]':'Desgaste (min)'}
    tipo=int if k in ['Rotational speed [rpm]','Tool wear [min]'] else float
    val[k]=st.number_input(labels[k],min_value=tipo(v['min']),max_value=tipo(v['max']),value=tipo(r['nuevo'][k]))
for k in ['Rotational speed [rpm]','Tool wear [min]']: val[k]=int(val[k])
m=cargar_modelo(OUT/'modelo.joblib'); X=pd.DataFrame([val]); score=float(m.predict_proba(X)[0,1]); umbral=st.slider('Umbral de alerta',0.0,1.0,.5,.05)
st.metric('Riesgo estimado de falla por el modelo',f'{score:.2%}')
if score>=umbral:
    st.error(f'ALERTA DE FALLA: la máquina evaluada presenta un riesgo estimado de {score:.2%}, igual o superior al umbral de {umbral:.2%}. Se recomienda programar una inspección técnica y revisar las condiciones de operación.')
else:
    st.success(f'SIN ALERTA DE FALLA: la máquina evaluada presenta un riesgo estimado de {score:.2%}, inferior al umbral de {umbral:.2%}. Se recomienda mantener el monitoreo y el mantenimiento preventivo habitual.')
st.caption('El porcentaje es la salida del modelo ponderado por clases, no una probabilidad real calibrada ni la exactitud del modelo. Las métricas históricas corresponden al umbral 50 %; cambiarlo solo modifica esta decisión.')

st.subheader('Recorrido de decisiones para esta máquina')
st.write('El árbol comienza en el nodo raíz y compara el valor de una variable con un límite aprendido durante el entrenamiento. Si se cumple la condición ≤, sigue la rama izquierda; si no, la derecha. Se repite hasta llegar a una hoja terminal.')
t=m.named_steps['arbol'].tree_; vals=m.named_steps['prep'].transform(X)[0]; names=m.named_steps['prep'].get_feature_names_out(); node=0; ruta=[]
while t.children_left[node]!=t.children_right[node]:
    j=t.feature[node]; lim=t.threshold[node]; left=vals[j]<=lim; siguiente=int(t.children_left[node] if left else t.children_right[node]); ruta.append({'Paso':len(ruta)+1,'Nodo':node,'Variable':{'num__Air temperature [K]':'Temperatura del aire (K)','num__Process temperature [K]':'Temperatura del proceso (K)','num__Rotational speed [rpm]':'Velocidad de rotación (rpm)','num__Torque [Nm]':'Torque (Nm)','num__Tool wear [min]':'Desgaste de herramienta (min)'}.get(names[j],labels.get(names[j].split('__')[-1],names[j].split('__')[-1])),'Valor':float(vals[j]),'Límite':float(lim),'Rama':'Sí (izquierda)' if left else 'No (derecha)','Siguiente nodo':siguiente}); node=siguiente
st.dataframe(pd.DataFrame(ruta).style.format({'Valor':'{:.4f}','Límite':'{:.4f}'}),hide_index=True)
for fila in ruta:
    st.write(f"Paso {fila['Paso']} — nodo {fila['Nodo']}: {fila['Variable']} = {fila['Valor']:.4f}. ¿Es menor o igual a {fila['Límite']:.4f}? {fila['Rama']}. Continuar al nodo {fila['Siguiente nodo']}.")
st.markdown(f'**Hoja final: {node}**')
st.latex(r'Gini=1-p_0^2-p_1^2')
st.caption('p₀ y p₁ son proporciones ponderadas de máquinas sin falla y con falla dentro del nodo. El árbol busca reducir esta mezcla al dividir los registros.')
st.write(f"En esta hoja hay {t.n_node_samples[node]} registros originales de entrenamiento. Gini = {t.impurity[node]:.4f}; mide qué tan mezcladas están las clases (0 significa una hoja pura).")
st.write(f"Puntuación ponderada de falla: {score:.2%}. Umbral elegido: {umbral:.2%}. Decisión final: {'Alerta de falla (1)' if score>=umbral else 'Sin alerta (0)'}. El peso de clase influye en esta puntuación, que no debe interpretarse como frecuencia real calibrada de fallas.")
st.caption('Modificar el umbral no modifica el recorrido por el árbol: solo la regla final que convierte la puntuación en alerta.')

# Explicación del entorno de despliegue (no modifica el modelo entrenado).
with st.expander('¿Cómo funciona la aplicación publicada?'):
    st.write('GitHub conserva el código, datos, métricas y modelos entrenados. Streamlit Community Cloud ejecuta app.py e instala las dependencias de requirements.txt. Python carga los modelos desde resultados/ y transforma las entradas en una predicción. No se requiere Supabase porque no se guardan nuevas observaciones ni historiales. Las predicciones no reentrenan el modelo.')
