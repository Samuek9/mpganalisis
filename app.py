
"""Streamlit: inferencia únicamente; no ejecuta entrenamiento ni perfilado."""
from io import BytesIO
import json
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits
from inference import ROOT, FEATURES, load_bundle, predict_frame

st.set_page_config(page_title='MPG · Consumo de vehículos',page_icon='🚘',layout='wide')
st.markdown("""<style>
 .block-container {max-width:1150px;padding-top:4.2rem;}
 h1 {letter-spacing:-.045em;} [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;}
 .eyebrow {font-size:.78rem;letter-spacing:.16em;color:#537267;font-weight:700;}
 </style>""",unsafe_allow_html=True)


@st.cache_resource(max_entries=1,show_spinner='Cargando modelo…')
def cached_bundle(signature):
    return load_bundle()


@st.cache_data(max_entries=1,show_spinner=False)
def saved_results(signature):
    reports=ROOT/'reports'
    return (pd.read_csv(reports/'comparacion_modelos.csv'),
            pd.read_csv(reports/'resultados_folds.csv'),
            json.loads((reports/'hipotesis.json').read_text(encoding='utf-8')))


def show_prediction(frame,model,metadata):
    with threadpool_limits(limits=1):
        return predict_frame(model,frame,metadata)


try:
    signature=(ROOT/'models/metadata.json').stat().st_mtime_ns
    model,meta=cached_bundle(signature)
except (OSError,ValueError,ImportError) as exc:
    st.error('No se pudo cargar el modelo. Comprueba que la carpeta models esté incluida y que se hayan instalado las versiones indicadas en requirements.txt.')
    st.stop()

st.markdown('<div class="eyebrow">AUTO MPG · LABORATORIO PREDICTIVO</div>',unsafe_allow_html=True)
st.title('Conoce el consumo estimado de un vehículo')
st.write('Introduce sus características y estima cuántas millas recorrería por galón de gasolina.')
st.info('Modelo para vehículos históricos de 1970 a 1982 y consumo en ciclo urbano. No está validado para vehículos actuales.')
predict_tab,batch_tab,results_tab,method_tab=st.tabs(['Un vehículo','Varios vehículos','Resultados del análisis','Cómo se calculó'])

with predict_tab:
    st.subheader('Características del vehículo')
    st.caption('MPG usa el galón estadounidense. Mantén las unidades que aparecen en cada campo.')
    with st.form('vehicle_form'):
        a,b,c=st.columns(3)
        with a:
            year=st.selectbox('Año del modelo',list(range(1970,1983)),index=6)
            cylinders=st.selectbox('Cilindros',[3,4,5,6,8],index=1)
            origin=st.selectbox('Origen',['usa','europe','japan'],format_func=lambda x:{'usa':'Estados Unidos','europe':'Europa','japan':'Japón'}[x])
        with b:
            displacement=st.number_input('Cilindrada (pulgadas cúbicas)',min_value=1.,max_value=1000.,value=140.,step=1.)
            weight=st.number_input('Peso (libras)',min_value=100.,max_value=15000.,value=2800.,step=25.)
            acceleration=st.number_input('Tiempo de 0 a 60 mph (segundos)',min_value=1.,max_value=60.,value=16.,step=.1)
        with c:
            horsepower=st.number_input('Potencia (hp)',min_value=1.,max_value=1000.,value=90.,step=1.)
            unknown_hp=st.checkbox('No conozco la potencia',key='unknown_hp')
            st.caption('Si no conoces la potencia, el modelo utiliza la imputación aprendida durante el entrenamiento.')
        submitted=st.form_submit_button('Estimar consumo',type='primary',width='stretch')
    if submitted:
        frame=pd.DataFrame([{'cylinders':cylinders,'displacement':displacement,'horsepower':np.nan if unknown_hp else horsepower,
                            'weight':weight,'acceleration':acceleration,'model_year':year-1900,'origin':origin}])
        try:
            out,notices=show_prediction(frame,model,meta)
            st.session_state['last_prediction']={'out':out,'notices':notices}
        except ValueError as exc:st.error(str(exc))
    if 'last_prediction' in st.session_state:
        result=st.session_state['last_prediction'];out=result['out'];prediction=float(out.iloc[0].mpg_estimado)
        st.divider();a,b=st.columns(2)
        a.metric('Rendimiento estimado',f'{prediction:.1f} MPG')
        l100=float(out.iloc[0].litros_100km_estimado)
        b.metric('Consumo equivalente',f'{l100:.1f} L/100 km' if np.isfinite(l100) else 'No disponible')
        st.caption(f'Como referencia, el error absoluto medio en prueba fue {meta["metrics_test"]["mae"]:.2f} MPG. No es un intervalo de confianza para este vehículo.')
        for notice in result['notices']:st.warning(notice)
        with st.expander('Ver características utilizadas'):st.dataframe(out,hide_index=True,width='stretch')

with batch_tab:
    st.subheader('Predicción desde un CSV')
    st.write('Carga hasta 5.000 filas. Usa model_year entre 70 y 82 y origin como usa, europe o japan. Los campos numéricos vacíos se imputan automáticamente.')
    example=pd.DataFrame([
       dict(cylinders=4,displacement=140,horsepower=90,weight=2800,acceleration=16,model_year=76,origin='usa'),
       dict(cylinders=4,displacement=98,horsepower=np.nan,weight=2200,acceleration=15,model_year=80,origin='japan')])[FEATURES]
    st.download_button('Descargar plantilla CSV',example.to_csv(index=False).encode('utf-8'),file_name='vehiculos_ejemplo.csv',mime='text/csv')
    upload=st.file_uploader('Seleccionar CSV',type=['csv'],max_upload_size=2)
    if upload is not None:
        try:
            content=upload.getvalue()
            if len(content)>2*1024*1024:raise ValueError('El archivo supera 2 MB.')
            batch=pd.read_csv(BytesIO(content),nrows=5001)
            out,notices=show_prediction(batch,model,meta)
            st.success(f'{len(out):,} vehículos procesados.')
            for notice in notices:st.warning(notice)
            st.dataframe(out.head(100),hide_index=True,width='stretch')
            st.caption('Vista previa de hasta 100 filas. La descarga incluye todas las predicciones.')
            st.download_button('Descargar predicciones',out.to_csv(index=False).encode('utf-8-sig'),file_name='predicciones_mpg.csv',mime='text/csv')
        except (ValueError,UnicodeDecodeError,pd.errors.ParserError,pd.errors.EmptyDataError) as exc:
            st.error(f'No se pudo procesar el archivo: {exc}')

with results_tab:
    st.subheader('Modelo seleccionado: '+meta['model_name'])
    a,b,c=st.columns(3)
    a.metric('MAE en prueba',f'{meta["metrics_test"]["mae"]:.2f} MPG')
    b.metric('RMSE en prueba',f'{meta["metrics_test"]["rmse"]:.2f} MPG')
    c.metric('R² en prueba',f'{meta["metrics_test"]["r2"]:.3f}')
    st.caption(f'{meta["train_rows"]} vehículos para entrenamiento · {meta["test_rows"]} para prueba. Selección mediante validación anidada, pruebas corregidas y parsimonia, antes de evaluar la prueba.')
    board,folds,hyp=saved_results(signature)
    st.dataframe(board[['modelo','rmse_cv','rmse_cv_std','mae_cv','r2_cv','configuraciones']].rename(columns={
        'modelo':'Modelo','rmse_cv':'RMSE CV','rmse_cv_std':'Desviación RMSE','mae_cv':'MAE CV','r2_cv':'R² CV','configuraciones':'Configuraciones'}),hide_index=True,width='stretch')
    st.image(str(ROOT/'reports/comparacion_cv.png'),caption='RMSE en 20 validaciones externas anidadas; menor es mejor.')
    st.image(str(ROOT/'reports/evaluacion_final.png'),caption='Evaluación del ganador en la prueba reservada.')
    with st.expander('Revisión de sobreajuste'):
        st.dataframe(board[['modelo','rmse_train_cv','rmse_cv','brecha_train_cv']],hide_index=True,width='stretch')
        st.image(str(ROOT/'reports/curva_aprendizaje.png'),caption='Curva de aprendizaje del modelo seleccionado; tuning repetido dentro de cada tamaño.')
        st.write('Una brecha entre entrenamiento y validación puede indicar sobreajuste. La dispersión entre particiones y la curva complementan el diagnóstico; no existe una regla universal del 5 %.')
    with st.expander('Pruebas de hipótesis entre modelos'):
        st.write('**H₀:** el RMSE medio es igual entre los modelos. **H₁:** al menos uno difiere.')
        st.write(f'ANOVA: F = {hyp["anova_F"]:.3f}; p = {hyp["anova_p"]:.3g}.')
        st.warning(hyp['alcance'])
        st.write('La selección usa diferencias pareadas externas con varianza corregida y Holm, más una regla de parsimonia. ANOVA y Tukey se muestran como referencia de clase.')
        st.write('Menor RMSE externo: '+hyp['selection']['modelo_menor_rmse'])
        st.write('Ganador estadístico único: '+('Sí' if hyp['selection']['ganador_estadistico_unico'] else 'No; se aplicó la regla práctica de selección.'))

with method_tab:
    st.subheader('Del dato a la predicción')
    st.markdown("""
1. **Comprensión y calidad:** se revisaron tipos, faltantes, duplicados y variables disponibles.
2. **Separación 70/30:** la prueba se reservó antes del ajuste del modelo.
3. **Exploración del entrenamiento:** se estudiaron asociaciones y posibles redundancias; no se eliminaron automáticamente variables correlacionadas.
4. **Preparación dentro de cada fold:** imputación de características, codificación del origen y estandarización numérica.
5. **Comparación de modelos:** familias lineales, KNN, árboles, ensambles, SVR y red neuronal; validación anidada: 10 folds externos × 2 repeticiones y tuning interno de 3 folds.
6. **Selección y prueba final:** pruebas pareadas corregidas y regla de parsimonia fijada antes de evaluar; después, evaluación sobre la prueba reservada.
""")
    st.caption('Se conserva el holdout de la versión anterior; no se utiliza para ajustar ni elegir modelos y no se presenta como una validación externa nueva.')
    st.write('El nombre del vehículo se excluyó como identificador. La variable objetivo nunca interviene en la imputación. No se aplicó SMOTE: el problema es de regresión.')
    st.write('La app utiliza el mismo pipeline ya evaluado. No vuelve a entrenar, no descarga datos y no necesita claves de servicios externos.')
    st.caption('Dataset: Quinlan, R. (1993). Auto MPG. UCI Machine Learning Repository. DOI: 10.24432/C5859H. Copia distribuida por seaborn-data. Licencia CC BY 4.0.')
    st.markdown('[Fuente UCI](https://archive.ics.uci.edu/dataset/9/auto+mpg) · [Datos utilizados](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv)')

st.divider()
st.caption('Proyecto académico · Estimaciones, no mediciones de consumo real.')

