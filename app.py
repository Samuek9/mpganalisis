"""Interfaz de predicción y resultados para usuarios de Auto MPG."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits
from inference import ROOT, load_bundle, predict_frame

KG_TO_LB = 2.20462262185
ORIGIN_LABELS = {'usa': 'Estados Unidos', 'europe': 'Europa', 'japan': 'Japón'}
MODEL_LABELS = {
    'SVR': 'Regresión por vectores de soporte (SVR)',
    'KNN': 'Vecinos más cercanos (KNN)',
    'Árbol': 'Árbol de decisión',
    'Red neuronal MLP': 'Red neuronal',
    'Hist Gradient Boosting': 'Hist Gradient Boosting',
}

st.set_page_config(page_title='Consumo de combustible', page_icon='🚘', layout='wide')
st.markdown("""<style>
.block-container {max-width:1080px;padding-top:4rem;}
h1 {letter-spacing:-.04em;}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(max_entries=1, show_spinner='Preparando la estimación…')
def cached_bundle(signature):
    return load_bundle()


@st.cache_data(max_entries=1, show_spinner=False)
def saved_results(signature):
    return (pd.read_csv(ROOT/'reports/comparacion_modelos.csv'),
            json.loads((ROOT/'reports/seleccion.json').read_text(encoding='utf-8')),
            pd.read_csv(ROOT/'reports/comparaciones_corregidas_holm.csv'))


try:
    signature = (ROOT/'models/metadata.json').stat().st_mtime_ns
    model, meta = cached_bundle(signature)
except (OSError, ValueError, ImportError):
    st.error('La estimación no está disponible en este momento. Inténtalo más tarde.')
    st.stop()

st.title('Estima el consumo de combustible')
st.write('Ingresa las características del vehículo para conocer su consumo aproximado en ciudad.')
st.caption('Puedes ingresar las características del vehículo sin indicar su año. El modelo se entrenó con datos históricos; su rendimiento en vehículos actuales no ha sido validado.')
# Una predicción de otro modelo o de una versión anterior no se reutiliza.
if 'vehicle_estimate_reduced_v1' in st.session_state and st.session_state['vehicle_estimate_reduced_v1'].get('model_signature') != meta['model_sha256']:
    del st.session_state['vehicle_estimate_reduced_v1']

prediction_tab, results_tab = st.tabs(['Estimar consumo', 'Resultados del modelo'])

with prediction_tab:
    st.subheader('Características del vehículo')
    cylinders, horsepower, unknown_hp, weight, acceleration, origin = 4, 90., False, 1270., 16., 'usa'
    with st.form('vehicle_form'):
        first, second = st.columns(2)
        with first:
            if 'cylinders' in meta['features']:
                cylinders = st.selectbox('Número de cilindros', [3, 4, 5, 6, 8], index=1)
            origin = st.selectbox('Origen', list(ORIGIN_LABELS), format_func=ORIGIN_LABELS.get)
        with second:
            if 'weight' in meta['features']:
                weight = st.number_input('Peso del vehículo (kg)', min_value=100., max_value=7000., value=1270., step=10.)
            if 'horsepower' in meta['features']:
                horsepower = st.number_input('Potencia del motor (hp)', min_value=1., max_value=1000., value=90., step=1.)
                unknown_hp = st.checkbox('No conozco la potencia', key='unknown_hp')
            acceleration = st.number_input('Tiempo de 0 a 60 mph (segundos)', min_value=1., max_value=60., value=16., step=.1,
                help='60 mph equivalen a unos 96,6 km/h. Usa el tiempo hasta esa velocidad.')
        submitted = st.form_submit_button('Calcular consumo', type='primary', width='stretch')
    if submitted:
        # El modelo recibió libras; la interfaz solicita kg.
        frame = pd.DataFrame([{'cylinders': cylinders,
            'horsepower': np.nan if unknown_hp else horsepower,
            'weight': weight*KG_TO_LB, 'acceleration': acceleration,
            'origin': origin}])[meta['features']]
        try:
            with threadpool_limits(limits=1):
                output, notices = predict_frame(model, frame, meta)
            details = {'Cilindros': str(cylinders), 'Origen': ORIGIN_LABELS[origin],
                'Peso': f'{weight:g} kg',
                'Potencia': 'No ingresada' if unknown_hp else f'{horsepower:g} hp',
                'Aceleración de 0 a 60 mph': f'{acceleration:g} segundos'}
            labels = {'cylinders':'Cilindros','horsepower':'Potencia','weight':'Peso','acceleration':'Aceleración de 0 a 60 mph','origin':'Origen'}
            details = {labels[col]: details[labels[col]] for col in meta['features']}
            st.session_state['vehicle_estimate_reduced_v1'] = {'output': output, 'notices': notices, 'details': details, 'model_signature': meta['model_sha256']}
        except ValueError:
            st.error('No se pudo calcular el consumo. Revisa las características ingresadas.')
    if 'vehicle_estimate_reduced_v1' in st.session_state:
        result = st.session_state['vehicle_estimate_reduced_v1']
        row = result['output'].iloc[0]
        st.divider()
        st.subheader('Resultado de la última estimación')
        first, second = st.columns(2)
        litres = float(row.litros_100km_estimado)
        first.metric('Consumo aproximado', f'{litres:.1f} L/100 km' if np.isfinite(litres) else 'No disponible',
            help='Litros de combustible necesarios para recorrer 100 kilómetros. Un valor menor indica menor consumo.')
        second.metric('Rendimiento equivalente', f'{row.mpg_estimado:.1f} MPG',
            help='Millas recorridas por galón estadounidense. Un valor mayor indica mayor rendimiento.')
        if np.isfinite(litres):
            st.write(f'Con estas características, el vehículo consumiría aproximadamente **{litres:.1f} litros por cada 100 km** en ciudad.')
        st.caption('Es una estimación, no una medición del consumo real. Si cambias los datos, pulsa «Calcular consumo» para actualizarla.')
        for notice in result['notices']:
            if 'vacíos' in notice:
                st.info('Como no ingresaste la potencia, se utilizó un valor de referencia calculado con los vehículos de entrenamiento.')
            elif 'fuera del rango' in notice:
                names = {'cylinders': 'número de cilindros', 'horsepower': 'potencia',
                         'weight': 'peso', 'acceleration': 'aceleración'}
                label = names.get(notice.split(':')[0], 'dato ingresado')
                st.warning(f'El valor de {label} está fuera del rango de los vehículos usados para entrenar el modelo. La estimación puede ser menos fiable.')
            else:
                st.warning('El resultado no es físicamente válido. Revisa los datos del vehículo.')
        with st.expander('Datos usados para esta estimación'):
            st.dataframe(pd.DataFrame(result['details'].items(), columns=['Característica', 'Valor']), hide_index=True, width='stretch')

with results_tab:
    board, selection, statistical_pairs = saved_results(signature)
    selected_name = meta['model_name']
    selected = board.loc[board.modelo == selected_name].iloc[0]
    candidates = board.loc[board.modelo != 'Referencia media'].copy()
    st.subheader('Qué tan bien funciona la estimación')
    st.caption('MPG significa millas por galón estadounidense. Un valor más alto indica mayor rendimiento del combustible.')
    first, second, third = st.columns(3)
    first.metric('Error medio', f'{meta["metrics_test"]["mae"]:.2f} MPG',
        help='Promedio de las diferencias absolutas entre las estimaciones y el consumo real de los vehículos de prueba.')
    second.metric('Vehículos de prueba', str(meta['test_rows']))
    third.metric('Modelos comparados', str(len(candidates)))
    st.write(f'En los **{meta["test_rows"]} vehículos reservados para la evaluación**, las estimaciones se apartaron del valor real '
             f'**{meta["metrics_test"]["mae"]:.2f} MPG en promedio**. El error de un vehículo concreto puede ser mayor o menor.')

    st.subheader('El modelo que utiliza la herramienta')
    st.write(f'**{MODEL_LABELS.get(selected_name, selected_name)}**. Estima el consumo a partir del origen y las características del vehículo.')
    if selected_name == selection['modelo_menor_rmse']:
        st.write('Se seleccionó porque obtuvo el **menor error promedio en la comparación de modelos**.')
    else:
        st.write('Se seleccionó por combinar un error cercano al menor observado con una menor complejidad, según la regla de selección del análisis.')
    nearest = candidates.loc[candidates.modelo != selected_name, 'modelo'].head(2).tolist()
    not_distinguished = []
    for other in nearest:
        pair = statistical_pairs[((statistical_pairs.modelo_a == selected_name) & (statistical_pairs.modelo_b == other)) |
                                 ((statistical_pairs.modelo_b == selected_name) & (statistical_pairs.modelo_a == other))].iloc[0]
        if pair.p_holm >= selection['alpha']:
            not_distinguished.append(MODEL_LABELS.get(other, other))
    if not_distinguished:
        st.write('Los resultados fueron cercanos a los de **' + ' y '.join(not_distinguished) + '**. '
                 'Las pruebas estadísticas no dieron evidencia suficiente para afirmar que el modelo seleccionado prediga mejor que ellos en la población estudiada.')

    st.subheader('Comparación de modelos')
    st.caption('Se compararon con las mismas particiones de los datos de entrenamiento. El RMSE da más peso a los errores grandes: cuanto menor, mejor. No es la misma medida que el error medio mostrado arriba.')
    comparison = candidates[['modelo', 'rmse_cv']].copy()
    comparison['modelo'] = comparison['modelo'].map(lambda name: MODEL_LABELS.get(name, name) + (' · seleccionado' if name == selected_name else ''))
    comparison.columns = ['Modelo', 'Error de validación: RMSE (MPG)']
    st.dataframe(comparison, hide_index=True, width='stretch',
        column_config={'Error de validación: RMSE (MPG)': st.column_config.NumberColumn(format='%.3f')})

    st.subheader('Revisión del sobreajuste')
    st.write('Un modelo puede aprender muy bien los ejemplos usados para entrenarlo y fallar con otros vehículos. '
             'Para revisar este problema, se comparó su error al entrenar con su error en vehículos que no participaron en ese ajuste.')
    first, second = st.columns(2)
    first.metric('Error en entrenamiento (RMSE)', f'{selected.rmse_train_cv:.2f} MPG')
    second.metric('Error en validación (RMSE)', f'{selected.rmse_cv:.2f} MPG')
    st.write(f'En el modelo seleccionado, la diferencia fue de **{selected.brecha_train_cv:.2f} MPG**. '
             'El error aumenta al evaluar otros vehículos. Esta comparación y la curva de aprendizaje permiten revisar el sobreajuste; no demuestran que esté completamente ausente.')
    with st.expander('Ver cómo cambia el error al usar más datos'):
        st.image(str(ROOT/'reports/curva_aprendizaje.png'),
            caption='La curva de validación muestra el error con vehículos que no participaron en cada ajuste. Las barras indican la variación entre las tres pruebas de esta curva.')
        st.write('En esta revisión, el error de validación disminuyó al incorporar más vehículos al entrenamiento.')
    with st.expander('Otras medidas de la evaluación final'):
        st.write(f'**RMSE: {meta["metrics_test"]["rmse"]:.2f} MPG.** Resume el tamaño de los errores y penaliza más los errores grandes.')
        st.write(f'**R²: {meta["metrics_test"]["r2"]:.3f}.** Compara el modelo con predecir siempre el promedio. No es un porcentaje de predicciones correctas.')
    st.caption('Estos resultados corresponden a vehículos históricos y consumo urbano. No permiten asegurar el mismo rendimiento en vehículos actuales.')
    st.link_button('Ver el análisis completo en el notebook', 'https://github.com/Samuek9/mpganalisis/blob/main/MPG_final.ipynb')




