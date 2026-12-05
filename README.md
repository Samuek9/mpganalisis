# MPG: todo el análisis en MPG_final.ipynb

El notebook contiene íntegramente carga, perfilado, preprocesamiento, mallas, entrenamiento anidado, hipótesis, selección, evaluación, persistencia y generación de la app. No importa train.py ni necesita tablas/modelos previos para entrenar. Ejecutar todas las celdas desde esta carpeta, con Python 3.12 y requirements-analysis.txt instalado.

## App local
python -m pip install -r requirements.txt
python -m streamlit run app.py

## Streamlit Community Cloud
Subir el contenido generado a un repositorio propio. Seleccionar app.py y Python 3.12. Conservar models/ y reports/. No instalar requirements-analysis.txt en producción: solo requirements.txt. No se necesitan secretos. La publicación requiere tu cuenta; este paquete no está publicado automáticamente.

## Diseño
70/30, semilla 42. Dentro del 70 %: 10 folds externos × 2 repeticiones, GridSearchCV interno de 3 folds sobre el pipeline completo. Selección con t pareada de varianza corregida + Holm y parsimonia predefinida dentro de 0,15 MPG del menor RMSE. No rechazar diferencias no demuestra equivalencia. ANOVA y Tukey se muestran como referencia por la dependencia entre folds.

El ajuste final de la familia seleccionada usa GridSearchCV de 10 folds solo con train. El archivo desplegado coincide con la evaluación final; no se reajusta con prueba.

Se divide por grupos de características idénticas después de excluir el año. El dataset ya había sido explorado: esta revisión no es una validación externa nueva nunca vista. Nuevos datos serían necesarios para esa confirmación.

## Resultado
Modelo: SVR. MAE: 2.945 MPG; RMSE: 4.282 MPG; R²: 0.677. Ámbito: coches históricos 1970–1982, consumo urbano en galón estadounidense. MAE no es intervalo individual.

Fuente: Quinlan, R. (1993), Auto MPG, UCI, https://doi.org/10.24432/C5859H, CC BY 4.0. Copia de seaborn-data. Ver referencias en el notebook.

## Interfaz y exclusión del año

La app usa dos vistas: Estimar consumo y Resultados del modelo. No solicita ni utiliza el año. El dataset original conserva su columna de año para mantener la copia original; el notebook la elimina antes de construir X y de calcular los grupos de partición. Todas las divisiones mantienen juntos los vectores de características idénticos.

Aplicación pública: https://mpg-consumo-samuek9.streamlit.app/
