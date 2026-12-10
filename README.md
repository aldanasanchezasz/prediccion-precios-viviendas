# Predicción de precios de viviendas en Boston

Modelos de regresión para estimar el valor mediano de las viviendas de un barrio (`MEDV`, en miles de USD) a partir de sus características, desde la limpieza de datos hasta la comparación final de modelos.

**Resultado:** una regresión Ridge con variables transformadas logra **R² = 0,866 y RMSE = 3,33** en test (R² ≈ 0,76 en validación cruzada).

**Tecnologías:** Python · pandas · NumPy · scikit-learn · statsmodels · Matplotlib · seaborn

Trabajo grupal de la materia Aprendizaje Automático 1 (Facultad de Ciencias Exactas, Ingeniería y Agrimensura), realizado por **Aldana Desiré Sánchez**, Lisandro Odisio Martinelli y Marisa Silvina Zappalá.

![Relación de cada variable continua con el precio](graficos/dataset_original/zz_3_scatter_vs_objetivo.png)

## Qué se hizo

- **Análisis exploratorio:** distribuciones, valores atípicos y correlaciones de Pearson y Spearman.
- **Limpieza:** se descartaron 48 filas con valores imposibles según la definición de las variables y se conservaron los valores extremos reales.
- **Preprocesamiento sin *data leakage*:** separación train/test antes de imputar (`KNNImputer`) y estandarizar.
- **Multicolinealidad:** diagnóstico con VIF.
- **Modelos:** regresión lineal, gradiente descendente implementado desde cero (*batch*, estocástico y *mini-batch*), Ridge, Lasso y Elastic Net.
- **Hiperparámetros:** validación cruzada de 5 folds solo sobre train, con el preprocesamiento dentro de un `Pipeline`.
- **Mejora:** transformaciones no lineales (logaritmo de `LSTAT`, `CRIM` y `DIS`, y `RM²`).

## Resultados

| Modelo | R² test | RMSE test | MAE test |
|---|---|---|---|
| **Ridge + transformaciones (α = 0,1)** | **0,866** | **3,33** | **2,42** |
| Ridge (α = 10) | 0,780 | 4,26 | 3,23 |
| Elastic Net (α = 0,0316) | 0,780 | 4,26 | 3,24 |
| Lasso (α = 0,0316) | 0,779 | 4,27 | 3,27 |
| Gradiente descendente propio | 0,778 | 4,28 | 3,31 |
| Regresión lineal | 0,778 | 4,28 | 3,31 |

Ajustar la regularización casi no cambió el resultado: el límite era la forma lineal de las variables, y transformarlas fue lo que redujo el error. La partición de test resultó más favorable que el promedio, por eso la estimación más confiable es la de validación cruzada.

![Error del gradiente descendente según la variante](graficos/modelo/gd_error_vs_iteraciones.png)

## Nota ética sobre la variable `B`

El dataset de Boston es de la década de 1970 e incluye `B`, calculada como 1000·(Bk − 0,63)², donde Bk es la proporción de población negra de cada barrio. Consideramos inmoral usar la composición racial para estimar el precio de una vivienda; por problemas éticos ligados a esta variable, scikit-learn retiró el dataset en su versión 1.2.

La conservamos a conciencia, para respetar el dataset original en un trabajo académico, y la tratamos solo como un dato más. Su aporte es marginal: sin ella, el R² de validación cruzada del modelo final pasa de 0,763 a 0,761, y el RMSE de test de 3,33 a 3,47. Un modelo de uso real no debería incluirla.

## Estructura

| Ruta | Contenido |
|---|---|
| [prediccion_precios_viviendas.ipynb](prediccion_precios_viviendas.ipynb) | Análisis, preprocesamiento, modelos y conclusiones |
| [datos/](datos/) | Dataset (556 filas, 13 predictoras y `MEDV`) |
| [graficos/](graficos/) | Gráficos del dataset original, del estandarizado y de los modelos |
| [enunciado.pdf](enunciado.pdf) | Consigna del trabajo |

## Cómo ejecutarlo

Requiere Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (en Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook prediccion_precios_viviendas.ipynb
```
