# Modelo predictivo para la identificación temprana de la deserción en ingeniería

Proyecto de grado de Ingeniería de Sistemas, Universidad Ean (2026).
Autores: **Tomás Aguilar Ahumada**, Daniel Gordillo y Manuel Rodríguez.

Modelo de machine learning en Python que, al cierre de cada semestre, estima la probabilidad de que un estudiante de ingeniería **deje de matricularse el semestre siguiente**. El resultado es un reporte de alerta temprana que clasifica a cada estudiante en riesgo alto, medio o bajo y explica el motivo principal en lenguaje sencillo.

## Código abierto

Este proyecto es de código abierto bajo licencia MIT. Cualquier universidad o institución puede usar, adaptar y mejorar el programa y la base de datos sintética, citando a sus autores. Creemos que las herramientas que ayudan a que un estudiante termine su carrera deben estar al alcance de todas las instituciones.

## El problema

En Colombia, la deserción anual en ingeniería fue de 12,6% en 2021, más del doble que en ciencias de la salud (5,7%), y la deserción universitaria pasó de 8,97% en 2023 a 9,78% en 2024. Las universidades ya registran los datos que anticipan el abandono, pero normalmente los usan para informes y no para avisar a tiempo.

## Los datos

| | |
|---|---|
| Estudiantes | 4.424 |
| Registros estudiante-semestre | 27.036 |
| Universidades / programas | 15 / 10 |
| Variables por registro | 24 |

Las proporciones generales (programas, universidades y tasas de deserción) se tomaron de las fuentes oficiales del Ministerio de Educación Nacional, **SNIES y SPADIES (2020–2024)**. Como esas fuentes solo publican datos agregados, las variables individuales (notas, materias, matrícula, deuda, beca) se simularon respetando esos rangos.

> **Los datos son sintéticos.** Ninguna fila corresponde a un estudiante real.

La base (`base_sintetica_desercion_ingenieria_colombia_longitudinal.xlsx`) tiene cuatro hojas: `LEEME`, `Diccionario`, `Estudiantes` (datos fijos) y `Trayectoria_semestral` (un registro por estudiante y semestre).

## Arquitectura

![Arquitectura del modelo](img/arquitectura.png)

1. **Entrada de datos**: une las dos hojas; cada fila es un estudiante en un semestre.
2. **Variables de trayectoria**: promedio acumulado, tendencia del promedio y materias reprobadas acumuladas, calculadas solo con información hasta el semestre actual (sin fuga de información).
3. **Preparación y balanceo**: escalado, codificación one-hot y SMOTE solo sobre el entrenamiento (solo el 8,9% de los registros son deserciones). La división es agrupada por estudiante.
4. **Clasificador**: XGBoost con 300 árboles, elegido frente a regresión logística, árbol de decisión y Random Forest.
5. **Umbral y niveles**: umbral de 0,30 (índice de Youden) y niveles bajo (< 30%), medio (30–60%) y alto (> 60%).
6. **Explicación y reporte**: importancia de variables con SHAP y motivo principal por estudiante en un Excel.

## Resultados

| Algoritmo | AUC-ROC (validación cruzada, 5 partes) |
|---|---|
| **XGBoost** | **0,981** |
| Regresión logística | 0,978 |
| Random Forest | 0,962 |
| Árbol de decisión | 0,933 |

Sobre 885 estudiantes que no se usaron para entrenar el modelo:

- Sensibilidad de **93,5%** y AUC-ROC de **0,983**.
- Desertó el **100%** de los clasificados en riesgo alto (338), el **99,1%** de los de riesgo medio (112) y el **7,1%** de los de riesgo bajo (435).

![Validación por nivel de riesgo](img/validacion.png)

La variable con más peso es la **tendencia del promedio**: la señal más clara de deserción es la caída del rendimiento de un semestre a otro, más que las condiciones de ingreso.

![Importancia SHAP](img/shap.png)

**Limitación:** las métricas se obtuvieron sobre datos sintéticos, con patrones más limpios que los registros reales. Con datos de una universidad se espera un desempeño menor; el siguiente paso es validarlo con datos reales y anonimizados.

## Cómo ejecutarlo

Requiere Python 3.11 o superior.

```bash
pip install -r requirements.txt
python modelo_desercion_longitudinal.py
```

En Windows, si `python` abre la Microsoft Store, usa `py` en su lugar.

Tarda unos 2 minutos y genera la carpeta `resultados_longitudinal/` con:

- `Estudiantes_en_riesgo.xlsx`: reporte con resumen por nivel, gráficas, métricas y detalle por estudiante.
- `metricas_finales.json`, tablas `.csv` y figuras `.png` (curvas ROC, SHAP, análisis exploratorio).

El programa es reproducible: usa semilla fija (`random_state=42`) y un solo hilo de cómputo.

## Herramientas

Python · pandas · scikit-learn · XGBoost · SHAP · imbalanced-learn (SMOTE) · SciPy · matplotlib · openpyxl · metodología CRISP-DM.
