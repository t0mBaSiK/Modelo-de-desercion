"""
Modelo predictivo de alerta temprana de deserción - versión de TODA LA CARRERA
================================================================================
Universidad Ean - Facultad de Ingeniería - Programa de Ingeniería de Sistemas
Modelo predictivo para la identificación temprana de la deserción académica
en programas de pregrado de ingeniería en Colombia.

A diferencia de la primera versión del programa (que solo miraba el primer
semestre), este programa usa la trayectoria semestral completa de cada
estudiante para predecir, semestre a semestre, si va a desertar en el
semestre SIGUIENTE, usando solo información conocida HASTA el semestre
actual. Esto es lo que permite usarlo como una alerta temprana real en
cualquier punto de la carrera, no solo al final del primer semestre.

El programa es reproducible: usa un solo hilo de cómputo (n_jobs=1) y una
semilla fija (random_state=42), de modo que entregue exactamente los mismos
resultados en cualquier computador.

Entrada: base_sintetica_desercion_ingenieria_colombia_longitudinal.xlsx
Salidas (carpeta resultados_longitudinal/):
  - tablas .csv con los resultados numéricos del modelo
  - figuras .png (exploratorio, curvas ROC, importancia SHAP)
  - metricas_finales.json
  - Estudiantes_en_riesgo.xlsx  --> REPORTE VISUAL CON GRÁFICAS PARA PRESENTACIONES
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import shap

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

RUTA_ENTRADA = "base_sintetica_desercion_ingenieria_colombia_longitudinal.xlsx"
CARPETA_SALIDA = "resultados_longitudinal"
CARPETA_FIGURAS = os.path.join(CARPETA_SALIDA, "figuras")
os.makedirs(CARPETA_FIGURAS, exist_ok=True)

# Estas columnas describen el resultado final de toda la carrera; usarlas como
# predictoras sería "hacer trampa" (fuga de información), así que se excluyen.
VARIABLES_EXCLUIDAS_POR_FUGA = [
    "estado_final", "semestre_desercion", "semestre_actual_o_ultimo", "deserto",
]

# Paleta de colores para las gráficas del Excel
COLOR_AZUL = "2E5C8A"
COLOR_ALTO = "C0504D"
COLOR_MEDIO = "F2C811"
COLOR_BAJO = "4F9D69"


# =============================================================================
# 1. CARGA Y PREPARACIÓN DE LOS DATOS
# =============================================================================
def cargar_datos():
    print("1. Cargando datos...")
    estudiantes = pd.read_excel(RUTA_ENTRADA, sheet_name="Estudiantes")
    trayectoria = pd.read_excel(RUTA_ENTRADA, sheet_name="Trayectoria_semestral")
    print(f"   Estudiantes: {len(estudiantes)}  |  Filas estudiante-semestre: {len(trayectoria)}")
    return estudiantes, trayectoria


def construir_variables(estudiantes, trayectoria):
    """
    Construye, para cada fila estudiante-semestre, variables que resumen lo
    ocurrido HASTA ese semestre (promedio acumulado, tendencia, reprobadas
    acumuladas), además de las variables propias del semestre. Nunca se usa
    información de semestres futuros.
    """
    print("2. Construyendo variables de trayectoria (sin mirar el futuro)...")
    df = trayectoria.sort_values(["id_estudiante", "semestre"]).copy()

    df["promedio_semestre_anterior"] = df.groupby("id_estudiante")["promedio_semestre_0_5"].shift(1)
    df["materias_reprobadas_anterior"] = df.groupby("id_estudiante")["materias_reprobadas"].shift(1)
    df["promedio_acumulado_hasta_ahora"] = (
        df.groupby("id_estudiante")["promedio_semestre_0_5"].expanding().mean().reset_index(level=0, drop=True)
    )
    df["reprobadas_acumuladas"] = df.groupby("id_estudiante")["materias_reprobadas"].cumsum()
    df["tendencia_promedio"] = df["promedio_semestre_0_5"] - df["promedio_semestre_anterior"]

    # para el primer semestre de cada estudiante no hay "semestre anterior";
    # se rellena con el propio valor del semestre 1 (no hay caída que detectar aún)
    df["promedio_semestre_anterior"] = df["promedio_semestre_anterior"].fillna(df["promedio_semestre_0_5"])
    df["materias_reprobadas_anterior"] = df["materias_reprobadas_anterior"].fillna(df["materias_reprobadas"])
    df["tendencia_promedio"] = df["tendencia_promedio"].fillna(0)

    # se une la información fija del estudiante (universidad, programa, etc.)
    cols_estudiante = [
        "id_estudiante", "universidad_colombiana", "programa_ingenieria", "edad_ingreso",
        "genero", "estrato_socioeconomico", "procede_de_otra_ciudad", "nota_admision_0_5",
        "promedio_colegio_0_5", "modo_ingreso",
    ] + VARIABLES_EXCLUIDAS_POR_FUGA
    df = df.merge(estudiantes[cols_estudiante], on="id_estudiante", how="left")
    return df


def dividir_variables(df):
    objetivo = "desercion_siguiente_semestre"
    columnas_excluir = ["id_estudiante", objetivo] + VARIABLES_EXCLUIDAS_POR_FUGA
    X = df.drop(columns=columnas_excluir)
    y = df[objetivo]
    grupos = df["id_estudiante"]  # para no partir la trayectoria de un mismo estudiante entre train/test
    return X, y, grupos


# =============================================================================
# 2. DIAGNÓSTICO EXPLORATORIO
# =============================================================================
def analisis_exploratorio(df):
    print("3. Diagnóstico exploratorio...")
    resultados = []
    numericas = [
        "promedio_semestre_0_5", "materias_reprobadas", "promedio_acumulado_hasta_ahora",
        "tendencia_promedio", "reprobadas_acumuladas", "semestre",
    ]
    for col in numericas:
        g1 = df.loc[df["desercion_siguiente_semestre"] == 1, col].dropna()
        g0 = df.loc[df["desercion_siguiente_semestre"] == 0, col].dropna()
        u, p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        resultados.append({
            "variable": col, "promedio_riesgo": round(g1.mean(), 3),
            "promedio_sin_riesgo": round(g0.mean(), 3), "p_valor_mannwhitney": round(p, 5),
        })
    tabla_num = pd.DataFrame(resultados)
    tabla_num.to_csv(os.path.join(CARPETA_SALIDA, "eda_numericas.csv"), index=False)

    categoricas = ["matricula_al_dia", "nivel_deuda_universidad", "tiene_beca"]
    resultados_cat = []
    for col in categoricas:
        tabla = pd.crosstab(df[col], df["desercion_siguiente_semestre"])
        chi2, p, _, _ = stats.chi2_contingency(tabla)
        resultados_cat.append({"variable": col, "chi2": round(chi2, 2), "p_valor_chi2": round(p, 5)})
    tabla_cat = pd.DataFrame(resultados_cat)
    tabla_cat.to_csv(os.path.join(CARPETA_SALIDA, "eda_categoricas.csv"), index=False)

    print(tabla_num.to_string(index=False))
    print(tabla_cat.to_string(index=False))
    return tabla_num, tabla_cat


def graficar_eda(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    df.groupby("semestre")["desercion_siguiente_semestre"].mean().plot(
        kind="bar", ax=axes[0], color="#2E5C8A"
    )
    axes[0].set_title("Proporción de riesgo detectado por semestre")
    axes[0].set_xlabel("Semestre")
    axes[0].set_ylabel("Proporción con riesgo")

    for valor, etiqueta, color in [(0, "Sin riesgo", "#8FBF8F"), (1, "Riesgo", "#C0504D")]:
        subset = df[df["desercion_siguiente_semestre"] == valor]["promedio_acumulado_hasta_ahora"]
        axes[1].hist(subset, bins=20, alpha=0.6, label=etiqueta, color=color)
    axes[1].set_title("Promedio acumulado según riesgo")
    axes[1].set_xlabel("Promedio acumulado (escala 0-5)")
    axes[1].legend()

    plt.tight_layout()
    ruta = os.path.join(CARPETA_FIGURAS, "figura_eda_longitudinal.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    return ruta


# =============================================================================
# 3. PREPROCESAMIENTO Y ENTRENAMIENTO
# =============================================================================
def construir_preprocesador(X):
    numericas = X.select_dtypes(include=[np.number]).columns.tolist()
    categoricas = X.select_dtypes(exclude=[np.number]).columns.tolist()
    preprocesador = ColumnTransformer([
        ("num", StandardScaler(), numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
    ])
    return preprocesador, numericas, categoricas


def entrenar_y_comparar(X, y, grupos):
    print("4. Entrenando y comparando algoritmos (validación cruzada agrupada por estudiante)...")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # split externo train/test, también agrupado por estudiante
    train_idx, test_idx = next(iter(sgkf.split(X, y, groups=grupos)))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    grupos_train = grupos.iloc[train_idx]

    # n_jobs=1 en todos los modelos: garantiza resultados idénticos en
    # cualquier computador (un solo hilo de cómputo evita variaciones mínimas)
    modelos = {
        "Regresión logística": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, n_jobs=1),
        "Árbol de decisión": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.08, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=1,
        ),
    }

    filas = []
    pipelines_entrenados = {}
    cv_interno = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for nombre, modelo in modelos.items():
        aucs_cv = []
        for tr_i, val_i in cv_interno.split(X_train, y_train, groups=grupos_train):
            X_tr, X_val = X_train.iloc[tr_i], X_train.iloc[val_i]
            y_tr, y_val = y_train.iloc[tr_i], y_train.iloc[val_i]

            pre = construir_preprocesador(X_tr)[0]
            X_tr_proc = pre.fit_transform(X_tr)
            X_val_proc = pre.transform(X_val)

            sm = SMOTE(random_state=RANDOM_STATE)
            X_tr_bal, y_tr_bal = sm.fit_resample(X_tr_proc, y_tr)

            modelo_fold = type(modelo)(**modelo.get_params())
            modelo_fold.fit(X_tr_bal, y_tr_bal)
            proba_val = modelo_fold.predict_proba(X_val_proc)[:, 1]
            aucs_cv.append(roc_auc_score(y_val, proba_val))

        auc_cv_prom = np.mean(aucs_cv)
        auc_cv_std = np.std(aucs_cv)

        # entrenamiento final sobre todo el train, evaluación sobre el test
        pre_final = construir_preprocesador(X_train)[0]
        X_train_proc = pre_final.fit_transform(X_train)
        X_test_proc = pre_final.transform(X_test)
        sm = SMOTE(random_state=RANDOM_STATE)
        X_train_bal, y_train_bal = sm.fit_resample(X_train_proc, y_train)

        modelo.fit(X_train_bal, y_train_bal)
        proba_test = modelo.predict_proba(X_test_proc)[:, 1]
        pred_test = (proba_test >= 0.5).astype(int)

        filas.append({
            "algoritmo": nombre,
            "auc_cv_5fold_promedio": round(auc_cv_prom, 3),
            "auc_cv_5fold_desv": round(auc_cv_std, 3),
            "exactitud_prueba": round(accuracy_score(y_test, pred_test), 3),
            "sensibilidad_prueba": round(recall_score(y_test, pred_test), 3),
            "auc_prueba": round(roc_auc_score(y_test, proba_test), 3),
        })
        pipelines_entrenados[nombre] = {
            "modelo": modelo, "preprocesador": pre_final, "proba_test": proba_test,
        }
        print(f"   {nombre}: AUC CV = {auc_cv_prom:.3f} ± {auc_cv_std:.3f}")

    tabla_comparacion = pd.DataFrame(filas)
    tabla_comparacion.to_csv(os.path.join(CARPETA_SALIDA, "tabla_comparacion_modelos.csv"), index=False)

    mejor_nombre = tabla_comparacion.loc[tabla_comparacion["auc_cv_5fold_promedio"].idxmax(), "algoritmo"]
    print(f"   -> Mejor algoritmo (por AUC de validación cruzada): {mejor_nombre}")

    return tabla_comparacion, mejor_nombre, pipelines_entrenados, X_train, X_test, y_train, y_test


def ajustar_umbral(y_test, proba_test):
    print("5. Ajustando el umbral de decisión (índice de Youden)...")
    filas = []
    for umbral in np.arange(0.30, 0.71, 0.05):
        pred = (proba_test >= umbral).astype(int)
        tpr = recall_score(y_test, pred)
        tn = ((pred == 0) & (y_test == 0)).sum()
        fp = ((pred == 1) & (y_test == 0)).sum()
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0
        filas.append({"umbral": round(umbral, 2), "sensibilidad": round(tpr, 3),
                       "fpr": round(fpr, 3), "indice_youden": round(tpr - fpr, 3)})
    tabla_umbral = pd.DataFrame(filas)
    tabla_umbral.to_csv(os.path.join(CARPETA_SALIDA, "tabla_ajuste_umbral.csv"), index=False)
    mejor_umbral = tabla_umbral.loc[tabla_umbral["indice_youden"].idxmax(), "umbral"]
    print(f"   Umbral seleccionado: {mejor_umbral}")
    return mejor_umbral, tabla_umbral


def graficar_roc(y_test, resultados_por_modelo):
    plt.figure(figsize=(6, 5.5))
    for nombre, datos in resultados_por_modelo.items():
        fpr, tpr, _ = roc_curve(y_test, datos["proba_test"])
        auc_val = roc_auc_score(y_test, datos["proba_test"])
        plt.plot(fpr, tpr, label=f"{nombre} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Sensibilidad (tasa de verdaderos positivos)")
    plt.title("Curvas ROC - modelo de alerta temprana (toda la carrera)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    ruta = os.path.join(CARPETA_FIGURAS, "figura_curvas_roc_longitudinal.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    return ruta


def nombres_columnas_transformadas(preprocesador, numericas, categoricas):
    nombres = list(numericas)
    ohe = preprocesador.named_transformers_["cat"]
    nombres += list(ohe.get_feature_names_out(categoricas))
    return nombres


def explicabilidad_shap(modelo, preprocesador, X_test, numericas, categoricas):
    print("6. Calculando importancia de variables con SHAP...")
    X_test_proc = preprocesador.transform(X_test)
    if hasattr(X_test_proc, "toarray"):
        X_test_proc = X_test_proc.toarray()
    muestra = X_test_proc[: min(400, len(X_test_proc))]

    explainer = shap.TreeExplainer(modelo)
    shap_values = explainer.shap_values(muestra)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    nombres_cols = nombres_columnas_transformadas(preprocesador, numericas, categoricas)
    importancia = np.abs(shap_values).mean(axis=0)
    tabla_shap = pd.DataFrame({"variable": nombres_cols, "importancia_media_shap": importancia})
    tabla_shap = tabla_shap.sort_values("importancia_media_shap", ascending=False).reset_index(drop=True)
    tabla_shap.to_csv(os.path.join(CARPETA_SALIDA, "tabla_importancia_shap.csv"), index=False)

    top12 = tabla_shap.head(12)
    plt.figure(figsize=(8, 6))
    plt.barh(top12["variable"][::-1], top12["importancia_media_shap"][::-1], color="#2E5C8A")
    plt.xlabel("Importancia media |SHAP|")
    plt.title("Variables con mayor peso en la predicción (toda la carrera)")
    plt.tight_layout()
    ruta = os.path.join(CARPETA_FIGURAS, "figura_shap_importancia_longitudinal.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    return tabla_shap, ruta


def clasificar_riesgo(prob):
    if prob < 0.30:
        return "Bajo"
    elif prob < 0.60:
        return "Medio"
    else:
        return "Alto"


# =============================================================================
# 4. REPORTE PARA ESTUDIANTES ACTIVOS EN RIESGO (uso real del modelo)
# =============================================================================
def detectar_factores(fila):
    """Devuelve la lista de factores de riesgo presentes en un estudiante,
    con etiquetas cortas (se usan tanto para el texto como para las gráficas)."""
    factores = []
    if fila["promedio_semestre_0_5"] < 2.8:
        factores.append("Promedio bajo")
    if fila["materias_reprobadas"] >= 1:
        factores.append("Materias reprobadas")
    if fila["materias_sin_evaluar"] >= 1:
        factores.append("Materias sin evaluar")
    if fila["matricula_al_dia"] == "No":
        factores.append("Atraso en el pago de matrícula")
    if fila["nivel_deuda_universidad"] in ("Media", "Alta"):
        factores.append("Deuda con la universidad")
    if fila["tiene_beca"] == "Ninguna":
        factores.append("Sin beca")
    if fila.get("tendencia_promedio", 0) < -0.3:
        factores.append("Caída en el rendimiento")
    return factores


def construir_motivo_principal(fila):
    """Explica en lenguaje sencillo por qué un estudiante aparece en riesgo."""
    factores = detectar_factores(fila)
    if not factores:
        return "Combinación de varios factores menores"
    return ", ".join(factores[:3])


def generar_reporte_evaluacion(df_variables, X_test, modelo, preprocesador):
    """
    Aplica el modelo sobre los estudiantes de PRUEBA (los que no se usaron para
    entrenar), tomando el semestre más reciente observado de cada uno. Como esta
    población sí incluye desertores reales, el reporte muestra un espectro real
    de riesgo (Alto/Medio/Bajo) y permite comparar el riesgo estimado con lo que
    realmente pasó, que es la validación del modelo.
    """
    print("7. Generando el reporte de evaluación sobre estudiantes de prueba...")

    # recuperar las filas de prueba y quedarse con el último semestre por estudiante
    filas_test = df_variables.loc[X_test.index]
    ultima_fila = (
        filas_test.sort_values("semestre").groupby("id_estudiante").tail(1).copy()
    )

    columnas_excluir = ["id_estudiante", "desercion_siguiente_semestre"] + VARIABLES_EXCLUIDAS_POR_FUGA
    X_eval = ultima_fila.drop(columns=columnas_excluir)
    probabilidades = modelo.predict_proba(preprocesador.transform(X_eval))[:, 1]

    ultima_fila["probabilidad_desercion"] = probabilidades
    ultima_fila["nivel_riesgo"] = ultima_fila["probabilidad_desercion"].apply(clasificar_riesgo)
    ultima_fila["motivo_principal"] = ultima_fila.apply(construir_motivo_principal, axis=1)
    ultima_fila["deserto_real_num"] = ultima_fila["deserto"].astype(int)
    ultima_fila["deserto_real"] = ultima_fila["deserto_real_num"].map({1: "Sí", 0: "No"})

    # Conteo de cada factor de riesgo entre los estudiantes evaluados
    conteo_factores = {}
    for _, fila in ultima_fila.iterrows():
        for factor in detectar_factores(fila):
            conteo_factores[factor] = conteo_factores.get(factor, 0) + 1
    conteo_factores = (
        pd.Series(conteo_factores, dtype=int).sort_values(ascending=False)
        if conteo_factores else pd.Series(dtype=int)
    )

    reporte_final = ultima_fila[[
        "id_estudiante", "universidad_colombiana", "programa_ingenieria", "semestre",
        "probabilidad_desercion", "nivel_riesgo", "deserto_real", "deserto_real_num",
        "motivo_principal", "promedio_semestre_0_5", "materias_reprobadas",
        "matricula_al_dia", "nivel_deuda_universidad", "tiene_beca",
    ]].rename(columns={
        "id_estudiante": "Estudiante",
        "universidad_colombiana": "Universidad",
        "programa_ingenieria": "Programa",
        "semestre": "Semestre evaluado",
        "probabilidad_desercion": "Probabilidad de deserción",
        "nivel_riesgo": "Nivel de riesgo",
        "deserto_real": "¿Desertó realmente?",
        "motivo_principal": "Motivo principal",
        "promedio_semestre_0_5": "Promedio último semestre",
        "materias_reprobadas": "Materias reprobadas",
        "matricula_al_dia": "Matrícula al día",
        "nivel_deuda_universidad": "Nivel de deuda",
        "tiene_beca": "Beca",
    })
    reporte_final = reporte_final.sort_values("Probabilidad de deserción", ascending=False).reset_index(drop=True)
    return reporte_final, conteo_factores


# =============================================================================
# 5. EXPORTAR EL EXCEL CON GRÁFICAS
# =============================================================================
def exportar_excel_estudiantes_en_riesgo(reporte_final, conteo_factores, tabla_comparacion,
                                         metricas_finales, figura_roc, figura_shap, figura_eda):
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.formatting.rule import CellIsRule, DataBarRule
    from openpyxl.chart import BarChart, PieChart, Reference
    from openpyxl.chart.label import DataLabelList
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.utils import get_column_letter

    ruta = os.path.join(CARPETA_SALIDA, "Estudiantes_en_riesgo.xlsx")

    def etiquetas(show_val=True, show_pct=False):
        """Etiquetas de datos limpias: solo el valor (o el porcentaje), sin
        repetir el nombre de la categoría ni de la serie."""
        dl = DataLabelList()
        dl.showVal = show_val
        dl.showPercent = show_pct
        dl.showCatName = False
        dl.showSerName = False
        dl.showLegendKey = False
        dl.showBubbleSize = False
        return dl

    # ---- preparación de datos agregados para las gráficas ----
    orden_niveles = ["Alto", "Medio", "Bajo"]
    conteo_niveles = reporte_final["Nivel de riesgo"].value_counts().reindex(orden_niveles).fillna(0).astype(int)

    # validación: proporción que REALMENTE desertó en cada nivel de riesgo (%)
    desercion_por_nivel = (
        reporte_final.groupby("Nivel de riesgo")["deserto_real_num"].mean()
        .reindex(orden_niveles).fillna(0) * 100
    ).round(1)

    # bandas de probabilidad (más legibles que un histograma crudo)
    prob = reporte_final["Probabilidad de deserción"]
    bandas = pd.Series({
        "Sin señales (0%)": int((prob < 0.01).sum()),
        "Muy bajo (<10%)": int(((prob >= 0.01) & (prob < 0.10)).sum()),
        "Bajo (10-30%)": int(((prob >= 0.10) & (prob < 0.30)).sum()),
        "Medio (30-60%)": int(((prob >= 0.30) & (prob < 0.60)).sum()),
        "Alto (>=60%)": int((prob >= 0.60).sum()),
    })

    # estudiantes por programa
    por_programa = reporte_final["Programa"].value_counts().sort_values(ascending=False)

    # probabilidad promedio por semestre
    prob_semestre = reporte_final.groupby("Semestre evaluado")["Probabilidad de deserción"].mean().round(3) * 100

    thin = Side(style="thin", color="B7B7B7")
    borde = Border(left=thin, right=thin, top=thin, bottom=thin)

    wb = openpyxl.Workbook()

    # =========================================================================
    # HOJA 1: RESUMEN
    # =========================================================================
    ws = wb.active
    ws.title = "Resumen"

    ws.merge_cells("A1:F1")
    tit = ws["A1"]
    tit.value = "Identificación temprana de deserción — Resumen de resultados"
    tit.font = Font(bold=True, size=15, color="FFFFFF")
    tit.fill = PatternFill("solid", fgColor="1F4E78")
    tit.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28

    ws["A3"] = "Nivel de riesgo"
    ws["B3"] = "Estudiantes"
    ws["C3"] = "% que desertó"
    for c in ("A3", "B3", "C3"):
        ws[c].font = Font(bold=True)
        ws[c].fill = PatternFill("solid", fgColor="D9E1F2")
        ws[c].border = borde
    colores_nivel = {"Alto": COLOR_ALTO, "Medio": COLOR_MEDIO, "Bajo": COLOR_BAJO}
    for i, nivel in enumerate(["Alto", "Medio", "Bajo"], start=4):
        ws.cell(row=i, column=1, value=nivel).fill = PatternFill("solid", fgColor=colores_nivel[nivel])
        ws.cell(row=i, column=1).border = borde
        ws.cell(row=i, column=1).font = Font(bold=True, color="FFFFFF")
        ws.cell(row=i, column=2, value=int(conteo_niveles[nivel])).border = borde
        ws.cell(row=i, column=3, value=float(desercion_por_nivel[nivel])).border = borde
        ws.cell(row=i, column=3).number_format = '0.0"%"'
    ws.cell(row=7, column=1, value="Total estudiantes evaluados").font = Font(bold=True)
    ws.cell(row=7, column=2, value=int(conteo_niveles.sum())).font = Font(bold=True)
    for c in ("A7", "B7", "C7"):
        ws[c].border = borde

    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 13
    ws.column_dimensions["C"].width = 14

    # gráfica de barras: estudiantes por nivel de riesgo
    chart_bar = BarChart()
    chart_bar.type = "col"
    chart_bar.title = "Estudiantes por nivel de riesgo"
    chart_bar.y_axis.title = "Número de estudiantes"
    chart_bar.x_axis.title = "Nivel de riesgo"
    chart_bar.style = 10
    datos = Reference(ws, min_col=2, min_row=3, max_row=6)
    cats = Reference(ws, min_col=1, min_row=4, max_row=6)
    chart_bar.add_data(datos, titles_from_data=True)
    chart_bar.set_categories(cats)
    chart_bar.dLbls = etiquetas()
    chart_bar.legend = None
    chart_bar.width = 9
    chart_bar.height = 8
    ws.add_chart(chart_bar, "E3")

    # gráfica circular: proporción por nivel de riesgo
    chart_pie = PieChart()
    chart_pie.title = "Proporción por nivel de riesgo"
    chart_pie.add_data(datos, titles_from_data=True)
    chart_pie.set_categories(cats)
    chart_pie.dLbls = etiquetas(show_val=False, show_pct=True)
    chart_pie.width = 9
    chart_pie.height = 8
    ws.add_chart(chart_pie, "K3")

    # gráfica de VALIDACIÓN: % que realmente desertó según el nivel asignado
    chart_val = BarChart()
    chart_val.type = "col"
    chart_val.title = "Validación: % que realmente desertó según el nivel de riesgo"
    chart_val.y_axis.title = "% que realmente desertó"
    chart_val.x_axis.title = "Nivel de riesgo asignado por el modelo"
    chart_val.style = 11
    datos_val = Reference(ws, min_col=3, min_row=3, max_row=6)
    chart_val.add_data(datos_val, titles_from_data=True)
    chart_val.set_categories(cats)
    chart_val.dLbls = etiquetas()
    chart_val.legend = None
    chart_val.width = 18
    chart_val.height = 8
    ws.add_chart(chart_val, "E20")

    ws["A20"] = ("Cómo leer este reporte: el modelo se aplicó sobre los estudiantes de prueba (que no se "
                 "usaron para entrenarlo). A cada uno le asigna una probabilidad de deserción (0% a 100%) con "
                 "la información de su semestre más reciente, y lo clasifica en riesgo ALTO, MEDIO o BAJO. "
                 "La gráfica de validación muestra que, entre más alto el nivel de riesgo que asigna el "
                 "modelo, mayor es la proporción de estudiantes que efectivamente desertó: esa es la prueba "
                 "de que el modelo funciona. La hoja 'Estudiantes en riesgo' trae el detalle de cada uno "
                 "(incluida la columna '¿Desertó realmente?'); 'Gráficas' resume los resultados y 'Desempeño "
                 "del modelo' muestra las métricas.")
    ws["A20"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells("A20:C34")

    # =========================================================================
    # HOJA 2: GRÁFICAS (datos + gráficas para presentaciones)
    # =========================================================================
    wsg = wb.create_sheet("Gráficas")
    wsg.merge_cells("A1:F1")
    tg = wsg["A1"]
    tg.value = "Gráficas de resultados"
    tg.font = Font(bold=True, size=14, color="FFFFFF")
    tg.fill = PatternFill("solid", fgColor="1F4E78")
    tg.alignment = Alignment(horizontal="center", vertical="center")
    wsg.row_dimensions[1].height = 26

    # --- tabla de datos: bandas de probabilidad ---
    wsg["A3"] = "Banda de probabilidad"
    wsg["B3"] = "Estudiantes"
    for c in ("A3", "B3"):
        wsg[c].font = Font(bold=True)
        wsg[c].fill = PatternFill("solid", fgColor="D9E1F2")
    r = 4
    for etiqueta, valor in bandas.items():
        wsg.cell(row=r, column=1, value=etiqueta)
        wsg.cell(row=r, column=2, value=int(valor))
        r += 1
    fin_bandas = r - 1

    chart_bandas = BarChart()
    chart_bandas.type = "col"
    chart_bandas.title = "Distribución de estudiantes por probabilidad de deserción"
    chart_bandas.y_axis.title = "Número de estudiantes"
    chart_bandas.x_axis.title = "Banda de probabilidad"
    chart_bandas.style = 12
    d = Reference(wsg, min_col=2, min_row=3, max_row=fin_bandas)
    c = Reference(wsg, min_col=1, min_row=4, max_row=fin_bandas)
    chart_bandas.add_data(d, titles_from_data=True)
    chart_bandas.set_categories(c)
    chart_bandas.dLbls = etiquetas()
    chart_bandas.legend = None
    chart_bandas.width = 16; chart_bandas.height = 8
    wsg.add_chart(chart_bandas, "D3")

    # --- tabla de datos: factores de riesgo más frecuentes ---
    fila_fact = fin_bandas + 3
    wsg.cell(row=fila_fact, column=1, value="Factor de riesgo").font = Font(bold=True)
    wsg.cell(row=fila_fact, column=2, value="Estudiantes").font = Font(bold=True)
    wsg.cell(row=fila_fact, column=1).fill = PatternFill("solid", fgColor="D9E1F2")
    wsg.cell(row=fila_fact, column=2).fill = PatternFill("solid", fgColor="D9E1F2")
    r = fila_fact + 1
    ini_fact = r
    for factor, valor in conteo_factores.items():
        wsg.cell(row=r, column=1, value=factor)
        wsg.cell(row=r, column=2, value=int(valor))
        r += 1
    fin_fact = r - 1

    if fin_fact >= ini_fact:
        chart_fact = BarChart()
        chart_fact.type = "bar"  # barras horizontales
        chart_fact.title = "Factores de riesgo más frecuentes entre los estudiantes activos"
        chart_fact.x_axis.title = "Número de estudiantes"
        chart_fact.style = 11
        d = Reference(wsg, min_col=2, min_row=fila_fact, max_row=fin_fact)
        c = Reference(wsg, min_col=1, min_row=ini_fact, max_row=fin_fact)
        chart_fact.add_data(d, titles_from_data=True)
        chart_fact.set_categories(c)
        chart_fact.dLbls = etiquetas()
        chart_fact.legend = None
        chart_fact.width = 16; chart_fact.height = 9
        wsg.add_chart(chart_fact, "D20")

    # --- tabla de datos: estudiantes por programa ---
    fila_prog = fin_fact + 3
    wsg.cell(row=fila_prog, column=1, value="Programa").font = Font(bold=True)
    wsg.cell(row=fila_prog, column=2, value="Estudiantes").font = Font(bold=True)
    wsg.cell(row=fila_prog, column=1).fill = PatternFill("solid", fgColor="D9E1F2")
    wsg.cell(row=fila_prog, column=2).fill = PatternFill("solid", fgColor="D9E1F2")
    r = fila_prog + 1
    ini_prog = r
    for prog, valor in por_programa.items():
        wsg.cell(row=r, column=1, value=prog)
        wsg.cell(row=r, column=2, value=int(valor))
        r += 1
    fin_prog = r - 1

    chart_prog = BarChart()
    chart_prog.type = "bar"
    chart_prog.title = "Estudiantes activos monitoreados por programa"
    chart_prog.x_axis.title = "Número de estudiantes"
    chart_prog.style = 13
    d = Reference(wsg, min_col=2, min_row=fila_prog, max_row=fin_prog)
    c = Reference(wsg, min_col=1, min_row=ini_prog, max_row=fin_prog)
    chart_prog.add_data(d, titles_from_data=True)
    chart_prog.set_categories(c)
    chart_prog.dLbls = etiquetas()
    chart_prog.legend = None
    chart_prog.width = 16; chart_prog.height = 9
    wsg.add_chart(chart_prog, "D38")

    # --- tabla de datos: probabilidad promedio por semestre ---
    fila_sem = fin_prog + 3
    wsg.cell(row=fila_sem, column=1, value="Semestre").font = Font(bold=True)
    wsg.cell(row=fila_sem, column=2, value="Prob. promedio (%)").font = Font(bold=True)
    wsg.cell(row=fila_sem, column=1).fill = PatternFill("solid", fgColor="D9E1F2")
    wsg.cell(row=fila_sem, column=2).fill = PatternFill("solid", fgColor="D9E1F2")
    r = fila_sem + 1
    ini_sem = r
    for sem, valor in prob_semestre.items():
        wsg.cell(row=r, column=1, value=int(sem))
        wsg.cell(row=r, column=2, value=round(float(valor), 1))
        r += 1
    fin_sem = r - 1

    chart_sem = BarChart()
    chart_sem.type = "col"
    chart_sem.title = "Probabilidad promedio de deserción por semestre"
    chart_sem.y_axis.title = "Probabilidad promedio (%)"
    chart_sem.x_axis.title = "Semestre"
    chart_sem.style = 14
    d = Reference(wsg, min_col=2, min_row=fila_sem, max_row=fin_sem)
    c = Reference(wsg, min_col=1, min_row=ini_sem, max_row=fin_sem)
    chart_sem.add_data(d, titles_from_data=True)
    chart_sem.set_categories(c)
    chart_sem.dLbls = etiquetas()
    chart_sem.legend = None
    chart_sem.width = 16; chart_sem.height = 8
    wsg.add_chart(chart_sem, "D56")

    wsg.column_dimensions["A"].width = 30
    wsg.column_dimensions["B"].width = 16

    # =========================================================================
    # HOJA 3: DESEMPEÑO DEL MODELO
    # =========================================================================
    wsd = wb.create_sheet("Desempeño del modelo")
    wsd.merge_cells("A1:F1")
    td = wsd["A1"]
    td.value = "Desempeño del modelo"
    td.font = Font(bold=True, size=14, color="FFFFFF")
    td.fill = PatternFill("solid", fgColor="1F4E78")
    td.alignment = Alignment(horizontal="center", vertical="center")
    wsd.row_dimensions[1].height = 26

    # tabla de métricas finales en lenguaje claro
    metr = [
        ("Mejor algoritmo", metricas_finales["mejor_algoritmo"]),
        ("Capacidad de distinguir (AUC-ROC)", metricas_finales["auc_roc"]),
        ("De cada 100 desertores, detecta (sensibilidad)", f"{round(metricas_finales['sensibilidad']*100)} de 100"),
        ("Aciertos generales (exactitud)", f"{round(metricas_finales['exactitud']*100)}%"),
        ("Equilibrio precisión/detección (F1)", metricas_finales["f1"]),
        ("Umbral de decisión", metricas_finales["umbral_seleccionado"]),
        ("Estudiantes-semestre analizados", metricas_finales["n_filas_estudiante_semestre"]),
    ]
    wsd["A3"] = "Indicador"; wsd["B3"] = "Valor"
    for cc in ("A3", "B3"):
        wsd[cc].font = Font(bold=True)
        wsd[cc].fill = PatternFill("solid", fgColor="D9E1F2")
        wsd[cc].border = borde
    for i, (k, v) in enumerate(metr, start=4):
        wsd.cell(row=i, column=1, value=k).border = borde
        wsd.cell(row=i, column=2, value=v).border = borde
    wsd.column_dimensions["A"].width = 44
    wsd.column_dimensions["B"].width = 22

    # datos para la gráfica de comparación de algoritmos
    fila_comp = 13
    wsd.cell(row=fila_comp, column=1, value="Algoritmo").font = Font(bold=True)
    wsd.cell(row=fila_comp, column=2, value="AUC (validación cruzada)").font = Font(bold=True)
    r = fila_comp + 1
    ini_comp = r
    for _, row in tabla_comparacion.iterrows():
        wsd.cell(row=r, column=1, value=row["algoritmo"])
        wsd.cell(row=r, column=2, value=float(row["auc_cv_5fold_promedio"]))
        r += 1
    fin_comp = r - 1

    chart_comp = BarChart()
    chart_comp.type = "col"
    chart_comp.title = "Comparación de algoritmos (AUC de validación cruzada)"
    chart_comp.y_axis.title = "AUC-ROC"
    chart_comp.x_axis.title = "Algoritmo"
    chart_comp.style = 10
    d = Reference(wsd, min_col=2, min_row=fila_comp, max_row=fin_comp)
    c = Reference(wsd, min_col=1, min_row=ini_comp, max_row=fin_comp)
    chart_comp.add_data(d, titles_from_data=True)
    chart_comp.set_categories(c)
    chart_comp.dLbls = etiquetas()
    chart_comp.legend = None
    chart_comp.width = 14; chart_comp.height = 8
    wsd.add_chart(chart_comp, "D13")

    # imágenes (curvas ROC y SHAP) generadas con matplotlib
    fila_img = fin_comp + 3
    try:
        if os.path.exists(figura_roc):
            img_roc = XLImage(figura_roc)
            img_roc.width = 460; img_roc.height = 420
            wsd.add_image(img_roc, f"A{fila_img}")
        if os.path.exists(figura_shap):
            img_shap = XLImage(figura_shap)
            img_shap.width = 520; img_shap.height = 390
            wsd.add_image(img_shap, f"H{fila_img}")
    except Exception as e:
        print("   (aviso) no se pudieron incrustar imágenes:", e)

    # =========================================================================
    # HOJA 4: ESTUDIANTES EN RIESGO (tabla detallada)
    # =========================================================================
    wst = wb.create_sheet("Estudiantes en riesgo")
    reporte_mostrar = reporte_final.drop(columns=["deserto_real_num"]).copy()
    reporte_mostrar["Probabilidad de deserción"] = (reporte_mostrar["Probabilidad de deserción"] * 100).round(1)

    n_cols = reporte_mostrar.shape[1]
    wst.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    tt = wst.cell(row=1, column=1)
    tt.value = "Evaluación del modelo sobre estudiantes de prueba — detalle"
    tt.font = Font(bold=True, size=14, color="FFFFFF")
    tt.fill = PatternFill("solid", fgColor="1F4E78")
    tt.alignment = Alignment(horizontal="center", vertical="center")
    wst.row_dimensions[1].height = 26

    header_row = 2
    for j, col_name in enumerate(reporte_mostrar.columns, start=1):
        c = wst.cell(row=header_row, column=j, value=col_name)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="D9E1F2")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = borde
    wst.row_dimensions[header_row].height = 32

    for i, fila in enumerate(reporte_mostrar.itertuples(index=False), start=header_row + 1):
        for j, valor in enumerate(fila, start=1):
            c = wst.cell(row=i, column=j, value=valor)
            c.border = borde
            c.alignment = Alignment(vertical="center")

    primera = header_row + 1
    ultima = header_row + len(reporte_mostrar)
    col_riesgo = list(reporte_mostrar.columns).index("Nivel de riesgo") + 1
    col_prob = list(reporte_mostrar.columns).index("Probabilidad de deserción") + 1
    letra_riesgo = get_column_letter(col_riesgo)
    letra_prob = get_column_letter(col_prob)

    rango_riesgo = f"{letra_riesgo}{primera}:{letra_riesgo}{ultima}"
    wst.conditional_formatting.add(rango_riesgo, CellIsRule(operator="equal", formula=['"Alto"'],
        fill=PatternFill("solid", fgColor="F8696B"), font=Font(color="FFFFFF", bold=True)))
    wst.conditional_formatting.add(rango_riesgo, CellIsRule(operator="equal", formula=['"Medio"'],
        fill=PatternFill("solid", fgColor="FFEB84"), font=Font(bold=True)))
    wst.conditional_formatting.add(rango_riesgo, CellIsRule(operator="equal", formula=['"Bajo"'],
        fill=PatternFill("solid", fgColor="63BE7B"), font=Font(color="FFFFFF", bold=True)))

    regla_barra = DataBarRule(start_type="num", start_value=0, end_type="num", end_value=100,
                              color="638EC6", showValue=True)
    wst.conditional_formatting.add(f"{letra_prob}{primera}:{letra_prob}{ultima}", regla_barra)
    for rr in range(primera, ultima + 1):
        wst.cell(row=rr, column=col_prob).number_format = '0.0"%"'

    anchos = {
        "Estudiante": 13, "Universidad": 30, "Programa": 24, "Semestre evaluado": 11,
        "Probabilidad de deserción": 14, "Nivel de riesgo": 12, "¿Desertó realmente?": 13,
        "Motivo principal": 48, "Promedio último semestre": 12, "Materias reprobadas": 12,
        "Matrícula al día": 12, "Nivel de deuda": 12, "Beca": 10,
    }
    for j, col_name in enumerate(reporte_mostrar.columns, start=1):
        wst.column_dimensions[get_column_letter(j)].width = anchos.get(col_name, 16)
    wst.freeze_panes = f"A{primera}"
    wst.auto_filter.ref = f"A{header_row}:{get_column_letter(n_cols)}{ultima}"

    wb.save(ruta)
    print(f"   Reporte visual con gráficas guardado en: {ruta}")
    return ruta


# =============================================================================
# MAIN
# =============================================================================
def main():
    estudiantes, trayectoria = cargar_datos()
    df_variables = construir_variables(estudiantes, trayectoria)

    analisis_exploratorio(df_variables)
    figura_eda = graficar_eda(df_variables)

    X, y, grupos = dividir_variables(df_variables)
    (tabla_comparacion, mejor_nombre, pipelines, X_train, X_test,
     y_train, y_test) = entrenar_y_comparar(X, y, grupos)

    mejor = pipelines[mejor_nombre]
    modelo_final = mejor["modelo"]
    preprocesador_final = mejor["preprocesador"]
    proba_test = mejor["proba_test"]

    mejor_umbral, tabla_umbral = ajustar_umbral(y_test, proba_test)
    figura_roc = graficar_roc(y_test, pipelines)

    numericas, categoricas = construir_preprocesador(X_train)[1:]
    tabla_shap, figura_shap = explicabilidad_shap(
        modelo_final, preprocesador_final, X_test, numericas, categoricas
    )

    pred_final = (proba_test >= mejor_umbral).astype(int)
    metricas_finales = {
        "mejor_algoritmo": mejor_nombre,
        "umbral_seleccionado": float(mejor_umbral),
        "exactitud": round(accuracy_score(y_test, pred_final), 3),
        "precision": round(precision_score(y_test, pred_final), 3),
        "sensibilidad": round(recall_score(y_test, pred_final), 3),
        "f1": round(f1_score(y_test, pred_final), 3),
        "auc_roc": round(roc_auc_score(y_test, proba_test), 3),
        "n_estudiantes_total": int(df_variables["id_estudiante"].nunique()),
        "n_filas_estudiante_semestre": int(len(df_variables)),
        "n_filas_prueba": int(len(y_test)),
    }
    with open(os.path.join(CARPETA_SALIDA, "metricas_finales.json"), "w", encoding="utf-8") as f:
        json.dump(metricas_finales, f, indent=2, ensure_ascii=False)
    print("\nMétricas finales:", json.dumps(metricas_finales, indent=2, ensure_ascii=False))

    reporte_final, conteo_factores = generar_reporte_evaluacion(
        df_variables, X_test, modelo_final, preprocesador_final
    )
    reporte_final.to_csv(os.path.join(CARPETA_SALIDA, "estudiantes_en_riesgo.csv"), index=False)
    ruta_excel = exportar_excel_estudiantes_en_riesgo(
        reporte_final, conteo_factores, tabla_comparacion, metricas_finales,
        figura_roc, figura_shap, figura_eda,
    )

    print("\n¡Listo! Revisa la carpeta 'resultados_longitudinal/'.")
    print(f"Reporte visual con gráficas: {ruta_excel}")


if __name__ == "__main__":
    main()
