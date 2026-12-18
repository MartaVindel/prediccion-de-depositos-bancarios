# prediccion-de-depositos-bancarios

Clasificación binaria para predecir si un cliente de un banco **contratará un depósito a plazo**, a partir de datos de una campaña de marketing. El notebook recorre todo el flujo de trabajo: análisis exploratorio, preprocesado con *pipelines*, comparación de modelos con ajuste de hiperparámetros, estimación del rendimiento futuro y exportación del modelo final.

### Datos

11 000 clientes, 17 variables originales (más una creada, `contactado`) y objetivo `deposit` (sí/no), con clases balanceadas. Tipos de variable:

- **Numéricas:** `age`, `balance`, `campaign`, `duration`, `pdays`, `previous`
- **Categóricas:** `job`, `marital`, `default`, `housing`, `loan`, `contact`, `poutcome`
- **Ordinales:** `education`, `month`, `day`

Los datos no se incluyen en el repositorio.

### Metodología

1. **EDA simplificado:** tipos de variables, cardinalidad (solo `job` es de alta cardinalidad), valores faltantes (`job`, `marital` y `pdays`), columnas constantes o tipo ID, balance de clases.
2. **Tratamiento de `pdays`:** el valor `-1` (cliente no contactado antes) se convierte en valor faltante y se crea la variable binaria `contactado`.
3. **Evaluación:** *accuracy* (clases balanceadas) y matriz de confusión al final.
   - Externa: *holdout* 2/3 entrenamiento, 1/3 test. El test no se toca hasta elegir el modelo, para evitar *information leakage*.
   - Interna: validación cruzada de 5 folds sobre entrenamiento, tanto para comparar modelos como para ajustar hiperparámetros con `GridSearchCV`.
4. **Preprocesado en `Pipeline` + `ColumnTransformer`:** imputación (mediana / moda), *one-hot* para categóricas, codificación ordinal y comparación de escaladores (MinMax, Standard, Robust) para los modelos que lo necesitan.
5. **Modelos comparados**, cada uno con hiperparámetros por defecto y ajustados: modelo trivial (`DummyClassifier`), KNN, árbol de decisión, regresión logística sin regularización y con L1, SVM, Random Forest y Gradient Boosting.
6. **Interpretabilidad:** relevancia de variables con la regresión logística L1 y con Random Forest.

### Resultados

- Los métodos basados en conjuntos (*ensembles*) mejoran a KNN, árboles individuales, regresión logística y SVM. El mejor árbol individual era el de hiperparámetros ajustados.
- En SVM, el ajuste de hiperparámetros tiene un coste computacional muy alto y no mejora de forma apreciable.
- **Mejor modelo: Gradient Boosting con hiperparámetros ajustados.**
  - Accuracy en validación cruzada: **0.8610**
  - Accuracy estimada en test: **0.8664**
- El análisis de la matriz de confusión destaca los falsos negativos (clientes que sí contratarían pero se predice que no) como el error más costoso en un contexto real.

El modelo final se reentrena con todos los datos y se exporta con `joblib`, junto con metadatos de las variables (tipos, rangos y opciones), listo para alimentar una interfaz con **Streamlit**.

### Estructura

```
bank_deposit_prediction.ipynb      # Notebook principal (EDA, modelos, modelo final)
competition_predictions.ipynb      # Predicciones sobre el dataset de competición de la asignatura
app.py                             # App de Streamlit
requirements.txt
```

### Instalación y uso

```bash
# Clonar el repositorio
pip install -r requirements.txt
```

1. Coloca el archivo de datos en la misma carpeta que el notebook.
2. Ejecuta `bank_deposit_prediction.ipynb` de principio a fin. La última sección entrena el modelo con todos los datos y genera `modelo_final.joblib` (pipeline + metadatos de las variables).
3. Lanza la app:
 
```bash
streamlit run app.py
```

### Aviso

Proyecto académico de tercer curso para la asignatura *Machine Learning* (Universidad Carlos III de Madrid).

### Autoras

Marta Vindel Navas · Paula Martínez Lechón
