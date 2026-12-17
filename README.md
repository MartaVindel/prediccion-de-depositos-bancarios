# prediccion-de-depositos-bancarios

[Español](#español) · [English](#english)

---

## Español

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
4. **Preprocesado en `Pipeline` + `ColumnTransformer`:** imputación (mediana / moda), *one-hot* para categóricas, codificación ordinal y comparación de escaladores para los modelos que lo necesitan.
5. **Modelos comparados**, cada uno con hiperparámetros por defecto y ajustados: modelo trivial (`DummyClassifier`), KNN, árbol de decisión, regresión logística con regularización L1, SVM, Random Forest y Gradient Boosting.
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
notebooks/
  bank_deposit_prediction.ipynb
requirements.txt
```

### Instalación y uso

```bash
git clone https://github.com/<tu-usuario>/bank-deposit-prediction.git
cd bank-deposit-prediction
pip install -r requirements.txt
jupyter notebook notebooks/bank_deposit_prediction.ipynb
```

Coloca el fichero de datos (`bank_X.pkl`) en la ruta que espera el notebook. Dependencias principales: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`.

### Aviso

Proyecto académico de tercer curso para la asignatura *Machine Learning* (Universidad Carlos III de Madrid).

### Autoras

Marta Vindel Navas · Paula Martínez Lechón

---

## English

Binary classification to predict whether a bank customer will **subscribe to a term deposit**, based on marketing-campaign data. The notebook covers the full workflow: exploratory analysis, preprocessing with pipelines, model comparison with hyperparameter tuning, future-performance estimation and export of the final model.

### Data

11,000 customers, 17 original variables (plus one engineered feature, `contactado`) and target `deposit` (yes/no), with balanced classes. Variable types:

- **Numerical:** `age`, `balance`, `campaign`, `duration`, `pdays`, `previous`
- **Categorical:** `job`, `marital`, `default`, `housing`, `loan`, `contact`, `poutcome`
- **Ordinal:** `education`, `month`, `day`

The data is not included in the repository.

### Methodology

1. **Simplified EDA:** variable types, cardinality (only `job` is high-cardinality), missing values (`job`, `marital` and `pdays`), constant or ID-like columns, class balance.
2. **Handling `pdays`:** the value `-1` (customer not previously contacted) is converted to a missing value and a binary feature `contactado` is created.
3. **Evaluation:** *accuracy* (balanced classes) plus a confusion matrix at the end.
   - Outer: holdout, 2/3 train and 1/3 test. The test set is untouched until the model is chosen, to avoid information leakage.
   - Inner: 5-fold cross-validation on the training set, used both to compare models and to tune hyperparameters with `GridSearchCV`.
4. **Preprocessing with `Pipeline` + `ColumnTransformer`:** imputation (median / mode), one-hot encoding for categorical variables, ordinal encoding, and a comparison of scalers for the models that need one.
5. **Models compared**, each with default and tuned hyperparameters: baseline (`DummyClassifier`), KNN, decision tree, L1-regularised logistic regression, SVM, Random Forest and Gradient Boosting.
6. **Interpretability:** feature relevance from L1 logistic regression and Random Forest.

### Results

- Ensemble methods outperform KNN, single trees, logistic regression and SVM. The best single tree was the one with tuned hyperparameters.
- For SVM, hyperparameter tuning is very expensive computationally and gives no noticeable improvement.
- **Best model: Gradient Boosting with tuned hyperparameters.**
  - Cross-validation accuracy: **0.8610**
  - Estimated test accuracy: **0.8664**
- The confusion matrix analysis highlights false negatives (customers who would subscribe but are predicted not to) as the costliest error in a real setting.

The final model is retrained on all the data and exported with `joblib`, together with feature metadata (types, ranges and options), ready to power a **Streamlit** interface.

### Structure

```
notebooks/
  bank_deposit_prediction.ipynb
requirements.txt
```

### Installation and usage

```bash
git clone https://github.com/<your-username>/bank-deposit-prediction.git
cd bank-deposit-prediction
pip install -r requirements.txt
jupyter notebook notebooks/bank_deposit_prediction.ipynb
```

Place the data file (`bank_10.pkl`) at the path the notebook expects. Main dependencies: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`.

### Disclaimer

Third-year academic project for the *Machine Learning* course at Universidad Carlos III de Madrid.

### Authors

Marta Vindel Navas · Paula Martínez Lechón
