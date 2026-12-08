# DMEyF 2026 · Competencia 2 · Experimentos colaborativos (Pagnotta – Zappala)

Feature engineering automático para predecir la baja de clientes (BAJA+2) en 202106. Comparamos un baseline contra tres conjuntos de columnas nuevas, con 10 semillas primigenias y Wilcoxon pareado.

## Modelos

| Modelo | Qué agrega al baseline | Columnas |
|---|---|---|
| **BASE** | `BF_nuevo` de la cátedra: data quality, lag1, lag2, delta1 y delta2 | 762 |
| **F** | 500 columnas de fuerza bruta (+ − × ÷ entre variables, en dos rondas), filtradas con canaritos | 1.262 |
| **G** | 310 columnas: 202 de fuerza bruta y 108 fórmulas de gplearn, filtradas con canaritos | 1.072 |
| **H** | 231 fórmulas elegidas con featuristic (algoritmo genético de selección) | 993 |

## Configuración común (C2v3)
- `config_nuevo.yaml` de la cátedra: train y train_final 201901–202104 (28 meses), predicción 202106.
- Búsqueda de hiperparámetros con 12 puntos (`num_iterations` 64–4.096, `num_leaves` 16–2.048, `min_sum_hessian_in_leaf` 1e-6–0,1), `kmaldicion` 1.
- Undersampling 0,1, partición 70/30, ensamble final de 10 semillas.
- **Ganancia:** máximo de la media móvil centrada (1.001 filas) de la curva de ganancia del ensamble en 202106.
- **10 semillas primigenias:** 477461, 773897, 983771, 831559, 742783, 408857, 884417, 601201, 192629, 218287. Cada una corre el pipeline completo: partición, búsqueda y ensamble.

## Resultados (ganancia en millones, 10 primigenias)

| | Gana a BASE | Media − BASE | Wilcoxon, dos colas | Wilcoxon, una cola (derecha) |
|---|---|---|---|---|
| G | 8 de 10 | +2,30 | 0,1055 | 0,0527 |
| H | 7 de 10 | +1,70 | 0,2324 | 0,1162 |
| F | 7 de 10 | +2,78 | 0,0645 | **0,0322** |

Friedman (BASE, G, H, F): p = 0,197. La prueba a una cola es a derecha: H1 = ganancia del modelo − ganancia de BASE > 0.

## Contenido
- `notebooks/C2v3_<MODELO>_P477461.ipynb`: notebook en R de cada modelo, para la primigenia 477461. Las de las otras 9 primigenias son idénticas salvo la semilla.
- `notebooks/config_nuevo.yaml`: la configuración que leen las cuatro notebooks (`yaml::read_yaml("config_nuevo.yaml", eval.expr = TRUE)`). Es el `config_nuevo.yaml` de la cátedra, sin cambios. Cada notebook pisa solo dos cosas, en la celda "C2v3: parámetros de esta corrida": la semilla primigenia y el nombre del experimento (`C2v3-<MODELO>-P<primigenia>`). Esa celda además verifica que el yaml tenga train y train_final 201901–202104, future 202106, 12 evaluaciones de la BO, `kmaldicion` 1 y 10 semillas finales, y frena si no coincide.
- `notebooks/C2_GEN_python.ipynb`: notebook en **Python** (experimento HT4960-C2-GEN-PY) donde corrimos gplearn y featuristic. Genera las fórmulas y las guarda en CSV, con su traducción a R (`formula_R`). No entrena el modelo final ni mide en 202106.
- `exp/HT4960-C2-FG/` y `exp/HT4960-C2-GEN-PY/`: los CSV que leen las notebooks de R. Son la salida de la fuerza bruta con canaritos (en R) y de gplearn/featuristic (en Python), tal como quedaron en el bucket:
  - `canarito_final_F.csv` (F), `canarito_G.csv` (G) y `definiciones_columnas.csv` (F y G);
  - `candidatas_gplearn.csv` (G) y `formulas_seleccionadas.csv` (H).
- `variables/variables_F.csv`, `variables_G.csv`, `variables_H.csv`: las columnas nuevas de cada experimento, con su expresión.
  - Fuerza bruta: `r1_` (ronda 1), `r2_` (ronda 2); los prefijos `lag1`, `lag2`, `delta1` y `delta2` se calculan por fila anterior del mismo cliente.
  - gplearn (`gp_`): sintaxis de gplearn (`add`, `div`, `inv`, ...). Los NA de entrada pasan a 0, y `div`, `log` e `inv` son las funciones protegidas de gplearn.
  - H: `formula` (featuristic) y `formula_R` (tal como se calcula en la notebook).

## Cómo correr
Las notebooks de C2v3 (BASE, F, G y H) son todas en **R** y no llaman a Python: leen los CSV de `exp/` y calculan las fórmulas en R.

Estructura de carpetas, igual a la del bucket (las rutas del yaml son `../datasets` y `../exp`, relativas a la carpeta desde donde se corre):

```
b1/
├── datasets/   ← competencia_02.csv, config_nuevo.yaml y la notebook a correr (se ejecuta desde acá)
└── exp/        ← copiar acá HT4960-C2-FG/ y HT4960-C2-GEN-PY/ de este repo
```

Las notebooks esperan el bucket de la cátedra montado en `~/buckets/b1`, con `datasets/competencia_02.csv` y `datasets/config_nuevo.yaml` (copiar ahí el de `notebooks/`). F y G leen además sus listas de `exp/HT4960-C2-FG/`. Se ejecutan con kernel `ir`:

```
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=ir --ExecutePreprocessor.timeout=-1 C2v3_BASE_P477461.ipynb
```

Requisitos aproximados por corrida: 2 vCPU, 128 GB de RAM y 256 GB de disco; 20 a 40 h según el modelo.
