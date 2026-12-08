# Genera C2v3_EPICM2_P<prim> + config-epicm2-P<prim>.yaml a partir de EPICM (ya generada por hacer_epic.py).
# EPICM2 (Kevin, 2026-12-07 22:04) = EPICM con dos cambios:
#   1. SIN lag 12 ni delta 12 (quedan lag/delta 1 y 2). Es el cambio que más le interesa medir.
#   2. Se borra SOLO la cruda `internet` (tmobile_app y cmobile_app_trx se quedan); se siguen borrando los 4 FE del Grupo A
#      que involucran internet, tmobile_app o cmobile_app_trx.
#   Igual que EPICM: 78 FE del Grupo A, promedio histórico sin el mes actual, pesos 0,5^(meses desde 201901/6).
# (07/12 22:13 Kevin: SIN final para Kaggle hasta confirmar que gana en 202106; el código queda desactivado)
# Agregado (Kevin: "que la que gane alcance para predecir 202108"): después del final de C2v3 (train 201901-202104 -> 202106),
#   un segundo final para Kaggle: mismos hiperparámetros, train 201901-202106 (con pesos), 128 semillas -> predice 202108.
#   Escribe prob_202108.csv (probabilidad promedio por cliente) y los cortes 8000..15000 de a 500.
import json, copy
P = [477461, 773897, 983771, 831559, 742783, 408857, 884417, 601201, 192629, 218287]
src = lambda c: ''.join(c['source'])
def poner(c, t): c['source'] = t.splitlines(keepends=True)
def celda(tipo, id_, t):
    c = {'cell_type': tipo, 'id': id_, 'metadata': {}, 'source': []}
    if tipo == 'code': c.update(execution_count=None, outputs=[])
    poner(c, t); return c
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a)); return s.replace(a, b)

MESES_K = [y * 100 + m for y in (2019, 2020, 2021) for m in range(1, 13) if y * 100 + m <= 202106]
assert MESES_K[0] == 201901 and MESES_K[-1] == 202106 and len(MESES_K) == 30

KAGGLE = r'''# ===== EPICM2 · Final para Kaggle: train 201901-202106 (con pesos) -> predice 202108 =====
# Mismos hiperparámetros que el final de C2v3 (mejor punto de la BO, con hp_conversion) y las mismas 128 semillas.
# Retoma: los modelitos ya guardados en ./modelitos_kaggle/ no se vuelven a entrenar.
bitacora("Kaggle START")
rm(list = Filter(exists, c("dtrain_final"))); gc(full = TRUE, verbose = FALSE)
dataset_kaggle <- rbindlist(list(dataset_train_final[, setdiff(names(dataset_train_final), c("azar", "training")), with = FALSE],
                                 dkaggle_extra[, setdiff(names(dkaggle_extra), c("azar", "training")), with = FALSE]), use.names = TRUE)
rm(dataset_train_final, dkaggle_extra); gc(full = TRUE, verbose = FALSE)
stopifnot(setequal(unique(dataset_kaggle$foto_mes), PARAM$train_kaggle), !anyNA(dataset_kaggle$clase_ternaria))

set.seed(PARAM$semilla_primigenia, kind = "L'Ecuyer-CMRG")
dataset_kaggle[, azar := runif(.N)]
dataset_kaggle[, training := as.integer(azar <= PARAM$undersampling_final | clase_ternaria %in% c("BAJA+1", "BAJA+2"))]
print(dataset_kaggle[training == 1L, .N, foto_mes][order(foto_mes)])
dtrain_kaggle <- lgb.Dataset(
  data = data.matrix(dataset_kaggle[training == 1L, campos_buenos, with = FALSE]),
  label = dataset_kaggle[training == 1L, clase01],
  weight = if (PARAM$etapa$pesos_pasado) peso_mes(dataset_kaggle[training == 1L, foto_mes]) else NULL
)
rm(dataset_kaggle); gc(full = TRUE, verbose = FALSE)

ra1 <- PARAM$BO_ranking[1]
param_k <- modifyList(PARAM$lgbm$param_fijos, as.list(tb_bayesiana[ra1]))
if (PARAM$hp_conversion == TRUE)
  param_k$min_sum_hessian_in_leaf <- param_k$min_sum_hessian_in_leaf * (PARAM$undersampling_final / PARAM$trainingstrategy$undersampling)

X_kaggle <- data.matrix(dfuture_kaggle[, campos_buenos, with = FALSE])
tb_kaggle <- copy(dfuture_kaggle[, list(numero_de_cliente, foto_mes)])
tb_kaggle[, prob := 0.0]
dir.create("modelitos_kaggle", showWarnings = FALSE)
for (j in seq_along(PARAM$semillas_final)) {
  sem <- PARAM$semillas_final[j]
  archivo <- paste0("./modelitos_kaggle/modelito_s", sem, ".txt")
  if (file.exists(archivo)) {
    mk <- lgb.load(archivo)
  } else {
    ps <- param_k; ps$seed <- sem
    mk <- lgb.train(data = dtrain_kaggle, param = ps)
    lgb.save(booster = mk, filename = archivo)
  }
  tb_kaggle[, prob := prob + predict(mk, X_kaggle)]
  rm(mk); gc(verbose = FALSE)
  bitacora(paste0("Kaggle Training  iter= ", j))
}
tb_kaggle[, prob := prob / length(PARAM$semillas_final)]
fwrite(tb_kaggle[, list(numero_de_cliente, foto_mes, prob)], "prob_202108.csv")
setorder(tb_kaggle, -prob)
dir.create("kaggle", showWarnings = FALSE)
for (corte in seq(8000, 15000, by = 500)) {
  tb_kaggle[, Predicted := as.integer(.I <= corte)]
  fwrite(tb_kaggle[, list(numero_de_cliente, Predicted)], paste0("kaggle/", PARAM$experimento, "_", corte, ".csv"))
}
cat("Kaggle:", nrow(tb_kaggle), "clientes de 202108 | prob_202108.csv y", length(seq(8000, 15000, by = 500)), "cortes en kaggle/\n")
bitacora("Kaggle END")'''

for p in P:
    y = open(f'config-epicm-P{p}.yaml').read()
    y = rep(y, f'exp_name: "C2v3-EPICM-P{p}"', f'exp_name: "C2v3-EPICM2-P{p}"')
    y = rep(y, '  variables_borrar: ["internet", "tmobile_app", "cmobile_app_trx"]   # EPICM: crudas y los FE que las usan\n',
            '  variables_borrar: ["internet"]   # EPICM2: solo la cruda internet (los 4 FE que usan internet/tmobile_app/cmobile_app_trx se borran igual)\n')
    if False: y = rep(y, '  future: [202106]\n', '  future: [202106]\n  train_kaggle: [' + ','.join(map(str, MESES_K)) + ']   # EPICM2: final para Kaggle\n  future_kaggle: [202108]\n')
    assert y.isascii()
    open(f'config-epicm2-P{p}.yaml', 'w').write(y)

    nb = json.load(open(f'C2v3_EPICM_P{p}.ipynb', encoding='utf-8')); nuevas = []
    for c in nb['cells']:
        s = src(c); i = c.get('id')
        if i == '47a723e9':
            s = rep(s, f'**C2v3 · EPICM · primigenia {p}.**', f'**C2v3 · EPICM2 · primigenia {p}.** EPICM **sin lag/delta 12** y borrando **solo la cruda `internet`** (siguen afuera los 4 FE que usan internet/tmobile_app/cmobile_app_trx); Solo mide en 202106 (Kevin: primero confirmar que le gana a EPIC/EPICM; sin final para Kaggle). Base EPICM:')
        elif i == '1e636e4c-ae78-4032-9732-a4d0ad476978':
            s = rep(s, f'"config-epicm-P{p}.yaml"', f'"config-epicm2-P{p}.yaml"')
        elif i == '0dfe45ee' and False:
            s = rep(s, 'PARAM$future <-  config$produccion$future\n', 'PARAM$future <-  config$produccion$future\nPARAM$train_kaggle <- config$produccion$train_kaggle    # EPICM2\nPARAM$future_kaggle <- config$produccion$future_kaggle  # EPICM2\n')
        elif i == 'e246fd31':
            s = rep(s, '  dataset[, (paste0(campos_lag, "_lag12")) := shift(.SD, n = 12, fill = NA, type = "lag"), by = numero_de_cliente, .SDcols = campos_lag]\n', '  # EPICM2: sin lag 12\n')
            s = rep(s, '    dataset[, paste0(campo, "_delta12") := get(campo) - get(paste0(campo, "_lag12"))]\n', '    # EPICM2: sin delta 12\n')
            assert 'lag12' not in s.replace('sin lag 12', '')
        elif i == 'e0cb9dbf' and False:
            s = rep(s, 'dfuture <- dataset[foto_mes %in% PARAM$future]   # datos del futuro, para aplicar el modelo\n',
                    'dfuture <- dataset[foto_mes %in% PARAM$future]   # datos del futuro, para aplicar el modelo\n'
                    '# EPICM2: meses que el final de Kaggle suma al train_final (202105-202106) y el mes de Kaggle (202108)\n'
                    'dkaggle_extra <- dataset[foto_mes %in% setdiff(PARAM$train_kaggle, PARAM$train_final)]\n'
                    'dfuture_kaggle <- dataset[foto_mes %in% PARAM$future_kaggle]\n'
                    'stopifnot(nrow(dkaggle_extra) > 0, !anyNA(dkaggle_extra$clase_ternaria), nrow(dfuture_kaggle) > 0)\n'
                    'cat("Kaggle: extra", paste(sort(unique(dkaggle_extra$foto_mes)), collapse = ","), "|", nrow(dfuture_kaggle), "clientes de", PARAM$future_kaggle, "\\n")\n')
        elif i == 'epicm-fe-md':
            s = rep(s, 'Después se borran `internet`, `tmobile_app`, `cmobile_app_trx` y los 4 FE que las usan',
                    'EPICM2: después se borra **solo la cruda `internet`** (quedan `tmobile_app` y `cmobile_app_trx`) y los 4 FE que usan internet/tmobile_app/cmobile_app_trx')
        elif i == 'c2v3-resumen':
            s = rep(s, 'modelo = "EPICM"', 'modelo = "EPICM2"')
        poner(c, s); nuevas.append(c)
    if False: nuevas.append(celda('markdown', 'epicm2-kaggle-md', '### EPICM2 · Final para Kaggle (202108)\nMismos hiperparámetros y semillas que el final de C2v3, entrenando con 201901–202106 (con pesos). Escribe `prob_202108.csv` y `kaggle/<experimento>_<corte>.csv` (8.000 a 15.000 de a 500).'))
    if False: nuevas.append(celda('code', 'epicm2-kaggle-cod', KAGGLE))
    nb['cells'] = nuevas
    json.dump(nb, open(f'C2v3_EPICM2_P{p}.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('OK', len(P))
