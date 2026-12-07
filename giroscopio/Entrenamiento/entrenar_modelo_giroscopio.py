#!/usr/bin/env python3
"""
Entrenamiento de la 1D-CNN con los datos REALES del GIROSCOPIO del MPU6050 (gx, gy, gz en °/s),
CSV generados por crear_csv_giroscopio.py
+ analisis predictivo basado en EWMA, tendencia (pendiente) y evaluacion de anticipacion
frente a un umbral simple, manteniendo la clasificacion del estado actual.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

SEED = 42
MUESTRAS = 256                  # muestras por ventana que ve la red
PASO = 128                      # salto entre ventanas dentro de una captura (128 = 50% solapamiento)
FS_HZ = 1000.0                  # frecuencia de muestreo (1 kHz)
DT_VENTANA = PASO / FS_HZ       # tiempo entre ventanas consecutivas (0.128 s)
CANALES = 3                     # gx, gy, gz (giroscopio)
COLUMNAS = ["gx", "gy", "gz"]
NOMBRES = ["0: Apagado", "1: Normal", "2: Anomalo"]
CLASE_ANOMALO = 2
N_CLASES = len(NOMBRES)
REMOVER_DC = True               # restar a cada ventana su promedio (quita gravedad / inclinacion)

# Parametros de analisis predictivo: EWMA + tendencia vs umbral simple
EWMA_ALPHA = 0.25               # peso de la muestra actual (0..1); menor = mas suave
VENTANA_TENDENCIA = 5           # cantidad de pasos de EWMA para estimar pendiente (delta_ewma / dt)
UMBRAL_SIMPLE = 0.65            # umbral directo sobre prob_anomalo (baseline)
UMBRAL_EWMA = 0.50              # umbral sobre prob_anomalo suavizada (EWMA)
UMBRAL_PENDIENTE_S = 0.05       # tasa minima de suba de EWMA [prob/s] para anticipar tendencia
UMBRAL_EWMA_ANTICIPO = 0.30     # nivel minimo de EWMA para que la tendencia cuente como pre-aviso

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ---------------------------------------------------------------- 1. CARGA DE LOS CSV
def cargar_ventanas(carpeta):
    """
    Lee todos los CSV y devuelve:
      X         (N, 256, 3)  ventanas en orden temporal dentro de cada captura
      y         (N,)         etiqueta de cada ventana
      sesiones  (N,)         archivo (sesion) de cada ventana
      capturas  (N,)         id unico de captura dentro de cada sesion
    """
    archivos = sorted(glob.glob(os.path.join(carpeta, "*.csv")))
    if not archivos:
        raise SystemExit(f"No se encontraron CSV en '{carpeta}'.")
    X, y, sesiones, capturas = [], [], [], []
    descartadas = 0
    for ruta in archivos:
        df = pd.read_csv(ruta, comment="#")
        faltan = (set(COLUMNAS) | {"label", "ventana"}) - set(df.columns)
        if faltan:
            raise SystemExit(f"{ruta}: faltan las columnas {faltan}")
        sesion = os.path.basename(ruta)
        claves = ["sesion", "ventana"] if "sesion" in df.columns else ["ventana"]
        for cap_id, v in df.groupby(claves, sort=True):
            etiqueta = int(v["label"].iloc[0])
            if v["label"].nunique() != 1 or len(v) < MUESTRAS or not 0 <= etiqueta < N_CLASES:
                descartadas += 1
                continue
            datos = v[COLUMNAS].to_numpy(dtype=np.float32)
            # id unico de captura por sesion para no colisionar entre archivos
            cap_unica = f"{sesion}::{cap_id}"
            for ini in range(0, len(datos) - MUESTRAS + 1, PASO):
                X.append(datos[ini:ini + MUESTRAS])
                y.append(etiqueta)
                sesiones.append(sesion)
                capturas.append(cap_unica)
    if descartadas:
        print(f"AVISO: {descartadas} capturas descartadas (menos de {MUESTRAS} filas, etiquetas "
              f"mezcladas o etiqueta fuera de 0..{N_CLASES - 1}).")
    if not X:
        raise SystemExit("No quedo ninguna ventana valida.")
    return np.array(X), np.array(y), np.array(sesiones), np.array(capturas)


# ---------------------------------------------------------------- 2. DIVISIONES DE DATOS
def separar_validacion(idx, y, sesiones, capturas):
    val_caps = set()
    for s, c in sorted(set(zip(sesiones[idx], y[idx]))):
        m = idx[(sesiones[idx] == s) & (y[idx] == c)]
        val_caps.update(np.unique(capturas[m])[5::6].tolist())
    es_val = np.array([capturas[i] in val_caps for i in idx])
    if not es_val.any():
        raise SystemExit("Hay muy pocas capturas para separar validacion. Grabar mas.")
    return idx[~es_val], idx[es_val]


def division_cronologica(y, sesiones, capturas):
    train, test = [], []
    for s, c in sorted(set(zip(sesiones, y))):
        m = np.where((sesiones == s) & (y == c))[0]
        caps = np.unique(capturas[m])
        corte = int(0.8 * len(caps))
        cap_tr = set(caps[:max(corte - 1, 0)].tolist())
        cap_te = set(caps[corte:].tolist())
        train += [i for i in m if capturas[i] in cap_tr]
        test += [i for i in m if capturas[i] in cap_te]
    return np.array(train), np.array(test)


def armar_pruebas(y, sesiones, capturas):
    unicas = np.unique(sesiones)
    if len(unicas) >= 3:
        return [(f"sesion {s}", np.where(sesiones != s)[0], np.where(sesiones == s)[0])
                for s in unicas]
    print("AVISO: hay menos de 3 sesiones, no se puede dejar una sesion afuera. Se usa un reparto "
          "cronologico por capturas dentro de cada sesion: es una estimacion OPTIMISTA. "
          "Grabar mas sesiones (idealmente 3 o mas por clase) para una evaluacion confiable.")
    tr, te = division_cronologica(y, sesiones, capturas)
    return [("division cronologica", tr, te)]


# ---------------------------------------------------------------- 3. PREPROCESO
def preprocesar(X, escala=None):
    X = X.copy()
    if REMOVER_DC:
        X -= X.mean(axis=1, keepdims=True)
    if escala is None:
        escala = float(X.std()) or 1.0
    return X / escala, escala


# ---------------------------------------------------------------- 4. MODELO Y ANALISIS PREDICTIVO (EWMA + TENDENCIA)
def construir_modelo():
    return models.Sequential([
        layers.Input(shape=(MUESTRAS, CANALES)),
        layers.Conv1D(16, 3, activation="relu"),
        layers.MaxPooling1D(4),
        layers.Conv1D(32, 3, activation="relu"),
        layers.MaxPooling1D(4),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(N_CLASES, activation="softmax"),
    ])


class DetectorPredictivoEWMA:
    """
    Mantiene estado temporal por flujo continuo:
      - ewma: promedio exponencial de prob_anomalo
      - pendiente_s: variacion de ewma por segundo en los ultimos `ventana_tendencia` pasos
      - aviso_simple: disparo por umbral directo en la ventana actual
      - aviso_predictivo: disparo por nivel EWMA alto O tendencia alcista sostenida
    """
    def __init__(self,
                 alpha=EWMA_ALPHA,
                 ventana_tendencia=VENTANA_TENDENCIA,
                 dt=DT_VENTANA,
                 umbral_simple=UMBRAL_SIMPLE,
                 umbral_ewma=UMBRAL_EWMA,
                 umbral_pendiente_s=UMBRAL_PENDIENTE_S,
                 umbral_ewma_anticipo=UMBRAL_EWMA_ANTICIPO):
        self.alpha = float(alpha)
        self.ventana_tendencia = int(ventana_tendencia)
        self.dt = float(dt)
        self.umbral_simple = float(umbral_simple)
        self.umbral_ewma = float(umbral_ewma)
        self.umbral_pendiente_s = float(umbral_pendiente_s)
        self.umbral_ewma_anticipo = float(umbral_ewma_anticipo)
        self.reset()

    def reset(self):
        self.ewma = None
        self.hist_ewma = []

    def actualizar(self, probs):
        probs = np.asarray(probs, dtype=np.float32)
        estado_actual = int(np.argmax(probs))
        prob_anomalo = float(probs[CLASE_ANOMALO])

        if self.ewma is None:
            self.ewma = prob_anomalo
        else:
            self.ewma = self.alpha * prob_anomalo + (1.0 - self.alpha) * self.ewma

        self.hist_ewma.append(self.ewma)
        if len(self.hist_ewma) > self.ventana_tendencia:
            self.hist_ewma.pop(0)

        if len(self.hist_ewma) >= 2:
            span_s = (len(self.hist_ewma) - 1) * self.dt
            pendiente_s = (self.hist_ewma[-1] - self.hist_ewma[0]) / max(span_s, 1e-6)
        else:
            pendiente_s = 0.0

        aviso_simple = prob_anomalo >= self.umbral_simple
        aviso_por_nivel = self.ewma >= self.umbral_ewma
        aviso_por_tendencia = (self.ewma >= self.umbral_ewma_anticipo) and (pendiente_s >= self.umbral_pendiente_s)
        aviso_predictivo = bool(aviso_por_nivel or aviso_por_tendencia)

        return {
            "estado_actual": estado_actual,
            "prob_anomalo": prob_anomalo,
            "ewma": float(self.ewma),
            "pendiente_s": float(pendiente_s),
            "aviso_simple": bool(aviso_simple),
            "aviso_predictivo": aviso_predictivo,
            "motivo_aviso": (
                "nivel_ewma" if aviso_por_nivel
                else ("tendencia" if aviso_por_tendencia else "ninguno")
            ),
        }


def simular_flujo_capturas(indices_eval, probs_eval, y, capturas):
    """
    Recorre las ventanas de `indices_eval` agrupadas por captura en orden cronologico.
    """
    resultados = []
    for cap in np.unique(capturas[indices_eval]):
        pos = np.where(capturas[indices_eval] == cap)[0]
        detector = DetectorPredictivoEWMA()
        for paso_idx, p_local in enumerate(pos):
            idx_global = indices_eval[p_local]
            info = detector.actualizar(probs_eval[p_local])
            info.update({
                "idx": int(idx_global),
                "captura": str(cap),
                "paso_en_captura": int(paso_idx),
                "tiempo_s": float(paso_idx * DT_VENTANA),
                "y_real": int(y[idx_global]),
            })
            resultados.append(info)
    return resultados


def resumir_anticipacion(resultados):
    """
    Evalua cuanto anticipa el aviso predictivo (EWMA + tendencia) frente al umbral simple
    en capturas donde aparece la clase ANOMALO o donde se dispara alguno de los avisos.
    """
    if not resultados:
        return {}
    df = pd.DataFrame(resultados)
    anticipaciones_ventanas = []
    anticipaciones_segundos = []
    solo_predictivo_disparo = 0
    ambos_disparo = 0

    for _, grp in df.groupby("captura", sort=False):
        grp = grp.reset_index(drop=True)
        idx_pred = grp.index[grp["aviso_predictivo"]].tolist()
        idx_simp = grp.index[grp["aviso_simple"]].tolist()

        if idx_pred:
            primer_pred = idx_pred[0]
            if idx_simp:
                primer_simp = idx_simp[0]
                diff_v = primer_simp - primer_pred
                anticipaciones_ventanas.append(diff_v)
                anticipaciones_segundos.append(diff_v * DT_VENTANA)
                ambos_disparo += 1
            elif (grp["y_real"] == CLASE_ANOMALO).any():
                solo_predictivo_disparo += 1

    resumen = {
        "tasa_aviso_pred_anomalo": float(100.0 * df[df["y_real"] == CLASE_ANOMALO]["aviso_predictivo"].mean())
        if (df["y_real"] == CLASE_ANOMALO).any() else 0.0,
        "tasa_aviso_simple_anomalo": float(100.0 * df[df["y_real"] == CLASE_ANOMALO]["aviso_simple"].mean())
        if (df["y_real"] == CLASE_ANOMALO).any() else 0.0,
        "falsos_avisos_pred_sano": float(100.0 * df[df["y_real"] != CLASE_ANOMALO]["aviso_predictivo"].mean())
        if (df["y_real"] != CLASE_ANOMALO).any() else 0.0,
        "falsos_avisos_simple_sano": float(100.0 * df[df["y_real"] != CLASE_ANOMALO]["aviso_simple"].mean())
        if (df["y_real"] != CLASE_ANOMALO).any() else 0.0,
        "capturas_ambos": ambos_disparo,
        "capturas_solo_predictivo_en_anomalo": solo_predictivo_disparo,
    }
    if anticipaciones_ventanas:
        resumen["anticipo_medio_ventanas"] = float(np.mean(anticipaciones_ventanas))
        resumen["anticipo_medio_s"] = float(np.mean(anticipaciones_segundos))
        resumen["anticipo_max_s"] = float(np.max(anticipaciones_segundos))
    else:
        resumen["anticipo_medio_ventanas"] = None
        resumen["anticipo_medio_s"] = None
        resumen["anticipo_max_s"] = None
    return resumen


def entrenar(X, y, sesiones, capturas, idx_train, epocas, verbose=0):
    tr, va = separar_validacion(idx_train, y, sesiones, capturas)
    X_tr, escala = preprocesar(X[tr])
    X_va, _ = preprocesar(X[va], escala)
    y_tr, y_va = y[tr], y[va]

    clases = np.unique(y_tr)
    pesos = {int(c): float(w) for c, w in
             zip(clases, compute_class_weight("balanced", classes=clases, y=y_tr))}

    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    model = construir_modelo()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=epocas,
              batch_size=32, class_weight=pesos, callbacks=[stop], verbose=verbose)
    return model, escala, X_tr


# ---------------------------------------------------------------- 5. CUANTIZACION int8
def convertir_int8(model, X_rep):
    def representativo():
        for i in np.random.default_rng(SEED).permutation(len(X_rep))[:200]:
            yield [X_rep[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representativo
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def evaluar_tflite(tflite_bytes, X):
    it = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    ent, sal = it.get_input_details()[0], it.get_output_details()[0]
    e_scale, e_zero = ent["quantization"]
    s_scale, s_zero = sal["quantization"]

    pred, probs_all = [], []
    for x in X:
        q = np.clip(np.round(x / e_scale + e_zero), -128, 127).astype(np.int8)
        it.set_tensor(ent["index"], q[None, ...])
        it.invoke()
        raw_out = it.get_tensor(sal["index"])[0].astype(np.float32)
        probs = (raw_out - s_zero) * s_scale if s_scale > 0 else raw_out
        probs_all.append(probs)
        pred.append(int(np.argmax(probs)))
    return np.array(pred), np.array(probs_all, dtype=np.float32), float(e_scale), int(e_zero)


def a_header(datos, ruta, nombre="model_data"):
    with open(ruta, "w") as f:
        f.write(f"alignas(16) const unsigned char {nombre}[] = {{\n")
        for i in range(0, len(datos), 12):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in datos[i:i + 12]) + ",\n")
        f.write(f"}};\nconst unsigned int {nombre}_len = {len(datos)};\n")


# ---------------------------------------------------------------- 6. INFORME
def informe(y, pred, res_predictivo=None):
    m = pred >= 0
    if not m.any():
        return
    etiquetas = sorted(set(y[m].tolist()) | set(pred[m].tolist()))
    print("Filas = clase real, columnas = clase predicha. Orden:",
          ", ".join(NOMBRES[c] for c in etiquetas))
    print(confusion_matrix(y[m], pred[m], labels=etiquetas))
    print(classification_report(y[m], pred[m], labels=etiquetas,
                                target_names=[NOMBRES[c] for c in etiquetas], zero_division=0))

    if res_predictivo:
        r = resumir_anticipacion(res_predictivo)
        print("  --- Comparativa Predictivo (EWMA + Tendencia) vs Umbral Simple ---")
        print(f"  Activacion en clase ANOMALO -> Predictivo: {r['tasa_aviso_pred_anomalo']:.1f}% | "
              f"Umbral simple: {r['tasa_aviso_simple_anomalo']:.1f}%")
        print(f"  Activacion en clases NO anomalas -> Predictivo: {r['falsos_avisos_pred_sano']:.1f}% | "
              f"Umbral simple: {r['falsos_avisos_simple_sano']:.1f}%")
        if r["anticipo_medio_s"] is not None:
            print(f"  Anticipacion media frente a umbral simple: +{r['anticipo_medio_ventanas']:.2f} ventanas "
                  f"(+{r['anticipo_medio_s']:.2f} s) | max: +{r['anticipo_max_s']:.2f} s")
        else:
            print("  Anticipacion frente a umbral simple: sin coincidencias de disparo en la misma captura.")


# ---------------------------------------------------------------- PRINCIPAL
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="dataset", help="carpeta con los CSV")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--salida", default="salida_giro", help="carpeta de salida")
    ap.add_argument("--sin-cv", action="store_true",
                    help="saltar la evaluacion por sesion y entrenar solo el modelo final")
    args = ap.parse_args()

    X, y, sesiones, capturas = cargar_ventanas(args.datos)
    print(f"\n{len(X)} ventanas de {MUESTRAS}x{CANALES} (de {len(np.unique(capturas))} capturas) "
          f"en {len(np.unique(sesiones))} sesiones.")
    for c in range(N_CLASES):
        print(f"  {NOMBRES[c]}: {int(np.sum(y == c))} ventanas")
    faltan = [NOMBRES[c] for c in range(N_CLASES) if np.sum(y == c) == 0]
    if faltan:
        print("AVISO: no hay datos de:", ", ".join(faltan))
    if len(np.unique(y)) < 2:
        raise SystemExit("Hace falta al menos 2 clases para entrenar.")

    # ---- Evaluacion honesta: dejar una sesion afuera
    if not args.sin_cv:
        pred = np.full(len(y), -1)
        res_pred_total = []
        for nombre, tr_idx, te_idx in armar_pruebas(y, sesiones, capturas):
            print(f"\n--- Prueba con {nombre} (entrenando con el resto) ---")
            if len(np.unique(y[tr_idx])) < 2:
                print("   Saltada: el resto de los datos tiene una sola clase.")
                continue
            sin_ver = set(np.unique(y[te_idx]).tolist()) - set(np.unique(y[tr_idx]).tolist())
            if sin_ver:
                print("   AVISO: el entrenamiento no tiene datos de",
                      ", ".join(NOMBRES[c] for c in sorted(sin_ver)), "(esas ventanas fallaran).")
            model, escala, _ = entrenar(X, y, sesiones, capturas, tr_idx, args.epocas)
            X_te, _ = preprocesar(X[te_idx], escala)
            probs_te = model.predict(X_te, verbose=0)
            p = np.argmax(probs_te, axis=1)
            pred[te_idx] = p

            sim_te = simular_flujo_capturas(te_idx, probs_te, y, capturas)
            res_pred_total.extend(sim_te)
            r_fold = resumir_anticipacion(sim_te)

            por_clase = [f"{NOMBRES[c]} {np.mean(p[y[te_idx] == c] == c):.3f}"
                         for c in range(N_CLASES) if np.any(y[te_idx] == c)]
            ant_txt = (f" | anticipo: +{r_fold['anticipo_medio_s']:.2f}s"
                       if r_fold.get("anticipo_medio_s") is not None else "")
            print(f"   Accuracy total {np.mean(p == y[te_idx]):.3f} | acierto por clase: "
                  + " | ".join(por_clase) + ant_txt)
        print("\n=== RESULTADO DE LA EVALUACION (modelo float, datos no usados para entrenar) ===")
        informe(y, pred, res_pred_total)

    # ---- Modelo final: todas las sesiones
    print("=== MODELO FINAL (entrenado con todas las sesiones) ===")
    todos = np.arange(len(y))
    model, escala, X_tr = entrenar(X, y, sesiones, capturas, todos, args.epocas, verbose=2)
    model.summary()

    tflite = convertir_int8(model, X_tr)
    muestra = np.random.default_rng(SEED).permutation(len(y))[:2000]
    X_m, _ = preprocesar(X[muestra], escala)
    p_float = np.argmax(model.predict(X_m, verbose=0), axis=1)
    p8, _, e_scale, e_zero = evaluar_tflite(tflite, X_m)
    print(f"\nCoincidencia entre el modelo float y el int8 en {len(muestra)} ventanas: "
          f"{np.mean(p_float == p8):.3f}")

    os.makedirs(args.salida, exist_ok=True)
    ruta_tflite = os.path.join(args.salida, "modelo_int8.tflite")
    with open(ruta_tflite, "wb") as f:
        f.write(tflite)
    a_header(tflite, os.path.join(args.salida, "model.h"))
    with open(os.path.join(args.salida, "normalizacion.json"), "w") as f:
        json.dump({
            "remover_dc": REMOVER_DC,
            "escala": escala,
            "muestras": MUESTRAS,
            "paso": PASO,
            "fs_hz": FS_HZ,
            "dt_ventana_s": DT_VENTANA,
            "canales": CANALES,
            "sensor": "giroscopio",
            "columnas": COLUMNAS,
            "clases": NOMBRES,
            "clase_anomalo": CLASE_ANOMALO,
            "entrada_scale": e_scale,
            "entrada_zero_point": e_zero,
            "predictivo": {
                "metodo": "ewma_tendencia",
                "ewma_alpha": EWMA_ALPHA,
                "ventana_tendencia": VENTANA_TENDENCIA,
                "umbral_simple": UMBRAL_SIMPLE,
                "umbral_ewma": UMBRAL_EWMA,
                "umbral_pendiente_s": UMBRAL_PENDIENTE_S,
                "umbral_ewma_anticipo": UMBRAL_EWMA_ANTICIPO,
            },
        }, f, indent=2)
    print(f"\nModelo int8: {len(tflite) / 1024:.1f} KB -> {ruta_tflite}, model.h y normalizacion.json")


if __name__ == "__main__":
    main()