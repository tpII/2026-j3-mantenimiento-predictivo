// =====================================================================
//  Inferencia en el ESP32: 1D-CNN int8 + GIROSCOPIO del MPU6050 (FIFO a 1 kHz)
//  Version del giroscopio (gx, gy, gz en °/s). Usa el model.h entrenado con entrenar_modelo_giroscopio.py.
//  Devuelve estado actual por ventana + analisis predictivo por ventana
// =====================================================================

#include <Wire.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model.h"

// ---------------------------------------------------------------- parametros de normalizacion.json
const bool REMOVER_DC = true;
const float ESCALA = 2.719456911087036f;
const float ENTRADA_SCALE_ESP = 0.07426787912845612f;
const int ENTRADA_ZERO_POINT_ESP = -14;

const int MUESTRAS = 256;          // lo que ve la red
const int PASO = 128;              // salto entre ventanas
const int CAPTURA = 1024;          // 1024 = 7 ventanas por captura | 256 = una ventana
const int CANALES = 3;             // gx, gy, gz
const int N_CLASES = 3;
const int CLASE_ANOMALO = 2;
const char *NOMBRES[N_CLASES] = {"APAGADO", "NORMAL", "ANOMALO"};

// Parametros predictivos (coinciden con normalizacion.json)
const int VENTANA_AVISO = 16;               // ultimas 16 ventanas evaluadas (~2.05 s con paso 128 ms)
const float UMBRAL_PROB_ANOMALO = 0.65f;    // probabilidad minima de clase 2 para contar ventana
const int MIN_VENTANAS_ANOMALAS = 10;       // cuantas de VENTANA_AVISO activan el aviso

// ---------------------------------------------------------------- sensor (MPU6050 a 1 kHz)
const uint8_t MPU_ADDR = 0x68;
const int BYTES_PER_SAMPLE = 6;
const uint16_t FIFO_NEAR_FULL = 1000;
const int CHUNK_SAMPLES = 10;
const uint32_t CAPTURE_TIMEOUT_MS = (uint32_t)CAPTURA * 3 / 2 + 200;
const float GYRO_SCALE = 1.0f / 131.0f;                    // +-250 °/s -> 131 LSB por °/s (sale en °/s)

float buf[CAPTURA][CANALES];        // gx, gy, gz de la captura (°/s)

// Historial circular persistente entre capturas para el analisis predictivo
bool histAnomalo[VENTANA_AVISO] = {false};
int histIdx = 0;
int histCount = 0;

struct ResultadoVentana {
  int estadoActual;
  float confClase;
  float probAnomalo;
  int conteoVentana;
  float proporcionAnomala;
  bool avisoPredictivo;
};

void registrarHistorial(bool esAnomala) {
  histAnomalo[histIdx] = esAnomala;
  histIdx = (histIdx + 1) % VENTANA_AVISO;
  if (histCount < VENTANA_AVISO) histCount++;
}

int contarAnomalasHistorial() {
  int suma = 0;
  for (int i = 0; i < histCount; i++) {
    if (histAnomalo[i]) suma++;
  }
  return suma;
}

void writeRegister(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool readRegisters(uint8_t reg, uint8_t *dst, uint8_t len) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, len, (uint8_t)true) != len) return false;
  for (uint8_t i = 0; i < len; i++) dst[i] = Wire.read();
  return true;
}

void setupMPU6050() {
  Wire.begin(21, 22);
  Wire.setClock(400000);
  Wire.setTimeOut(1000);

  writeRegister(0x6B, 0x01);   // despierta el chip
  delay(50);
  writeRegister(0x1A, 0x01);   // DLPF = 188 Hz (giroscopio) -> base interna 1 kHz
  writeRegister(0x19, 0x00);   // SMPLRT_DIV = 0 -> fs = 1000 Hz
  writeRegister(0x1B, 0x00);   // giroscopio +-250 °/s
  writeRegister(0x23, 0x00);   // FIFO sin escribir
  writeRegister(0x6A, 0x04);   // reset FIFO
  delay(10);
}

// Llena buf con CAPTURA muestras continuas. Devuelve false si algo fallo.
bool capturar() {
  writeRegister(0x23, 0x00);
  writeRegister(0x6A, 0x04);   // reset FIFO
  delay(2);
  writeRegister(0x6A, 0x40);   // habilita FIFO
  writeRegister(0x23, 0x70);   // solo giroscopio XYZ

  int leidas = 0;
  bool overflow = false, i2cError = false;
  uint32_t t0 = millis();

  while (leidas < CAPTURA && millis() - t0 < CAPTURE_TIMEOUT_MS) {
    uint8_t c[2];
    if (!readRegisters(0x72, c, 2)) { i2cError = true; break; }
    uint16_t fifoCount = ((uint16_t)(c[0] & 0x1F) << 8) | c[1];
    if (fifoCount >= FIFO_NEAR_FULL) { overflow = true; break; }

    int disponibles = fifoCount / BYTES_PER_SAMPLE;
    if (disponibles > CHUNK_SAMPLES) disponibles = CHUNK_SAMPLES;
    if (disponibles > CAPTURA - leidas) disponibles = CAPTURA - leidas;

    if (disponibles > 0) {
      uint8_t raw[CHUNK_SAMPLES * BYTES_PER_SAMPLE];
      if (!readRegisters(0x74, raw, disponibles * BYTES_PER_SAMPLE)) { i2cError = true; break; }
      for (int i = 0; i < disponibles; i++) {
        int16_t rx = (int16_t)((raw[6 * i + 0] << 8) | raw[6 * i + 1]);
        int16_t ry = (int16_t)((raw[6 * i + 2] << 8) | raw[6 * i + 3]);
        int16_t rz = (int16_t)((raw[6 * i + 4] << 8) | raw[6 * i + 5]);
        buf[leidas][0] = rx * GYRO_SCALE;
        buf[leidas][1] = ry * GYRO_SCALE;
        buf[leidas][2] = rz * GYRO_SCALE;
        leidas++;
      }
    }
    delay(1);
  }
  uint32_t ms = millis() - t0;

  writeRegister(0x23, 0x00);
  writeRegister(0x6A, 0x04);
  writeRegister(0x6A, 0x00);

  if (overflow) { Serial.println("[ERROR] Desborde de la FIFO: se descarta esta captura."); return false; }
  if (i2cError) { Serial.println("[ERROR] Fallo de I2C: se descarta esta captura."); return false; }
  if (leidas < CAPTURA) { Serial.println("[ERROR] Tiempo agotado: se descarta esta captura."); return false; }
  Serial.printf("[captura] %d muestras en %lu ms (esperado ~%d ms)\n", leidas, (unsigned long)ms, CAPTURA);
  return true;
}

// ---------------------------------------------------------------- red neuronal
constexpr int ARENA_BYTES = 60 * 1024;
alignas(16) static uint8_t tensor_arena[ARENA_BYTES];

const tflite::Model *modelo = nullptr;
tflite::MicroInterpreter *interprete = nullptr;
TfLiteTensor *entrada = nullptr;
TfLiteTensor *salida = nullptr;

bool iniciarModelo() {
  modelo = tflite::GetModel(model_data);
  if (modelo->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[ERROR] Version de esquema %d, se esperaba %d.\n",
                  (int)modelo->version(), (int)TFLITE_SCHEMA_VERSION);
    return false;
  }
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter interp(modelo, resolver, tensor_arena, ARENA_BYTES);
  interprete = &interp;

  if (interprete->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] AllocateTensors fallo: aumentar ARENA_BYTES.");
    return false;
  }
  entrada = interprete->input(0);
  salida = interprete->output(0);

  if (entrada->type != kTfLiteInt8 || entrada->dims->size != 3 ||
      entrada->dims->data[1] != MUESTRAS || entrada->dims->data[2] != CANALES) {
    Serial.println("[ERROR] La entrada del modelo no es int8 de forma (1, 256, 3).");
    return false;
  }
  if (salida->type != kTfLiteInt8 || salida->dims->data[salida->dims->size - 1] != N_CLASES) {
    Serial.println("[ERROR] La salida del modelo no es int8 con 3 clases.");
    return false;
  }

  Serial.printf("[modelo] arena usada: %u de %d bytes\n", (unsigned)interprete->arena_used_bytes(), ARENA_BYTES);
  Serial.printf("[modelo] entrada: scale=%.8f zero_point=%d\n",
                entrada->params.scale, (int)entrada->params.zero_point);

  if (fabsf(entrada->params.scale - ENTRADA_SCALE_ESP) > 1e-6f ||
      (int)entrada->params.zero_point != ENTRADA_ZERO_POINT_ESP) {
    Serial.println("[AVISO] Parametros de cuantizacion de entrada difieren de normalizacion.json.");
  }
  return true;
}

float dequantSalida(int c) {
  float val = ((float)salida->data.int8[c] - (float)salida->params.zero_point) * salida->params.scale;
  if (val < 0.0f) val = 0.0f;
  if (val > 1.0f) val = 1.0f;
  return val;
}

// Evalua la ventana de MUESTRAS muestras desde buf[ini] y actualiza el historial predictivo.
bool evaluarVentana(int ini, ResultadoVentana *out) {
  float media[CANALES] = {0.0f, 0.0f, 0.0f};
  if (REMOVER_DC) {
    for (int i = 0; i < MUESTRAS; i++) {
      for (int a = 0; a < CANALES; a++) media[a] += buf[ini + i][a];
    }
    for (int a = 0; a < CANALES; a++) media[a] /= MUESTRAS;
  }

  const float inv = 1.0f / (ESCALA * entrada->params.scale);
  const int zp = entrada->params.zero_point;
  int8_t *dst = entrada->data.int8;
  for (int i = 0; i < MUESTRAS; i++) {
    for (int a = 0; a < CANALES; a++) {
      float xNorm = (buf[ini + i][a] - media[a]) * inv + zp;
      long q = lroundf(xNorm);
      if (q > 127) q = 127;
      if (q < -128) q = -128;
      dst[i * CANALES + a] = (int8_t)q;
    }
  }

  if (interprete->Invoke() != kTfLiteOk) return false;

  int mejor = 0;
  float probs[N_CLASES];
  for (int c = 0; c < N_CLASES; c++) {
    probs[c] = dequantSalida(c);
    if (probs[c] > probs[mejor]) mejor = c;
  }

  float pAnom = probs[CLASE_ANOMALO];
  bool esAnomalaAhora = (mejor == CLASE_ANOMALO) && (pAnom >= UMBRAL_PROB_ANOMALO);
  registrarHistorial(esAnomalaAhora);

  int cnt = contarAnomalasHistorial();
  out->estadoActual = mejor;
  out->confClase = probs[mejor];
  out->probAnomalo = pAnom;
  out->conteoVentana = cnt;
  out->proporcionAnomala = (float)cnt / (float)VENTANA_AVISO;
  out->avisoPredictivo = (cnt >= MIN_VENTANAS_ANOMALAS);
  return true;
}

void clasificarCaptura() {
  int votos[N_CLASES] = {0, 0, 0};
  int total = 0;
  float confSuma = 0.0f;
  float pAnomSuma = 0.0f;
  ResultadoVentana ultimoRes = {0, 0.0f, 0.0f, 0, 0.0f, false};

  uint32_t t0 = micros();
  Serial.print("  ventanas (estado/p_anom):");
  for (int ini = 0; ini + MUESTRAS <= CAPTURA; ini += PASO) {
    ResultadoVentana res;
    if (!evaluarVentana(ini, &res)) {
      Serial.print(" [ERR]");
      continue;
    }
    votos[res.estadoActual]++;
    total++;
    confSuma += res.confClase;
    pAnomSuma += res.probAnomalo;
    ultimoRes = res;
    Serial.printf(" %d(%.2f)", res.estadoActual, res.probAnomalo);
  }
  uint32_t us = micros() - t0;

  if (total == 0) {
    Serial.println("\n  [ERROR] Invoke fallo en todas las ventanas.");
    return;
  }

  int ganador = 0;
  for (int c = 1; c < N_CLASES; c++) {
    if (votos[c] > votos[ganador]) ganador = c;
  }

  Serial.printf("\n  >>> Estado actual: %s (%d/%d ventanas, conf %.2f, p_anom prom %.2f, %lu ms)\n",
                NOMBRES[ganador], votos[ganador], total,
                confSuma / total, pAnomSuma / total, (unsigned long)(us / 1000));
  Serial.printf("  >>> Predictivo: %s (anomalas %d/%d ultimas ventanas = %.0f%%)\n",
                ultimoRes.avisoPredictivo ? "AVISO: REVISAR MOTOR / FALLA INMINENTE" : "SIN AVISO",
                ultimoRes.conteoVentana, VENTANA_AVISO, ultimoRes.proporcionAnomala * 100.0f);
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  setupMPU6050();
  Serial.println("\n=== Inferencia 1D-CNN int8 + Predictivo en ESP32 ===");
  if (!iniciarModelo()) {
    Serial.println("No se pudo iniciar el modelo. Se detiene.");
    while (true) delay(1000);
  }
}

void loop() {
  if (capturar()) clasificarCaptura();
  else delay(200);
}