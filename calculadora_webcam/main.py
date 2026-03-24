import cv2
import numpy as np
import tensorflow as tf
import tf_keras
import re
import time

# ── Configurações ────────────────────────────────────────────────────────────
MODEL_PATH      = "keras_model.h5"
LABELS_PATH     = "labels.txt"
CONFIDENCE_MIN  = 0.85   # confiança mínima para considerar deteção
HOLD_TIME       = 1.5    # segundos que tens de manter o gesto
COOLDOWN        = 0.8    # pausa após registar um símbolo

# Mapa de labels para caracteres da calculadora
# Ajusta se os nomes das classes no teu modelo forem diferentes
LABEL_MAP = {
    "0": "0", "1": "1", "2": "2", "3": "3", "4": "4", "5": "5",
    "6": "6", "7": "7", "8": "8", "9": "9",
    "+": "+", "-": "-", "x": "*", "/": "/", "=": "=",
}
# Classes que devem ser ignoradas (sem gesto válido)
IGNORE_LABELS = {"empty", ""}

# ── Carregar modelo e labels ─────────────────────────────────────────────────
print("A carregar modelo...")
model = tf_keras.models.load_model(MODEL_PATH, compile=False)

with open(LABELS_PATH, "r") as f:
    raw_labels = [line.strip() for line in f.readlines()]

# Teachable Machine guarda as labels como "0 NomeClasse" — extraímos o nome
labels = []
for line in raw_labels:
    parts = line.split(" ", 1)
    labels.append(parts[1] if len(parts) > 1 else parts[0])

print(f"Classes detetadas: {labels}")

# ── Funções auxiliares ───────────────────────────────────────────────────────
def preprocess(frame: np.ndarray) -> np.ndarray:
    """Prepara o frame para o modelo Teachable Machine (224×224, normalizado [-1,1])."""
    img = cv2.resize(frame, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)
    img = (img / 127.5) - 1.0
    return np.expand_dims(img, axis=0)


def calcular(expressao: str) -> str:
    """Avalia a expressão matemática com segurança."""
    try:
        # Permite apenas dígitos e operadores básicos
        chars_permitidos = set("0123456789+-*/. ")
        if not all(c in chars_permitidos for c in expressao):
            return "Erro"
        # Remove zeros à esquerda nos números (ex: "05" → "5")
        expressao = re.sub(r'\b0+(\d)', r'\1', expressao)
        resultado = eval(expressao)                          # noqa: S307
        # Apresenta inteiro se não tiver casas decimais
        if isinstance(resultado, float) and resultado.is_integer():
            return str(int(resultado))
        return str(round(resultado, 6))
    except ZeroDivisionError:
        return "Div/0"
    except Exception:
        return "Erro"


def draw_ui(frame, expression, result, label, confidence, progress):
    """Desenha toda a interface sobre o frame."""
    h, w = frame.shape[:2]

    # ── Painel superior (calculadora) ────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 110), (30, 30, 30), -1)

    # Expressão atual
    expr_display = expression if expression else "_"
    cv2.putText(frame, expr_display, (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)

    # Resultado (quando existe)
    if result:
        cv2.putText(frame, f"= {result}", (15, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 255, 150), 2, cv2.LINE_AA)

    # ── ROI central ──────────────────────────────────────────────────────────
    rx = w // 2 - 112
    ry = h // 2 - 112 + 55          # desce um pouco para dar espaço ao painel

    # Limita o ROI ao frame
    ry = max(115, ry)

    cor_roi = (0, 255, 0) if confidence >= CONFIDENCE_MIN else (100, 100, 100)
    cv2.rectangle(frame, (rx, ry), (rx + 224, ry + 224), cor_roi, 2)
    cv2.putText(frame, "Mostra aqui", (rx + 40, ry - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor_roi, 1, cv2.LINE_AA)

    # ── Label e confiança ────────────────────────────────────────────────────
    cv2.putText(frame, f"{label}  {confidence:.0%}", (rx, ry + 244),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA)

    # ── Barra de progresso ────────────────────────────────────────────────────
    bar_y = ry + 260
    cv2.rectangle(frame, (rx, bar_y), (rx + 224, bar_y + 12), (60, 60, 60), -1)
    if progress > 0:
        cor_bar = (0, int(255 * progress), int(255 * (1 - progress)))
        cv2.rectangle(frame, (rx, bar_y), (rx + int(224 * progress), bar_y + 12), cor_bar, -1)
    cv2.rectangle(frame, (rx, bar_y), (rx + 224, bar_y + 12), (180, 180, 180), 1)

    # ── Atalhos ───────────────────────────────────────────────────────────────
    cv2.putText(frame, "[C] Limpar   [Q] Sair", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

    return frame, rx, ry


# ── Estado da calculadora ────────────────────────────────────────────────────
expression      = ""
result          = ""
last_label      = None
detection_start = None
last_added_time = 0.0

# ── Webcam ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir a webcam.")

print("Calculadora iniciada. Mostra um gesto dentro do quadrado verde.")
print("Mantém o gesto ~1.5 segundos para registar. [Q] para sair, [C] para limpar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)          # espelho natural
    h, w  = frame.shape[:2]

    # Calcular posição do ROI (igual ao draw_ui)
    rx = w // 2 - 112
    ry = max(115, h // 2 - 112 + 55)

    # Recortar ROI — verifica limites
    ry_end = min(ry + 224, h)
    rx_end = min(rx + 224, w)
    roi    = frame[ry:ry_end, rx:rx_end]

    # ── Inferência ───────────────────────────────────────────────────────────
    current_time  = time.time()
    confidence    = 0.0
    detected_label = ""
    progress      = 0.0

    if roi.shape[0] == 224 and roi.shape[1] == 224:
        input_data   = preprocess(roi)
        preds        = model.predict(input_data, verbose=0)[0]
        class_idx    = int(np.argmax(preds))
        confidence   = float(preds[class_idx])
        raw_label    = labels[class_idx]
        detected_label = LABEL_MAP.get(raw_label, raw_label)

    # ── Lógica de deteção com hold ───────────────────────────────────────────
    if confidence >= CONFIDENCE_MIN and detected_label not in IGNORE_LABELS:
        if detected_label == last_label:
            elapsed  = current_time - detection_start
            progress = min(elapsed / HOLD_TIME, 1.0)

            # Registar símbolo após HOLD_TIME e passado o cooldown
            if (elapsed >= HOLD_TIME and
                    current_time - last_added_time >= COOLDOWN):

                if detected_label == "=":
                    if expression:
                        result = calcular(expression)
                else:
                    expression += detected_label
                    result = ""              # limpa resultado anterior

                last_added_time = current_time
                detection_start = current_time   # evita re-registo imediato
        else:
            last_label      = detected_label
            detection_start = current_time
            progress        = 0.0
    else:
        last_label      = None
        detection_start = None
        progress        = 0.0

    # ── Desenhar UI ──────────────────────────────────────────────────────────
    frame, rx, ry = draw_ui(frame, expression, result,
                            detected_label, confidence, progress)

    cv2.imshow("Calculadora Webcam", frame)

    # ── Teclas ───────────────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        expression = ""
        result     = ""

cap.release()
cv2.destroyAllWindows()
