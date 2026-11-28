import warnings
warnings.filterwarnings("ignore", message=".*SymbolDatabase.GetPrototype.*")

import cv2
import mediapipe as mp
import numpy as np
import pygame
import os
import time
import tempfile
import atexit
import shutil
from PIL import Image, ImageDraw, ImageFont

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except Exception:
    PYDUB_AVAILABLE = False

# --------------------------
# CONFIGURACIÓN DE NOTAS (GRAVES IZQUIERDA -> AGUDAS DERECHA)
# --------------------------
mano_izquierda = ['C4', 'D4', 'E4', 'F4', 'G4']
mano_derecha = ['A4', 'B4', 'C5', 'D5', 'E5']
nota_por_dedo = mano_izquierda + mano_derecha  # 10 notas de grave a agudo
ruta_sonidos = "sonidos"

DEDOS_NOMBRES = [
    "Izq · Meñique", "Izq · Anular", "Izq · Medio", "Izq · Índice", "Izq · Pulgar",
    "Der · Pulgar", "Der · Índice", "Der · Medio", "Der · Anular", "Der · Meñique",
]

JINGLE_BELLS_SEQ = [
    "E4", "E4", "E4",
    "E4", "E4", "E4",
    "E4", "G4", "C5", "D5", "E4",
    "F4", "F4", "F4", "F4",
]
seq_idx = 0
seq_status = "idle"
seq_feedback_t = 0.0
ultima_nota_esperada = ""

NOMBRES_ES = {
    "C": "Do",
    "D": "Re",
    "E": "Mi",
    "F": "Fa",
    "G": "Sol",
    "A": "La",
    "B": "Si",
}

def cargar_fuente(size, bold=False):
    candidatos = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
        ]
    )
    for ruta in candidatos:
        if os.path.exists(ruta):
            try:
                return ImageFont.truetype(ruta, size)
            except Exception:
                pass
    return ImageFont.load_default()

FONT_UI = cargar_fuente(15, bold=False)
FONT_UI_BOLD = cargar_fuente(15, bold=True)
FONT_NOTE_BIG = cargar_fuente(17, bold=True)
FONT_NOTE_SUB = cargar_fuente(11, bold=False)
FONT_KEY = cargar_fuente(15, bold=True)
FONT_TIP = cargar_fuente(13, bold=True)

# --------------------------
# PYGAME / CARGA SAMPLES
# --------------------------
pygame.mixer.init()

TMP_DIR = tempfile.mkdtemp(prefix="piano_sounds_")
atexit.register(lambda: shutil.rmtree(TMP_DIR, ignore_errors=True))

def ffmpeg_available():
    return shutil.which("ffmpeg") is not None or shutil.which("ffmpeg.exe") is not None

def try_load(path):
    try:
        return pygame.mixer.Sound(path)
    except Exception:
        return None

sonidos = {}
for i, nombre in enumerate(nota_por_dedo):
    mp3_path = os.path.join(ruta_sonidos, f"{nombre}.mp3")
    wav_path = os.path.join(ruta_sonidos, f"{nombre}.wav")
    snd = None

    if os.path.exists(mp3_path):
        snd = try_load(mp3_path)
        if not snd and PYDUB_AVAILABLE and ffmpeg_available():
            try:
                audio = AudioSegment.from_file(mp3_path, format="mp3")
                out_wav = os.path.join(TMP_DIR, f"{nombre}.wav")
                audio.export(out_wav, format="wav")
                snd = try_load(out_wav)
            except Exception as e:
                print(f"⚠️ Error convirtiendo {mp3_path}: {e}")

    if not snd and os.path.exists(wav_path):
        snd = try_load(wav_path)

    if snd:
        sonidos[i] = snd
    else:
        print(f"⚠️ Sonido no cargable para {nombre} en '{ruta_sonidos}'")

# --------------------------
# MEDIAPIPE (21 LANDMARKS FIJOS + LECTURA POR ARTICULACIÓN)
# --------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    model_complexity=1,
    max_num_hands=2,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)

# Puntas (4, 8, 12, 16, 20) y articulación media/nudillo de referencia (3, 6, 10, 14, 18)
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_JOINTS = [3, 6, 10, 14, 18]

prev_metric = [None] * 10
alpha_smooth = 0.55
UMBRAL_PULSACION = 0.032
COOLDOWN = 0.24
last_play = {i: 0 for i in range(10)}
pulso_visual = {i: 0.0 for i in range(10)}

ultima_nota_tocada = ""
tiempo_ultima_nota = 0.0

def describir_dedo_para_nota(nota):
    if nota in nota_por_dedo:
        idx = nota_por_dedo.index(nota)
        return DEDOS_NOMBRES[idx]
    return ""

def actualizar_guia_jingle_bells(nota_tocada, ahora):
    global seq_idx, seq_status, seq_feedback_t, ultima_nota_esperada
    if seq_idx >= len(JINGLE_BELLS_SEQ):
        return
    esperada = JINGLE_BELLS_SEQ[seq_idx]
    if nota_tocada == esperada:
        seq_idx += 1
        seq_status = "ok"
        seq_feedback_t = ahora
        ultima_nota_esperada = ""
    else:
        seq_status = "wrong"
        seq_feedback_t = ahora
        ultima_nota_esperada = esperada

def reiniciar_guia():
    global seq_idx, seq_status, ultima_nota_esperada
    seq_idx = 0
    seq_status = "idle"
    ultima_nota_esperada = ""

def tocar_sonido_idx(idx):
    global ultima_nota_tocada, tiempo_ultima_nota
    if idx not in sonidos:
        return
    ahora = time.time()
    if ahora - last_play.get(idx, 0) < COOLDOWN:
        return
    try:
        sonidos[idx].play()
        last_play[idx] = ahora
        pulso_visual[idx] = ahora
        nota = nota_por_dedo[idx]
        ultima_nota_tocada = nota
        tiempo_ultima_nota = ahora
        actualizar_guia_jingle_bells(nota, ahora)
    except Exception as e:
        print("Error reproduciendo sonido:", e)

def obtener_dedos_metrica(results, area_x, area_y, area_w, area_h):
    """
    Calcula posición en pantalla y métrica vertical combinada (y relativa a muñeca +
    desplazamiento de punta respecto a articulación media) para 10 dedos:
    0..4: mano izquierda en pantalla (meñique -> pulgar)
    5..9: mano derecha en pantalla (pulgar -> meñique)
    """
    salida = [(None, None, None)] * 10
    if not results.multi_hand_landmarks:
        return salida

    hands_by_label = {}
    if results.multi_handedness:
        for lm, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            hands_by_label[label] = lm

    def mx(x_norm):
        return int(area_x + x_norm * area_w)

    def my(y_norm):
        return int(area_y + y_norm * area_h)

    if 'Left' in hands_by_label:
        lm = hands_by_label['Left']
        wrist_y = lm.landmark[0].y
        tips_rev = list(reversed(FINGER_TIPS))
        joints_rev = list(reversed(FINGER_JOINTS))
        for idx_local, (tip, joint) in enumerate(zip(tips_rev, joints_rev)):
            pt = lm.landmark[tip]
            pj = lm.landmark[joint]
            metrica = 0.6 * (pt.y - wrist_y) + 0.4 * (pt.y - pj.y)
            salida[idx_local] = (mx(pt.x), my(pt.y), metrica)

    if 'Right' in hands_by_label:
        lm = hands_by_label['Right']
        wrist_y = lm.landmark[0].y
        for idx_local, (tip, joint) in enumerate(zip(FINGER_TIPS, FINGER_JOINTS)):
            pt = lm.landmark[tip]
            pj = lm.landmark[joint]
            metrica = 0.6 * (pt.y - wrist_y) + 0.4 * (pt.y - pj.y)
            salida[5 + idx_local] = (mx(pt.x), my(pt.y), metrica)

    return salida

def dibujar_esqueleto_profesional(lienzo, results, area_x, area_y, area_w, area_h):
    if not results.multi_hand_landmarks:
        return

    for hand_landmarks in results.multi_hand_landmarks:
        pts = [
            (int(area_x + lm.x * area_w), int(area_y + lm.y * area_h))
            for lm in hand_landmarks.landmark
        ]

        # Conexiones de los 21 landmarks
        for c0, c1 in mp_hands.HAND_CONNECTIONS:
            cv2.line(lienzo, pts[c0], pts[c1], (190, 200, 215), 2, cv2.LINE_AA)

        # Puntos intermedios visuales sutiles en huesos largos (apoyo geométrico)
        for c0, c1 in mp_hands.HAND_CONNECTIONS:
            mid = ((pts[c0][0] + pts[c1][0]) // 2, (pts[c0][1] + pts[c1][1]) // 2)
            cv2.circle(lienzo, mid, 2, (110, 125, 145), -1, cv2.LINE_AA)

        # 21 landmarks oficiales
        for idx_pt, (px, py) in enumerate(pts):
            es_punta = idx_pt in FINGER_TIPS
            r = 5 if es_punta else 3
            col = (235, 185, 70) if es_punta else (120, 210, 160)
            cv2.circle(lienzo, (px, py), r + 2, (16, 20, 28), -1, cv2.LINE_AA)
            cv2.circle(lienzo, (px, py), r, col, -1, cv2.LINE_AA)

# --------------------------
# LIENZO 1280x720 + INTERFAZ SOBRIA Y PROFESIONAL
# --------------------------
def texto_tam(draw, texto, font):
    bbox = draw.textbbox((0, 0), texto, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]

def construir_lienzo_base(frame_cam, canvas_w=1280, canvas_h=720):
    panel_top_h = 138
    piano_h = 156
    disp_y = panel_top_h
    disp_h = canvas_h - panel_top_h - piano_h

    lienzo = np.full((canvas_h, canvas_w, 3), (14, 17, 24), dtype=np.uint8)

    cam_h, cam_w, _ = frame_cam.shape
    escala = min(canvas_w / cam_w, disp_h / cam_h)
    nuevo_w = max(1, int(cam_w * escala))
    nuevo_h = max(1, int(cam_h * escala))
    offset_x = (canvas_w - nuevo_w) // 2
    offset_y = disp_y + (disp_h - nuevo_h) // 2

    frame_ajustado = cv2.resize(frame_cam, (nuevo_w, nuevo_h), interpolation=cv2.INTER_LANCZOS4)
    lienzo[offset_y:offset_y + nuevo_h, offset_x:offset_x + nuevo_w] = frame_ajustado

    return lienzo, (offset_x, offset_y, nuevo_w, nuevo_h)

def renderizar_interfaz_profesional(lienzo_bgr, dedos_info, num_manos, ahora):
    h, w, _ = lienzo_bgr.shape
    panel_top_h = 138
    piano_h = 156
    y_piano = h - piano_h

    img = Image.fromarray(cv2.cvtColor(lienzo_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)

    # Panel superior sobrio
    draw_ov.rectangle([0, 0, w, panel_top_h], fill=(16, 20, 29, 245))
    draw_ov.line([(0, panel_top_h - 1), (w, panel_top_h - 1)], fill=(65, 78, 102, 255), width=2)

    dot_col = (64, 196, 130, 255) if num_manos > 0 else (115, 125, 142, 255)
    draw_ov.ellipse([20, 19, 32, 31], fill=dot_col)

    # Badge de última nota tocada
    activa_nota = (ahora - tiempo_ultima_nota) < 1.5 and ultima_nota_tocada
    bx1, by1, bx2, by2 = w - 186, 11, w - 20, 47
    bg_nota = (28, 76, 112, 245) if activa_nota else (26, 31, 42, 240)
    borde_nota = (90, 185, 245, 255) if activa_nota else (70, 80, 98, 255)
    draw_ov.rounded_rectangle([bx1, by1, bx2, by2], radius=8, fill=bg_nota, outline=borde_nota, width=1)

    # Tarjetas de Jingle Bells (sobrias y legibles)
    n_notas = len(JINGLE_BELLS_SEQ)
    margen_x = 20
    espacio = 8
    card_w = max(40, min(74, (w - 2 * margen_x - espacio * (n_notas - 1)) // n_notas))
    card_h = 54
    y_card = 64

    for idx_n, _ in enumerate(JINGLE_BELLS_SEQ):
        x1 = margen_x + idx_n * (card_w + espacio)
        x2 = x1 + card_w
        y2 = y_card + card_h

        if idx_n < seq_idx:
            fill_c, borde_c = (24, 38, 36, 225), (55, 92, 82, 255)
        elif idx_n == seq_idx:
            fill_c, borde_c = (34, 72, 108, 250), (235, 185, 70, 255)
        else:
            fill_c, borde_c = (26, 30, 40, 235), (62, 70, 86, 255)

        draw_ov.rounded_rectangle([x1, y_card, x2, y2], radius=7, fill=fill_c, outline=borde_c, width=2 if idx_n == seq_idx else 1)

    # Indicador discreto en dedos pulsados recientemente
    for i in range(10):
        if (ahora - pulso_visual[i]) < 0.25:
            x_px, y_px, _ = dedos_info[i]
            if x_px is not None and y_px is not None:
                nota = nota_por_dedo[i]
                lbl = f"{nota} · {NOMBRES_ES.get(nota[0], nota[0])}"
                tw, th = texto_tam(draw_ov, lbl, FONT_TIP)
                px1 = x_px - tw // 2 - 8
                py1 = y_px - th - 20
                px2 = x_px + tw // 2 + 8
                py2 = y_px - 9
                draw_ov.ellipse([x_px - 11, y_px - 11, x_px + 11, y_px + 11], outline=(90, 185, 245, 255), width=2)
                draw_ov.rounded_rectangle([px1, py1, px2, py2], radius=6, fill=(22, 28, 38, 235), outline=(90, 185, 245, 255), width=1)

    # Teclado inferior sobrio
    draw_ov.rectangle([0, y_piano - 8, w, h], fill=(16, 20, 29, 250))
    draw_ov.line([(0, y_piano - 8), (w, y_piano - 8)], fill=(65, 78, 102, 255), width=2)

    teclas_blancas = [
        ("C4", "Do"), ("D4", "Re"), ("E4", "Mi"), ("F4", "Fa"),
        ("G4", "Sol"), ("A4", "La"), ("B4", "Si"),
        ("C5", "Do"), ("D5", "Re"), ("E5", "Mi"), ("F5", "Fa"), ("G5", "Sol")
    ]
    n_blancas = len(teclas_blancas)
    key_w = w / n_blancas
    nota_objetivo = JINGLE_BELLS_SEQ[seq_idx] if seq_idx < len(JINGLE_BELLS_SEQ) else None
    notas_activas = {nota_por_dedo[i] for i in range(10) if (ahora - pulso_visual[i]) < 0.25}

    pos_blancas = []
    for idx_b, (nota_cod, _) in enumerate(teclas_blancas):
        x1 = int(idx_b * key_w) + 2
        x2 = int((idx_b + 1) * key_w) - 2
        pos_blancas.append((x1, x2, nota_cod))

        if nota_cod in notas_activas:
            col_b = (95, 190, 250, 255)    # Azul acero luminoso al tocar
        elif nota_cod == nota_objetivo:
            col_b = (242, 212, 132, 255)   # Dorado suave para la nota siguiente
        else:
            col_b = (224, 228, 235, 255)   # Blanco grisáceo sobrio (no deslumbra)

        draw_ov.rounded_rectangle([x1, y_piano, x2, h - 6], radius=6, fill=col_b, outline=(36, 42, 54, 255), width=1)

    negra_w = int(key_w * 0.54)
    negra_h = int(piano_h * 0.55)
    for idx_b in range(n_blancas - 1):
        nota_cod = teclas_blancas[idx_b][0]
        if nota_cod[0] not in ("E", "B"):
            x2_actual = pos_blancas[idx_b][1]
            nx1 = x2_actual - negra_w // 2
            nx2 = nx1 + negra_w
            draw_ov.rounded_rectangle([nx1, y_piano, nx2, y_piano + negra_h], radius=5, fill=(20, 24, 32, 255), outline=(10, 12, 16, 255), width=1)

    combinada = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(combinada)

    draw.text((42, 16), f"Manos: {num_manos}/2", font=FONT_UI_BOLD, fill=(235, 240, 248, 255))
    draw.text((178, 17), "[R] Reiniciar   ·   [ESC] Salir", font=FONT_UI, fill=(155, 166, 184, 255))

    if seq_idx >= len(JINGLE_BELLS_SEQ):
        estado_txt, estado_col = "Completado", (95, 215, 145, 255)
    elif (ahora - seq_feedback_t) < 0.85 and seq_status == "wrong":
        dedo_exp = describir_dedo_para_nota(ultima_nota_esperada)
        estado_txt, estado_col = f"Esperada: {ultima_nota_esperada} ({dedo_exp})", (245, 130, 115, 255)
    else:
        dedo_sig = describir_dedo_para_nota(nota_objetivo)
        estado_txt, estado_col = f"Siguiente: {nota_objetivo} · {dedo_sig}", (238, 196, 92, 255)

    tw_e, _ = texto_tam(draw, estado_txt, FONT_UI_BOLD)
    draw.text((bx1 - tw_e - 18, 19), estado_txt, font=FONT_UI_BOLD, fill=estado_col)

    nota_txt = f"Nota: {ultima_nota_tocada if ultima_nota_tocada else '--'}"
    tw_n, th_n = texto_tam(draw, nota_txt, FONT_NOTE_BIG)
    draw.text((bx1 + (bx2 - bx1 - tw_n) // 2, by1 + (by2 - by1 - th_n) // 2 - 1), nota_txt, font=FONT_NOTE_BIG, fill=(245, 248, 252, 255))

    for idx_n, nota_full in enumerate(JINGLE_BELLS_SEQ):
        x1 = margen_x + idx_n * (card_w + espacio)
        x2 = x1 + card_w
        letra = nota_full[0]
        nom_es = NOMBRES_ES.get(letra, letra)

        if idx_n < seq_idx:
            c1, c2 = (115, 155, 142, 255), (90, 125, 115, 255)
        elif idx_n == seq_idx:
            c1, c2 = (255, 255, 255, 255), (238, 205, 115, 255)
        else:
            c1, c2 = (218, 224, 235, 255), (140, 150, 168, 255)

        tw1, _ = texto_tam(draw, letra, FONT_NOTE_BIG)
        tw2, _ = texto_tam(draw, nom_es, FONT_NOTE_SUB)
        draw.text((x1 + (card_w - tw1) // 2, y_card + 7), letra, font=FONT_NOTE_BIG, fill=c1)
        draw.text((x1 + (card_w - tw2) // 2, y_card + 33), nom_es, font=FONT_NOTE_SUB, fill=c2)

    for i in range(10):
        if (ahora - pulso_visual[i]) < 0.25:
            x_px, y_px, _ = dedos_info[i]
            if x_px is not None and y_px is not None:
                nota = nota_por_dedo[i]
                lbl = f"{nota} · {NOMBRES_ES.get(nota[0], nota[0])}"
                tw, th = texto_tam(draw, lbl, FONT_TIP)
                draw.text((x_px - tw // 2, y_px - th - 16), lbl, font=FONT_TIP, fill=(245, 248, 252, 255))

    for idx_b, (_, nombre_es) in enumerate(teclas_blancas):
        x1 = int(idx_b * key_w) + 2
        x2 = int((idx_b + 1) * key_w) - 2
        tw, _ = texto_tam(draw, nombre_es, FONT_KEY)
        draw.text((x1 + (x2 - x1 - tw) // 2, h - 32), nombre_es, font=FONT_KEY, fill=(24, 28, 36, 255))

    return cv2.cvtColor(np.array(combinada.convert("RGB")), cv2.COLOR_RGB2BGR)

# --------------------------
# BUCLE PRINCIPAL
# --------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se puede abrir la cámara.")
    exit(1)

ventana = "Piano Virtual - Jingle Bells"
cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
cv2.resizeWindow(ventana, 1280, 720)

print("\n🎹 Piano activado — Interfaz sobria y detección por articulación.")
print("Pulsa [R] para reiniciar la secuencia y [ESC] para salir.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error leyendo frame.")
        break

    frame = cv2.flip(frame, 1)
    ahora = time.time()

    lienzo, (ax, ay, aw, ah) = construir_lienzo_base(frame, 1280, 720)

    rgb_cam = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_cam)
    num_manos = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0

    dedos_info = [(None, None, None)] * 10

    if results.multi_hand_landmarks:
        dibujar_esqueleto_profesional(lienzo, results, ax, ay, aw, ah)
        dedos_info = obtener_dedos_metrica(results, ax, ay, aw, ah)

        for i in range(10):
            x_px, y_px, metrica = dedos_info[i]
            if metrica is None:
                prev_metric[i] = None
                continue

            if prev_metric[i] is None:
                m_smooth = metrica
            else:
                m_smooth = alpha_smooth * metrica + (1 - alpha_smooth) * prev_metric[i]

            if prev_metric[i] is not None:
                dm = m_smooth - prev_metric[i]
                if dm > UMBRAL_PULSACION:
                    tocar_sonido_idx(i)
                elif dm < -0.012:
                    prev_metric[i] = m_smooth

            prev_metric[i] = m_smooth
    else:
        prev_metric = [None] * 10

    frame_final = renderizar_interfaz_profesional(lienzo, dedos_info, num_manos, ahora)

    cv2.imshow(ventana, frame_final)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key in (ord('r'), ord('R')):
        reiniciar_guia()

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()