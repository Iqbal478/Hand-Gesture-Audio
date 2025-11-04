import cv2
import time
import os
from gtts import gTTS
import pygame
import mediapipe as mp

# ----------------- Pengaturan -----------------
# Coba indeks 0 atau 1. Jika masih gagal, ganti ke (0, cv2.CAP_MSMF)
CAM_INDEX = 0 
DEBOUNCE_TIME = 1.0
COOLDOWN_TIME = 2.5
SPEECH_LANG = "id"

GESTURES = {
    "INDEX": ("Perkenalkan", "perkenalkan.mp3"),
    "PALM": ("Nama saya", "nama_saya.mp3"),
    "FOUR": ("Muhammad", "mhmd.mp3"),
    "ROCK": ("Iqbal", "iqbal.mp3"),
    "PINKY": ("Salam kenal", "salam_kenal.mp3"),
    "FIST": ("TERIMAKASIH", "terimakasih.mp3"),
}

# ----------------- Menyiapkan Audio -----------------
# Membuat file audio (jika belum ada)
print("Memastikan file audio tersedia...")
for _, (text, fname) in GESTURES.items():
    if not os.path.exists(fname):
        try:
            tts = gTTS(text, lang=SPEECH_LANG)
            tts.save(fname)
            print(f"File {fname} berhasil dibuat.")
        except Exception as e:
            print(f"Gagal membuat file TTS {fname}: {e}")

pygame.mixer.init()

def play_audio(fname):
    """Memutar file audio menggunakan Pygame."""
    if os.path.exists(fname):
        pygame.mixer.music.load(fname)
        pygame.mixer.music.play()

# ----------------- MediaPipe -----------------
mp_hands = mp.solutions.hands
# Gunakan 'with' untuk memastikan sumber daya Hands dikelola dengan benar
hands = mp_hands.Hands(
    max_num_hands=1, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils # Perubahan: ganti mp_draw menjadi mp_drawing

# ----------------- Kamera -----------------
# Ganti indeks CAM_INDEX jika 0 gagal. Menggunakan CAP_DSHOW karena saran dari troubleshooting sebelumnya
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("\n[KESALAHAN FATAL] Tidak bisa membuka kamera. Cek indeks kamera (CAM_INDEX) dan izin Windows!")
    exit()

# ----------------- Fungsi bantu -----------------
def fingers_status(lm, handedness_label):
    """Menentukan status jari (terbuka/tertutup)."""
    status = {}
    tips = [4, 8, 12, 16, 20] # Ujung jari
    pips = [3, 6, 10, 14, 18] # Persendian tengah

    # Jempol menggunakan koordinat X karena pergerakannya horizontal
    # Catatan: Perbandingan ini mungkin perlu disesuaikan tergantung orientasi kamera
    if handedness_label == "Right":
        # Jempol terbuka jika ujungnya lebih ke kiri dari pangkal (untuk kamera menghadap user)
        status["THUMB"] = lm[tips[0]].x < lm[pips[0]].x
    else:
        # Jempol terbuka jika ujungnya lebih ke kanan dari pangkal
        status["THUMB"] = lm[tips[0]].x > lm[pips[0]].x

    # Jari lain menggunakan koordinat Y (vertikal)
    status["INDEX"] = lm[tips[1]].y < lm[pips[1]].y
    status["MIDDLE"] = lm[tips[2]].y < lm[pips[2]].y
    status["RING"] = lm[tips[3]].y < lm[pips[3]].y
    status["PINKY"] = lm[tips[4]].y < lm[pips[4]].y
    return status

def detect_gesture(status):
    """Mengidentifikasi gerakan berdasarkan status jari."""
    t = status
    count = sum([t["THUMB"], t["INDEX"], t["MIDDLE"], t["RING"], t["PINKY"]])

    if count == 0:
        return "FIST"
    if count == 5:
        return "PALM"
    # Angka 4: Empat jari terbuka, jempol tertutup (perlu cek ulang logika ini)
    if (t["INDEX"] and t["MIDDLE"] and t["RING"] and t["PINKY"]) and not t["THUMB"]:
        return "FOUR"
    # Telunjuk: Hanya telunjuk terbuka
    if t["INDEX"] and not (t["MIDDLE"] or t["RING"] or t["PINKY"] or t["THUMB"]):
        return "INDEX"
    # Kelingking: Hanya kelingking terbuka
    if t["PINKY"] and not (t["INDEX"] or t["MIDDLE"] or t["RING"] or t["THUMB"]):
        return "PINKY"
    # Rock (Kornu) / I Love You: Jempol, Telunjuk, Kelingking terbuka
    if t["INDEX"] and t["PINKY"] and t["THUMB"] and not (t["MIDDLE"] or t["RING"]):
        return "ROCK"
        
    return None

def draw_text_with_outline(frame, text, pos, font, scale, color, thickness, outline_color=(0, 0, 0), outline_thickness=3):
    """Tulis teks dengan outline (stroke) agar terlihat di semua latar."""
    x, y = pos
    # Buat layer border
    for dx in range(-outline_thickness, outline_thickness + 1):
        for dy in range(-outline_thickness, outline_thickness + 1):
            if dx != 0 or dy != 0:
                cv2.putText(frame, text, (x + dx, y + dy), font, scale, outline_color, thickness)
    # Lapisan utama (teks utama)
    cv2.putText(frame, text, pos, font, scale, color, thickness + 1)


# ----------------- Main Loop -----------------
last_detected = None
last_time = 0
last_played = {}
display_text = ""

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    # 1. PRE-PROCESSING
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 2. PROSES DENGAN MEDIAPIPE
    res = hands.process(frame_rgb) 
    
    # 3. INISIALISASI VARIABEL
    gesture = None
    handedness_label = "Right" # Default label
    
    # 4. CEK DETEKSI TANGAN (RES diganti dari RESULTS)
    if res.multi_hand_landmarks: 
        # Indentasi SANGAT PENTING di sini
        
        for hand_landmarks in res.multi_hand_landmarks:
            # Dapatkan label tangan (Kanan atau Kiri)
            if res.multi_handedness:
                handedness_label = res.multi_handedness[0].classification[0].label
            
            # GAMBAR LANDMARK (Solusi #2: Indentasi dikoreksi)
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Hitung Status Jari dan Deteksi Gerakan
            status = fingers_status(hand_landmarks.landmark, handedness_label)
            gesture = detect_gesture(status)

            # Gambar Kotak Pembatas (Bounding Box)
            h, w, _ = frame.shape
            xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
            ys = [int(lm.y * h) for lm in hand_landmarks.landmark]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            cv2.rectangle(frame, (x1-10, y1-10), (x2+10, y2+10), (255, 0, 0), 2)


    # 5. LOGIKA AUDIO DAN COOLDOWN (Sejajar dengan 'if res.multi_hand_landmarks')
    now = time.time()

    if gesture and gesture in GESTURES:
        # Logika debounce dan cooldown
        if gesture == last_detected:
            if now - last_played.get(gesture, 0) > COOLDOWN_TIME:
                text, audio = GESTURES[gesture]
                display_text = text
                play_audio(audio)
                last_played[gesture] = now
        else:
            # Deteksi gerakan baru
            text, audio = GESTURES[gesture]
            display_text = text
            play_audio(audio)
            last_played[gesture] = now
            last_detected = gesture
            last_time = now
    elif gesture is None:
        last_detected = None

    # 6. TAMPILKAN TEKS DAN FRAME
    if display_text:
        draw_text_with_outline(frame, display_text, (50, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                               (0, 255, 0), 3, outline_color=(0, 0, 0), outline_thickness=3)

    cv2.imshow("Hand Sign Language Detection", frame)

    # 7. KELUAR LOOP
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------- CLEANUP -----------------
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("Program dihentikan.")
