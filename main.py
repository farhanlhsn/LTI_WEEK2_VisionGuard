from __future__ import print_function
import cv2 as cv
import numpy as np

# ==================== KONFIGURASI CASCADE CLASSIFIER ====================
# Path menuju file XML Haar Cascade untuk deteksi wajah dan mata
face_cascade_name = "haarcascade/haarcascade_frontalface_alt2.xml"
eyes_cascade_name = "haarcascade/haarcascade_eye_tree_eyeglasses.xml"

# Inisialisasi objek CascadeClassifier (akan di-load di main)
face_cascade = cv.CascadeClassifier()
eyes_cascade = cv.CascadeClassifier()

# ==================== FUNGSI PREDIKSI MATA KEDUA ====================
def predict_second_eye(detected_eye, face_w, face_h, direction='right'):
    """
    Prediksi posisi mata kedua ketika hanya satu mata terdeteksi.
    Berdasarkan anatomi wajah: jarak antar mata ≈ 30% lebar wajah.
    """
    # Unpack koordinat mata yang terdeteksi
    ex, ey, ew, eh = detected_eye
    
    # Estimasi jarak horizontal antar mata (30% lebar wajah)
    eye_distance = int(0.30 * face_w)
    
    # Jika mata terdeteksi di kiri, prediksi mata kanan
    if direction == 'right':
        pred_ex = ex + eye_distance
        # Tambah sedikit variasi vertikal acak untuk simulasi realistis
        pred_ey = ey + int(np.random.normal(0, eh * 0.1))
    else:  # Jika mata terdeteksi di kanan, prediksi mata kiri
        pred_ex = max(0, ex - eye_distance)
        pred_ey = ey + int(np.random.normal(0, eh * 0.1))
    
    # Prediksi ukuran mirip dengan mata terdeteksi
    pred_ew = ew
    pred_eh = eh
    
    return (pred_ex, pred_ey, pred_ew, pred_eh)

# ==================== FUNGSI VALIDASI GEOMETRI MATA ====================
def validate_eye_pair(eye1, eye2, face_w, face_h, tolerance=0.15):
    """
    Validasi apakah 2 deteksi mata membentuk pasangan yang valid.
    tolerance: batas toleransi vertikal (default 15% tinggi wajah).
    """
    # Unpack bounding box mata pertama
    (x1, y1, w1, h1) = eye1
    # Unpack bounding box mata kedua
    (x2, y2, w2, h2) = eye2
    
    # Hitung titik tengah setiap mata
    cx1, cy1 = x1 + w1//2, y1 + h1//2
    cx2, cy2 = x2 + w2//2, y2 + h2//2
    
    # Validasi 1: Jarak horizontal harus 25-50% lebar wajah
    eye_distance = abs(cx2 - cx1)
    if not (0.25 * face_w < eye_distance < 0.5 * face_w):
        return False  # Jarak tidak wajar
    
    # Validasi 2: Alignment vertikal tidak boleh terlalu miring
    if abs(cy2 - cy1) > tolerance * face_h:
        return False  # Selisih vertikal terlalu besar
    
    # Validasi 3: Jarak minimum agar tidak terlalu dekat
    if eye_distance < 0.15 * face_w:
        return False  # Terlalu dekat, kemungkinan false detection
    
    return True  # Lolos semua validasi

# ==================== FUNGSI ROI ADAPTIF ====================
def calculate_adaptive_roi(eyes_abs, face_xywh, frame_shape):
    """
    Hitung ROI (Region of Interest) secara adaptif berdasarkan posisi mata.
    ROI mencakup area di sekitar kedua mata dengan padding proporsional.
    """
    # Unpack koordinat mata pertama
    (x1, y1, w1, h1) = eyes_abs[0]
    # Unpack koordinat mata kedua
    (x2, y2, w2, h2) = eyes_abs[1]
    
    # Hitung bounding box gabungan kedua mata
    minx, miny = min(x1, x2), min(y1, y2)
    maxx, maxy = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
    
    # Hitung titik tengah untuk ekspansi simetris
    center_x = (minx + maxx) // 2
    center_y = (miny + maxy) // 2
    
    # Ekspansi area: 80% horizontal, 150% vertical untuk menangkap frame goggles
    roi_width = int((maxx - minx) * 1.8)
    roi_height = int((maxy - miny) * 2.5)
    
    # Batasi aspect ratio agar tidak terlalu tinggi/sempit
    roi_height = min(roi_height, int(roi_width * 0.6))
    
    # Pastikan ROI tidak keluar batas frame (kiri/atas)
    rx = max(center_x - roi_width//2, 0)
    ry = max(center_y - roi_height//2, 0)
    
    # Pastikan ROI tidak keluar batas frame (kanan/bawah)
    rw = min(roi_width, frame_shape[1] - rx)
    rh = min(roi_height, frame_shape[0] - ry)
    
    return rx, ry, rw, rh

# ==================== FUNGSI ANALISIS KONTUR ====================
def analyze_contour_quality(contours, roi_area):
    """
    Analisis kualitas kontur untuk membedakan goggles vs kacamata biasa.
    Goggles punya frame kontinyu tebal dengan area besar.
    """
    # Jika tidak ada kontur, return nilai nol
    if not contours:
        return 0.0, 0
    
    # Filter kontur yang cukup besar (minimal 2% area ROI)
    valid_contours = [cnt for cnt in contours if cv.contourArea(cnt) > roi_area * 0.02]
    
    # Analisis setiap kontur valid
    best_score = 0.0
    for cnt in valid_contours:
        area = cv.contourArea(cnt)
        perimeter = cv.arcLength(cnt, True)
        
        if perimeter > 0:
            # Hitung circularity: 4π*area/perimeter²
            # Lingkaran sempurna = 1, frame panjang ~0
            circularity = 4 * np.pi * area / (perimeter ** 2)
            
            # Score: reward area besar DAN circularity rendah (bukan bentuk bulat)
            score = area * (1 - circularity)
            best_score = max(best_score, score)
    
    return best_score, len(valid_contours)

# ==================== FUNGSI ANALISIS WARNA ====================
def analyze_goggles_color(roi_color):
    """
    Analisis warna material: goggles safety punya area transparan/putih
    dan frame gelap. Kacamata biasa warna lebih variatif.
    """
    # Konversi BGR ke HSV untuk analisis warna lebih mudah
    hsv = cv.cvtColor(roi_color, cv.COLOR_BGR2HSV)
    
    # Deteksi area transparan/putih terang (lensa goggles)
    lower_transparent = np.array([0, 0, 180])   # Rentang pucat terang
    upper_transparent = np.array([180, 60, 255])
    bright_mask = cv.inRange(hsv, lower_transparent, upper_transparent)
    
    # Deteksi area gelap (frame goggles tebal)
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 80])
    dark_mask = cv.inRange(hsv, lower_dark, upper_dark)
    
    # Hitung total piksel ROI
    total_pixels = roi_color.shape[0] * roi_color.shape[1]
    
    # Hitung rasio area terang dan gelap
    bright_ratio = np.count_nonzero(bright_mask) / total_pixels
    dark_ratio = np.count_nonzero(dark_mask) / total_pixels
    
    return bright_ratio, dark_ratio

# ==================== FUNGSI THRESHOLD ADAPTIF ====================
def get_adaptive_thresholds(roi_gray):
    """
    Dapatkan threshold dinamis berdasarkan brightness ROI.
    Scene terang butuh threshold lebih tinggi agar tidak over-detect.
    """
    # Hitung rata-rata kecerahan ROI
    mean_brightness = np.mean(roi_gray)
    
    # Jika scene terang (>150), naikkan threshold edge
    if mean_brightness > 150:
        return 0.15, 0.25  # edge_density, coverage
    else:
        return 0.12, 0.20

# ==================== FUNGSI HEURISTIK UTAMA ====================
def goggles_heuristic(frame_gray, frame_color, face_xywh, eyes_rel, use_color=True):
    """
    Heuristik utama untuk mendeteksi SAFETY GOGGLES vs kacamata biasa.
    Menggabungkan multiple metrik untuk mengurangi false positive.
    use_color: flag untuk mengaktifkan/nonaktifkan pengecekan warna.
    """
    # Unpack koordinat wajah
    x, y, w, h = face_xywh
    
    # Early exit: minimal harus ada 1 mata terdeteksi
    if len(eyes_rel) < 1:
        return False, 0.0, None, "NO GOGGLES"
    
    # Jika hanya 1 mata, prediksi mata kedua
    if len(eyes_rel) == 1:
        # Tentukan apakah mata terdeteksi di kiri atau kanan
        eye_x = eyes_rel[0][0]
        face_center_x = w // 2
        
        # Prediksi mata pasangan
        if eye_x < face_center_x:  # Mata kiri terdeteksi, prediksi kanan
            predicted_eye = predict_second_eye(eyes_rel[0], w, h, direction='right')
        else:  # Mata kanan terdeteksi, prediksi kiri
            predicted_eye = predict_second_eye(eyes_rel[0], w, h, direction='left')
        
        # Tambahkan mata prediksi ke list
        eyes_rel.append(predicted_eye)
    
    # Validasi geometri pasangan mata 
    # Cek apakah ada mata hasil prediksi
    has_predicted = len(eyes_rel) == 2 and any(e[0] < 0 or e[1] < 0 for e in eyes_rel)
    tolerance = 0.20 if has_predicted else 0.15  
    
    if not validate_eye_pair(eyes_rel[0], eyes_rel[1], w, h, tolerance=tolerance):
        return False, 0.0, None, "NO GOGGLES"
    
    # Konversi koordinat mata dari relative ke absolute (dengan offset wajah)
    eyes_abs = [(x + ex, y + ey, ew, eh) for (ex, ey, ew, eh) in eyes_rel]
    eyes_abs.sort(key=lambda b: b[0])  # Urutkan dari kiri ke kanan
    
    # Hitung ROI secara adaptif
    rx, ry, rw, rh = calculate_adaptive_roi(eyes_abs, (x,y,w,h), frame_gray.shape)
    
    # Pastikan ROI valid (tidak nol atau negatif)
    if rw <= 0 or rh <= 0:
        return False, 0.0, None, "NO GOGGLES"
    
    # Extract ROI dalam grayscale dan color
    roi_gray = frame_gray[ry:ry+rh, rx:rx+rw]
    roi_color = frame_color[ry:ry+rh, rx:rx+rw]
    
    # Pre-processing: Gaussian blur untuk reduksi noise
    roi_blur = cv.GaussianBlur(roi_gray, (5, 5), 1.2)
    
    # Adaptive Canny: threshold berdasarkan median ROI
    v = np.median(roi_blur)
    lower = int(max(0, (1.0 - 0.33) * v))
    upper = int(min(255, (1.0 + 0.33) * v))
    edges = cv.Canny(roi_blur, lower, upper)
    
    # Dilate untuk menekankan frame tebal goggles
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    edges_d = cv.dilate(edges, kernel, iterations=2)
    
    # METRIK 1: Edge density versi tebal (frame goggles = banyak edge)
    edge_density_thick = float(np.count_nonzero(edges_d)) / float(edges_d.size + 1e-6)
    
    # METRIK 2: Analisis kualitas kontur
    contours, _ = cv.findContours(edges_d, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contour_quality, valid_contours = analyze_contour_quality(contours, rw*rh)
    
    # METRIK 3: Rasio area ROI terhadap area wajah
    roi_area_ratio = (rw * rh) / (w * h)
    
    # METRIK 4 & 5: Warna dan threshold adaptif
    bright_ratio, dark_ratio = analyze_goggles_color(roi_color) if use_color else (0.5, 0.5)
    edge_thresh, coverage_thresh = get_adaptive_thresholds(roi_gray)
    
    # Skor gabungan dengan bobot tertentu
    score = (
        0.4 * edge_density_thick +          # Bobot utama: edge tebal (frame)
        0.3 * contour_quality +             # Bobot kedua: kualitas kontur
        0.2 * min(roi_area_ratio, 0.5) +    # Bobot ketiga: ukuran ROI
        0.1 * (bright_ratio + dark_ratio)   # Bobot keempat: warna khas
    )
    
    # RULE KHUSUS SAFETY GOGGLES (threshold KETAT untuk reduksi false positive)
    is_goggles = (
        edge_density_thick > edge_thresh and          # Banyak edge tebal
        contour_quality > coverage_thresh and         # Kontur berkualitas
        roi_area_ratio > 0.18 and                     # ROI cukup besar
        valid_contours <= 3 and                       # Tidak banyak kontur kecil
        bright_ratio > 0.25 and                       # Ada area transparan
        dark_ratio > 0.05 and                         # Ada frame gelap
        score > 0.15                                  # Skor total tinggi
    )
    
    # Status untuk visualisasi
    if is_goggles:
        status = "SAFETY GOGGLES"
    elif edge_density_thick > 0.06 or contour_quality > 0.08:
        status = "REGULAR GLASSES"
    else:
        status = "NO GOGGLES"
    
    return is_goggles, score, (rx, ry, rw, rh), status

# ==================== FUNGSI DETEKSI DAN DISPLAY ====================
def detectAndDisplay(frame, use_eye_prediction=True):
    """
    Fungsi utama untuk mendeteksi wajah, mata, dan mengevaluasi goggles.
    use_eye_prediction: aktifkan prediksi mata kedua jika hanya satu terdeteksi.
    """
    # Konversi frame BGR ke grayscale untuk deteksi cascade
    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    
    # Pre-processing: CLAHE untuk meningkatkan kontras lokal
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    frame_gray = clahe.apply(frame_gray)
    
    # Counter untuk statistik
    countEyes = 0
    countFaces = 0
    
    # Deteksi wajah dengan parameter konservatif
    faces = face_cascade.detectMultiScale(
        frame_gray,
        scaleFactor=1.01,      # Faktor skala lebih kecil = lebih akurat
        minNeighbors=10,        # Minimal tetangga lebih tinggi = reduksi false positive
        minSize=(100, 100)     # Ukuran minimal wajah (filter noise kecil)
    )

    # Loop setiap wajah yang terdeteksi
    for (x, y, w, h) in faces:
        countFaces += 1  # Increment counter wajah
        
        # Gambar elips magenta di sekitar wajah untuk visualisasi
        center = (x + w//2, y + h//2)
        frame = cv.ellipse(frame, center, (w//2, h//2), 0, 0, 360, (255, 0, 255), 4)
        
        # Extract region of interest (ROI) wajah dalam grayscale
        faceROI = frame_gray[y:y+h, x:x+w]
        
        # Batasi deteksi mata hanya di bagian atas wajah (55% dari tinggi)
        upper_h = int(h * 0.55)
        upper_face = faceROI[0:upper_h, :]
        
        # UTAMA: Deteksi mata dengan parameter yang DAPAT DITUNING
        eyes = eyes_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.01,      # [TUNING] Lebih halus = lebih banyak deteksi
            minNeighbors=5,        # [TUNING] DITURUNKAN dari 12 untuk lebih sensitif
            minSize=(int(w*0.12), int(h*0.06)),  # [TUNING] DITURUNKAN 20% untuk deteksi lebih kecil
            maxSize=(int(w*0.4), int(h*0.25))    # [TUNING] DINAIKKAN untuk deteksi lebih besar
        )
        
        # Filter mata berdasarkan ukuran proporsional terhadap wajah
        filtered = []
        for (ex, ey, ew, eh) in eyes:
            # Lewati jika terlalu kecil atau terlalu besar relatif terhadap wajah
            if ew < w * 0.08 or ew > w * 0.7:  # [TUNING] DILONGGARKAN dari 0.1-0.6
                continue
            if eh < h * 0.05 or eh > h * 0.5:  # [TUNING] DILONGGARKAN dari 0.08-0.4
                continue
            filtered.append((ex, ey, ew, eh))
        
        # Urutkan berdasarkan posisi X (kiri ke kanan)
        filtered.sort(key=lambda b: b[0])
        
        # LOGIKA BARU: Tangani kasus 1 atau 2 mata
        if len(filtered) >= 1:
            # Jika ada 2+ mata, ambil yang paling kiri dan kanan (hindari deteksi ganda di tengah)
            if len(filtered) >= 2:
                eyes_pair = [filtered[0], filtered[-1]]
            else:
                # Hanya 1 mata, gunakan prediksi jika diaktifkan
                eyes_pair = filtered if not use_eye_prediction else filtered
            
            # Evaluasi heuristik goggles
            is_goggles, score, roi_box, status = goggles_heuristic(
                frame_gray, frame, (x, y, w, h), eyes_pair
            )

            # Gambar hasil jika ROI valid
            if roi_box is not None:
                # Unpack koordinat ROI
                rx, ry, rw, rh = roi_box
                
                # Pilih warna berdasarkan hasil deteksi
                if is_goggles:
                    color = (0, 255, 0)  # HIJAU untuk SAFETY GOGGLES
                    text = f"{status}"
                elif "GLASSES" in status:
                    color = (0, 255, 255)  # KUNING untuk Kacamata Biasa
                    text = f"{status}"
                else:
                    color = (0, 0, 255)  # MERAH untuk No Goggles
                    text = status

                # Gambar bounding box ROI
                cv.rectangle(frame, (rx, ry), (rx+rw, ry+rh), color, 2)
                
                # Tampilkan teks status di atas ROI
                cv.putText(
                    frame,
                    text,
                    (rx, max(ry-10, 20)),  # Pastikan tidak keluar layar
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        # Gambar lingkaran di setiap mata yang terdeteksi (hanya yang asli, bukan prediksi)
        for (ex, ey, ew, eh) in filtered:
            countEyes += 1  # Increment counter mata
            eye_center = (x + ex + ew // 2, y + ey + eh // 2)
            radius = int(round((ew + eh) * 0.25)) + 10
            frame = cv.circle(frame, eye_center, radius-10, (255, 0, 0), 2)
    
    # Tampilkan statistik jumlah wajah dan mata di pojok kiri atas
    cv.putText(frame, f"Faces: {countFaces}", (10, 50), 
               cv.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
    cv.putText(frame, f"Eyes: {countEyes}", (10, 100), 
               cv.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

    # Resize frame untuk tampilan lebih kecil dan cepat
    height, width = frame.shape[:2]
    resize = cv.resize(frame, (int(width // 1.2), int(height // 1.2)))
    cv.imshow('VisionGuard', resize)

# ==================== FUNGSI VIDEO SOURCE ====================
def webcam_source():
    """
    Gunakan webcam sebagai input dengan temporal filtering.
    Tekan 'ESC' untuk keluar, 'd' untuk toggle debug mode.
    """
    # Buka webcam default (index 0)
    cap = cv.VideoCapture(0)
    if not cap.isOpened:
        print('--(!)Error opening video capture')
        exit(0)
    
    # Tampilkan instruksi
    print("Tekan 'ESC' untuk keluar...")
    
    # Loop utama webcam
    while True:
        # Baca frame dari webcam
        ret, frame = cap.read()
        if frame is None:
            print('--(!) No captured frame -- Break!')
            break
        
        # Proses deteksi
        detectAndDisplay(frame)
        
        # Cek input keyboard
        key = cv.waitKey(10)
        if key == 27:  # ESC key
            break
            
    # Bersihkan resource
    cap.release()
    cv.destroyAllWindows()

# ==================== FUNGSI IMAGE SOURCE ====================
def image_source():
    """
    Gunakan gambar statis sebagai input.
    Path gambar dapat diubah di dalam fungsi ini.
    """
    import os
    img_path = input("Masukkan path gambar: ").strip()
    if not os.path.isfile(img_path):
        print(f"--(!) File not found: {img_path}")
        return
    img = cv.imread(img_path)

    if img is None:
        print(f"--(!) Image can't be accessed: {img_path}")
        return

    # Proses dan tampilkan gambar
    detectAndDisplay(img)
    cv.waitKey(0)  # Tunggu input keyboard
    cv.destroyAllWindows()

# ==================== FUNGSI MAIN ====================
def main():
    """
    Fungsi utama: load classifier dan tampilkan menu interaktif.
    """
    # 1. Load Haar Cascade classifier
    if not face_cascade.load(cv.samples.findFile(face_cascade_name)):
        print('--(!)Error loading face cascade')
        exit(0)
    if not eyes_cascade.load(cv.samples.findFile(eyes_cascade_name)):
        print('--(!)Error loading eyes cascade')
        exit(0)
    
    # 2. Tampilkan menu interaktif
    print("\n" + "="*50)
    print("VisionGuard - Safety Goggles Detection System")
    print("="*50)
    print("1. Webcam Mode")
    print("2. Image Mode")
    print("4. Exit")
    
    # Ambil input pengguna
    choice = input("\nPilih mode [1-4]: ").strip()
    
    # Jalankan mode yang dipilih
    if choice == '1':
        # Mode webcam
        webcam_source()
    elif choice == '2':
        # Mode gambar statis
        image_source()
    else:
        # Keluar
        print("Exiting...")

# ==================== ENTRY POINT ====================
# Pastikan main() hanya dijalankan jika file di-run langsung
if __name__ == "__main__":
    main()