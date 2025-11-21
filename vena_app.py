# vena_app.py
# GUI PyQt5 untuk deteksi vena + penjelasan per gambar yang dipilih
# Pastikan: pip install pyqt5 opencv-python pillow numpy ultralytics

import sys
import os
import cv2
import numpy as np
from ultralytics import YOLO
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFileDialog, QMessageBox, QProgressBar, QListWidget, QTextEdit
)

# ------------ CONFIG ------------
MODEL_PATH = os.path.join("runs", "detect", "train10", "weights", "best.pt")
CONF_THRESHOLD_DEFAULT = 0.25
WIN_W, WIN_H = 1000, 700
# --------------------------------

class DetectorThread(QThread):
    result_ready = pyqtSignal(np.ndarray, list, float, list)  # annotated RGB, conf list, percent area, boxes_xyxy
    error = pyqtSignal(str)

    def __init__(self, model, img_path, conf_thresh=0.25):
        super().__init__()
        self.model = model
        self.img_path = img_path
        self.conf_thresh = conf_thresh

    def run(self):
        try:
            results = self.model.predict(self.img_path, imgsz=640, conf=self.conf_thresh, verbose=False)
            if len(results) == 0:
                self.error.emit("Model tidak mengembalikan hasil.")
                return
            res = results[0]
            annotated = res.plot()  # RGB numpy array
            # boxes xyxy and confidences (handle empty)
            boxes_xyxy = np.array([])
            confs = np.array([])
            if hasattr(res, "boxes") and getattr(res, "boxes") is not None:
                try:
                    boxes_xyxy = res.boxes.xyxy.cpu().numpy() if hasattr(res.boxes, "xyxy") else np.array([])
                    confs = res.boxes.conf.cpu().numpy() if hasattr(res.boxes, "conf") else np.array([])
                except Exception:
                    boxes_xyxy = np.array([])
                    confs = np.array([])

            # compute detected area (pixels)
            detected_area = 0.0
            h, w = annotated.shape[:2]
            for b in boxes_xyxy:
                x1, y1, x2, y2 = map(float, b)
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                detected_area += bw * bh
            total_area = w * h if (w > 0 and h > 0) else 1.0
            percent_area = (detected_area / total_area) * 100.0

            conf_list = [float(c) for c in confs.tolist()] if confs.size else []
            self.result_ready.emit(annotated, conf_list, percent_area, boxes_xyxy.tolist())
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vena Detection — Safitt")
        self.setFixedSize(WIN_W, WIN_H)
        self.model = None
        self.img_path = ""
        self.last_annotated = None  # RGB numpy
        self.init_ui()
        self.load_model()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        # Left: image display
        self.img_label = QLabel("No Image")
        self.img_label.setFixedSize(640, 480)
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setStyleSheet("background-color: #101216; color:#888; border:1px solid #444;")
        self.img_label.setFont(QFont("Arial", 12))

        # Right: controls + info
        self.load_btn = QPushButton("📁 Load Image")
        self.load_btn.clicked.connect(self.on_load_image)
        self.detect_btn = QPushButton("🔍 Detect")
        self.detect_btn.clicked.connect(self.on_detect)
        self.save_btn = QPushButton("💾 Save Result")
        self.save_btn.clicked.connect(self.on_save)
        self.reset_btn = QPushButton("♻ Reset")
        self.reset_btn.clicked.connect(self.on_reset)

        self.conf_list_widget = QListWidget()
        self.percent_label = QLabel("Area terdeteksi: - %")
        self.percent_label.setFont(QFont("Arial", 10, QFont.Bold))

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()

        # NEW: Explanation text (per selected image)
        self.explain_text = QTextEdit()
        self.explain_text.setReadOnly(True)
        self.explain_text.setFixedHeight(220)
        self.explain_text.setStyleSheet("background-color:#0f1720; color:#ddd; padding:6px;")

        # right layout
        right_layout = QVBoxLayout()
        right_layout.addWidget(self.load_btn)
        right_layout.addWidget(self.detect_btn)
        right_layout.addWidget(self.save_btn)
        right_layout.addWidget(self.reset_btn)
        right_layout.addSpacing(6)
        right_layout.addWidget(QLabel("Detections (confidence):"))
        right_layout.addWidget(self.conf_list_widget)
        right_layout.addWidget(self.percent_label)
        right_layout.addWidget(self.progress)
        right_layout.addSpacing(6)
        right_layout.addWidget(QLabel("Penjelasan untuk gambar terpilih:"))
        right_layout.addWidget(self.explain_text)
        right_layout.addStretch()

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.img_label)
        main_layout.addLayout(right_layout)
        central.setLayout(main_layout)

        # status bar and style
        self.statusBar().showMessage("Ready")
        btn_style = """
            QPushButton {
                background-color: #2E86AB; color: white; padding: 8px; border-radius: 6px;
            }
            QPushButton:hover { background-color: #236B8E; }
        """
        self.load_btn.setStyleSheet(btn_style)
        self.detect_btn.setStyleSheet(btn_style)
        self.save_btn.setStyleSheet(btn_style)
        self.reset_btn.setStyleSheet("background-color: #E94B3C; color: white; padding: 8px; border-radius: 6px;")

    def load_model(self):
        self.statusBar().showMessage("Memuat model...")
        try:
            if os.path.exists(MODEL_PATH):
                self.model = YOLO(MODEL_PATH)
                self.statusBar().showMessage(f"Model dimuat: {MODEL_PATH}")
            else:
                # fallback ke pretrained kecil
                self.model = YOLO("yolov8n.pt")
                self.statusBar().showMessage("Model 'yolov8n' dimuat sebagai fallback.")
        except Exception as e:
            QMessageBox.critical(self, "Model Error", f"Gagal memuat model:\n{e}")
            self.statusBar().showMessage("Error memuat model")

    def on_load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Pilih Gambar", "", "Images (*.png *.jpg *.jpeg)")
        if path:
            self.img_path = path
            self.show_image(path)
            self.conf_list_widget.clear()
            self.percent_label.setText("Area terdeteksi: - %")
            self.explain_text.setPlainText(self._explain_default())  # show a short default when loaded
            self.statusBar().showMessage(f"Gambar dipilih: {os.path.basename(path)}")
            self.last_annotated = None

    def show_image(self, path_or_np):
        if isinstance(path_or_np, str):
            pix = QPixmap(path_or_np)
            pix = pix.scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.img_label.setPixmap(pix)
            self.img_label.setText("")
        else:
            # numpy RGB -> QImage
            h, w, ch = path_or_np.shape
            bytes_per_line = ch * w
            qimg = QImage(path_or_np.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.img_label.setPixmap(pix)
            self.img_label.setText("")

    def on_detect(self):
        if not self.img_path:
            QMessageBox.warning(self, "Belum ada gambar", "Silakan load gambar terlebih dahulu.")
            return
        if self.model is None:
            QMessageBox.critical(self, "Model tidak ada", "Model belum dimuat.")
            return

        self.progress.show()
        self.statusBar().showMessage("Menjalankan deteksi...")
        self.detect_btn.setEnabled(False)
        self.load_btn.setEnabled(False)
        self.save_btn.setEnabled(False)

        self.worker = DetectorThread(self.model, self.img_path, conf_thresh=CONF_THRESHOLD_DEFAULT)
        self.worker.result_ready.connect(self.on_result)
        self.worker.error.connect(self.on_worker_error)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()

    def on_result(self, annotated_np, conf_list, percent_area, boxes_xyxy):
        self.last_annotated = annotated_np.copy()
        self.show_image(annotated_np)
        self.conf_list_widget.clear()

        if conf_list:
            for i, c in enumerate(conf_list, start=1):
                self.conf_list_widget.addItem(f"{i}. {c*100:.1f}%")
        else:
            self.conf_list_widget.addItem("No detections")

        self.percent_label.setText(f"Area terdeteksi: {percent_area:.2f} %")
        self.statusBar().showMessage("Selesai deteksi")

        # Build explanation for this specific image
        explanation = self._build_explanation(os.path.basename(self.img_path),
                                              len(conf_list), conf_list, percent_area, boxes_xyxy)
        self.explain_text.setPlainText(explanation)

    def on_worker_error(self, msg):
        QMessageBox.critical(self, "Deteksi Error", msg)
        self.statusBar().showMessage("Error saat deteksi")

    def on_worker_finished(self):
        self.progress.hide()
        self.detect_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.save_btn.setEnabled(True)

    def on_save(self):
        if self.last_annotated is None:
            QMessageBox.warning(self, "Tidak ada hasil", "Jalankan deteksi dulu sebelum menyimpan.")
            return
        options = QFileDialog.Options()
        save_path, _ = QFileDialog.getSaveFileName(self, "Simpan Hasil", "", "JPEG Files (*.jpg);;PNG Files (*.png)", options=options)
        if save_path:
            bgr = cv2.cvtColor(self.last_annotated, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, bgr)
            QMessageBox.information(self, "Tersimpan", f"Hasil tersimpan: {save_path}")

    def on_reset(self):
        self.img_label.setPixmap(QPixmap())
        self.img_label.setText("No Image")
        self.conf_list_widget.clear()
        self.percent_label.setText("Area terdeteksi: - %")
        self.explain_text.setPlainText(self._explain_default())
        self.last_annotated = None
        self.img_path = ""
        self.statusBar().showMessage("Reset done")

    # ---------------- Explanation helpers ----------------
    def _interpret_conf(self, c):
        # c is 0..1
        if c >= 0.85:
            return "Sangat yakin"
        if c >= 0.65:
            return "Yakin"
        if c >= 0.45:
            return "Cukup"
        return "Ragu (confidence rendah)"

    def _explain_default(self):
        # short default help text shown when image loaded or reset
        return ("Penjelasan per-gambar akan muncul di sini setelah kamu menekan 'Detect'.\n\n"
                "Catatan singkat tentang metrik (umum):\n"
                "- Precision: proporsi deteksi yang benar dari semua deteksi.\n"
                "- Recall: proporsi objek asli yang berhasil terdeteksi.\n"
                "- mAP: ringkasan presisi pada berbagai ambang IoU.\n"
                "- Loss: ukuran error selama training (train/val).")

    def _build_explanation(self, filename, n_detections, conf_list, percent_area, boxes_xyxy):
        lines = []
        lines.append(f"File: {filename}")
        lines.append(f"Jumlah deteksi: {n_detections}")
        lines.append(f"Persentase area yang ditandai: {percent_area:.2f}%")
        lines.append("")

        if n_detections == 0:
            lines.append("Model tidak menemukan pola vena pada gambar ini.")
            lines.append("Kemungkinan penyebab:")
            lines.append("- Kontras gambar rendah atau pencahayaan tidak merata.")
            lines.append("- Sudut pengambilan kurang sesuai atau sebagian area terpotong.")
            lines.append("- Tipe kulit / noise membuat pola vena sulit terlihat.")
            lines.append("")
            lines.append("Saran:")
            lines.append("- Coba tingkatkan kontras atau gunakan pencahayaan lebih seragam.")
            lines.append("- Ambil gambar dari sudut yang berbeda atau lebih dekat.")
            return "\n".join(lines)

        # Jika ada deteksi, jelaskan tiap deteksi
        avg_conf = (sum(conf_list) / len(conf_list)) if conf_list else 0.0
        lines.append(f"Rata-rata confidence: {avg_conf*100:.2f}%")
        lines.append("Deteksi detail:")

        h_area = None
        # For each detection, compute area percent
        if boxes_xyxy:
            # image dims from last_annotated
            h, w = self.last_annotated.shape[:2] if self.last_annotated is not None else (0, 0)
        for i, c in enumerate(conf_list):
            area_px = 0.0
            area_pct = 0.0
            if boxes_xyxy and i < len(boxes_xyxy):
                x1, y1, x2, y2 = boxes_xyxy[i]
                bw = max(0.0, float(x2) - float(x1))
                bh = max(0.0, float(y2) - float(y1))
                area_px = bw * bh
                if w > 0 and h > 0:
                    area_pct = (area_px / (w * h)) * 100.0
            lines.append(f"- Deteksi {i+1}: confidence {c*100:.1f}% ({self._interpret_conf(c)}), area ≈ {area_pct:.2f}%")

        lines.append("")
        # short contextualized metric notes
        lines.append("Interpretasi metrik (konteks gambar ini):")
        lines.append("- Precision (umum): menunjukkan seberapa 'bersih' deteksi. Confidence tinggi di gambar ini cenderung menunjukkan deteksi akurat pada gambar tersebut.")
        lines.append("- Recall (umum): menunjukkan proporsi vena yang terdeteksi dari total vena pada gambar/dataset (diukur pada level dataset).")
        lines.append("- mAP: ringkasan presisi pada berbagai ambang IoU; bukan ukuran spesifik per-gambar tapi mencerminkan performa keseluruhan.")
        lines.append("- Loss: mengukur error saat training; penurunan loss biasanya menandakan model belajar, tapi bukan metrik per-gambar.")
        lines.append("")
        lines.append("Saran teknis per-gambar:")
        lines.append("- Jika confidence rendah, coba perbaiki pencahayaan/kontras atau gunakan preprocessing (CLAHE/normalize).")
        lines.append("- Jika area deteksi kecil tapi jelas, mungkin perlu augmentasi data pada pelatihan untuk pola serupa.")
        return "\n".join(lines)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
