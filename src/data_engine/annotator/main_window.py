import os
import shutil
import tempfile
import cv2
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QSlider, QPushButton, QFileDialog,
                             QProgressDialog, QMessageBox, QLineEdit, QApplication)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap

from src.data_engine.annotator.config import MAX_CACHE_SIZE
from src.data_engine.annotator.workers import FrameCache, PrefetchWorker, APIWorker
from src.data_engine.annotator.dialogs import SettingsDialog
from src.data_engine.annotator.editor_window import ExtractionWindow

class StrikeAnnotatorMain(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ground Truth NLE - Main Scrubber")
        self.resize(1280, 720)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.temp_dir = None
        self.frame_paths: list[str] = []
        self.total_frames = 0
        self.current_frame = 0
        self.fps = 30.0
        self.video_file_path = "unknown.mp4"
        self.in_frame = None
        self.out_frame = None
        self.popup_window = None
        self.api_worker = None
        self.playback_speed = 0
        self.speed_multipliers = [1, 2, 4, 8, 16]
        self.speed_idx = 0
        self._cache = None
        self._prefetcher = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.playback_loop)
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(10, 10, 10, 10)
        
        self.video_label = QLabel("Please load an MP4 video or Drag and Drop here.")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white; font-size: 16px;")
        self.video_label.setMinimumSize(640, 360)
        self.video_label.mousePressEvent = lambda event: self.setFocus()
        layout.addWidget(self.video_label, stretch=1)
        
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.setMinimum(0); self.slider.setMaximum(100); self.slider.setEnabled(False)
        self.slider.sliderMoved.connect(self.seek_frame); self.slider.sliderPressed.connect(self.pause_playback)
        layout.addWidget(self.slider)
        
        extract_layout = QHBoxLayout()
        self.lbl_selection = QLabel("Selection: [ I ] to set In, [ O ] to set Out")
        self.lbl_selection.setStyleSheet("color: cyan; font-weight: bold; font-size: 14px;")
        self.input_api_url = QLineEdit()
        self.input_api_url.setPlaceholderText("Paste Ngrok URL here")
        self.input_api_url.setStyleSheet("padding: 5px; font-size: 12px;")
        self.input_api_url.setFixedWidth(300)
        self.input_api_url.returnPressed.connect(self.input_api_url.clearFocus)
        
        self.btn_extract = QPushButton("Extract & Send to Colab")
        self.btn_extract.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_extract.setStyleSheet("background-color: #0078D7; color: white; font-weight: bold; padding: 5px;")
        self.btn_extract.clicked.connect(self.extract_clip); self.btn_extract.setEnabled(False)
        
        extract_layout.addWidget(self.lbl_selection); extract_layout.addStretch()
        extract_layout.addWidget(QLabel("Backend URL:")); extract_layout.addWidget(self.input_api_url); extract_layout.addWidget(self.btn_extract)
        layout.addLayout(extract_layout)
        
        # --- UI ROW 1: CONTROLS ---
        row1 = QHBoxLayout()
        self.btn_load = QPushButton("Load Video"); self.btn_load.setFocusPolicy(Qt.FocusPolicy.NoFocus); self.btn_load.clicked.connect(self.load_video_dialog)
        self.btn_remove = QPushButton("Remove Video"); self.btn_remove.setFocusPolicy(Qt.FocusPolicy.NoFocus); self.btn_remove.clicked.connect(self.remove_video); self.btn_remove.setEnabled(False)
        self.btn_settings = QPushButton("⚙️ Settings"); self.btn_settings.setFocusPolicy(Qt.FocusPolicy.NoFocus); self.btn_settings.clicked.connect(self.open_settings)
        
        self.btn_help = QPushButton("❓ Shortcuts (H)")
        self.btn_help.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_help.clicked.connect(self.toggle_help)
        
        row1.addWidget(self.btn_load)
        row1.addWidget(self.btn_remove)
        row1.addWidget(self.btn_settings)
        row1.addWidget(self.btn_help)
        row1.addStretch()
        
        # --- UI ROW 2: METRICS ---
        row2 = QHBoxLayout()
        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_speed = QLabel("Speed: PAUSED (K)"); self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")
        
        row2.addStretch()
        row2.addWidget(self.lbl_speed); row2.addSpacing(20); row2.addWidget(self.lbl_frame)
        
        layout.addLayout(row1)
        layout.addLayout(row2)

        # --- FLOATING SHORTCUTS OVERLAY ---
        self.help_overlay = QLabel(
            "<h2>Main Menu Shortcuts</h2>"
            "<b>Navigation:</b><br>"
            "[J] / [K] / [L] - Rewind / Pause / Play Fast<br>"
            "[Left Arrow] / [Right Arrow] - Step 1 Frame<br><br>"
            "<b>Extraction:</b><br>"
            "[I] - Set Timeline In-Point<br>"
            "[O] - Set Timeline Out-Point<br>"
            "[E] / Enter - Send to Colab for Processing",
            self.video_label
        )
        self.help_overlay.setStyleSheet(
            "background-color: rgba(20, 20, 20, 210); color: white; "
            "padding: 15px; border-radius: 10px; font-size: 14px;"
        )
        self.help_overlay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.help_overlay.move(20, 20)
        self.help_overlay.hide()

    def toggle_help(self):
        self.help_overlay.setVisible(not self.help_overlay.isVisible())

    def open_settings(self):
        dialog = SettingsDialog(self); dialog.exec()

    def mousePressEvent(self, event):
        self.setFocus(); super().mousePressEvent(event)

    def update_selection_ui(self):
        if self.in_frame is not None and self.out_frame is not None:
            if self.in_frame < self.out_frame:
                count = self.out_frame - self.in_frame
                self.lbl_selection.setText(f"Selection: [{self.in_frame}] -> [{self.out_frame}] ({count} frames)")
                self.lbl_selection.setStyleSheet("color: #00FF00; font-weight: bold; font-size: 14px;")
                self.btn_extract.setEnabled(True)
            else:
                self.lbl_selection.setText("Selection Invalid")
                self.lbl_selection.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
                self.btn_extract.setEnabled(False)
        elif self.in_frame is not None:
            self.lbl_selection.setText(f"Selection: In [{self.in_frame}] -> Out [?]")
            self.lbl_selection.setStyleSheet("color: cyan; font-weight: bold; font-size: 14px;")
        elif self.out_frame is not None:
            self.lbl_selection.setText(f"Selection: In [?] -> Out [{self.out_frame}]")
            self.lbl_selection.setStyleSheet("color: cyan; font-weight: bold; font-size: 14px;")

    def extract_clip(self):
        api_url = self.input_api_url.text().strip()
        if not api_url: QMessageBox.warning(self, "Missing URL", "Please paste your Colab Ngrok URL into the field."); return
        if self.in_frame is not None and self.out_frame is not None and self.in_frame < self.out_frame:
            self.sliced_paths = self.frame_paths[self.in_frame : self.out_frame]
            self.pause_playback()
            self.progress_dialog = QProgressDialog("Sending frames to Colab GPU...", None, 0, 0, self)
            self.progress_dialog.setWindowTitle("Processing via AI")
            self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress_dialog.show()
            
            self.api_worker = APIWorker(api_url, self.sliced_paths)
            self.api_worker.finished.connect(self.on_api_success)
            self.api_worker.error.connect(self.on_api_error)
            self.api_worker.start()

    def on_api_success(self, tracking_data):
        self.progress_dialog.close()
        self.popup_window = ExtractionWindow(
            self.sliced_paths, tracking_data, 
            source_video_path=self.video_file_path, 
            fps=self.fps, global_start_frame=self.in_frame, 
            global_end_frame=self.out_frame, parent=self
        )
        self.popup_window.showMaximized()

    def on_api_error(self, error_msg):
        self.progress_dialog.close()
        QMessageBox.critical(self, "API Error", f"Failed to connect to Colab backend:\n\n{error_msg}")

    def load_video_dialog(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mkv)")
        if file_name: self.load_video_from_path(file_name)

    def load_video_from_path(self, file_path: str):
        self._stop_prefetcher(); self.cleanup_temp_dir()
        self.temp_dir = tempfile.mkdtemp(prefix="octane_nle_")
        self.frame_paths = []
        self.video_file_path = os.path.abspath(file_path)
        cap = cv2.VideoCapture(file_path)
        estimated_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        progress = QProgressDialog("Extracting frames to SSD for zero-latency scrubbing...", "Cancel", 0, estimated_total, self)
        progress.setWindowTitle("Caching Video"); progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(True); progress.show()
        
        extracted_count = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_filename = os.path.join(self.temp_dir, f"frame_{extracted_count:06d}.jpg")
            cv2.imwrite(frame_filename, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self.frame_paths.append(frame_filename); extracted_count += 1
            if extracted_count % 30 == 0: progress.setValue(extracted_count); QApplication.processEvents()
            if progress.wasCanceled(): break
        cap.release()
        
        self.total_frames = len(self.frame_paths); progress.setValue(estimated_total)
        if self.total_frames > 0:
            self.slider.setEnabled(True); self.slider.setMaximum(self.total_frames - 1)
            self.current_frame = 0; self.in_frame, self.out_frame = None, None
            self.update_selection_ui()
            self._cache = FrameCache(max_size=MAX_CACHE_SIZE)
            self._prefetcher = PrefetchWorker(self._cache, self.frame_paths); self._prefetcher.start()
            self.btn_remove.setEnabled(True); self.pause_playback()
            self.timer.start(int(1000 / self.fps)); self._kick_prefetcher(); self.read_and_display()
        else:
            QMessageBox.warning(self, "Error", "Failed to extract frames."); self.cleanup_temp_dir()

    def remove_video(self):
        self.pause_playback(); self.timer.stop(); self._stop_prefetcher(); self.cleanup_temp_dir()
        self.total_frames, self.current_frame = 0, 0; self.in_frame, self.out_frame = None, None
        self.slider.setEnabled(False); self.slider.setValue(0)
        self.video_label.setPixmap(QPixmap()); self.video_label.setText("Please load an MP4 video or Drag and Drop here.")
        self.lbl_frame.setText("Frame: 0 / 0"); self.update_selection_ui(); self.btn_remove.setEnabled(False)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            if event.mimeData().urls()[0].toLocalFile().lower().endswith(('.mp4', '.avi', '.mkv')):
                event.acceptProposedAction(); return
        event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            self.load_video_from_path(event.mimeData().urls()[0].toLocalFile())

    def playback_loop(self):
        if self.playback_speed == 0: return
        target_frame = self.current_frame + self.playback_speed
        if target_frame >= self.total_frames: target_frame = self.total_frames - 1; self.pause_playback()
        elif target_frame < 0: target_frame = 0; self.pause_playback()
        self.current_frame = target_frame
        self.slider.blockSignals(True); self.slider.setValue(self.current_frame); self.slider.blockSignals(False)
        self.read_and_display()

    def read_and_display(self):
        if not self.frame_paths or self.current_frame >= self.total_frames: return
        pixmap = self._cache.get(self.current_frame)
        if pixmap is None:
            pixmap = QPixmap(self.frame_paths[self.current_frame])
            if not pixmap.isNull(): self._cache.put(self.current_frame, pixmap)
        if pixmap and not pixmap.isNull():
            scaled = pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.video_label.setPixmap(scaled)
        self.lbl_frame.setText(f"Frame: {self.current_frame} / {self.total_frames - 1}")

    def seek_frame(self, position):
        self.current_frame = position; self._kick_prefetcher(); self.read_and_display()

    def pause_playback(self):
        self.playback_speed = 0; self.speed_idx = 0
        self.lbl_speed.setText("Speed: PAUSED (K)"); self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")

    def keyPressEvent(self, event):
        if not self.frame_paths: return
        
        if event.key() == Qt.Key.Key_H: self.toggle_help(); return
        if event.key() == Qt.Key.Key_E: self.extract_clip(); return
        
        if event.key() == Qt.Key.Key_K: self.pause_playback()
        elif event.key() == Qt.Key.Key_L:
            if self.playback_speed <= 0: self.speed_idx, self.playback_speed = 0, self.speed_multipliers[0]
            else:
                self.speed_idx = min(self.speed_idx + 1, len(self.speed_multipliers) - 1)
                self.playback_speed = self.speed_multipliers[self.speed_idx]
            self.lbl_speed.setText(f"Speed: +{self.playback_speed}x (L)"); self.lbl_speed.setStyleSheet("color: green; font-weight: bold;")
            self._kick_prefetcher()
        elif event.key() == Qt.Key.Key_J:
            if self.playback_speed >= 0: self.speed_idx, self.playback_speed = 0, -self.speed_multipliers[0]
            else:
                self.speed_idx = min(self.speed_idx + 1, len(self.speed_multipliers) - 1)
                self.playback_speed = -self.speed_multipliers[self.speed_idx]
            self.lbl_speed.setText(f"Speed: {self.playback_speed}x (J)"); self.lbl_speed.setStyleSheet("color: orange; font-weight: bold;")
            self._kick_prefetcher()
        elif event.key() == Qt.Key.Key_Right:
            self.pause_playback()
            if self.current_frame < self.total_frames - 1:
                self.current_frame += 1; self.slider.setValue(self.current_frame); self._kick_prefetcher(); self.read_and_display()
        elif event.key() == Qt.Key.Key_Left:
            self.pause_playback()
            if self.current_frame > 0:
                self.current_frame -= 1; self.slider.setValue(self.current_frame); self._kick_prefetcher(); self.read_and_display()
        elif event.key() == Qt.Key.Key_I: self.in_frame = self.current_frame; self.update_selection_ui()
        elif event.key() == Qt.Key.Key_O: self.out_frame = self.current_frame; self.update_selection_ui()

    def _kick_prefetcher(self):
        if self._prefetcher is None: return
        direction = -1 if self.playback_speed < 0 else 1
        self._prefetcher.restart(self.current_frame, direction)

    def _stop_prefetcher(self):
        if self._prefetcher is not None: self._prefetcher.stop(); self._prefetcher.join(timeout=1.0); self._prefetcher = None
        if self._cache is not None: self._cache.clear(); self._cache = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.frame_paths: self.read_and_display()

    def cleanup_temp_dir(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            try: shutil.rmtree(self.temp_dir)
            except: pass
            self.temp_dir, self.frame_paths = None, []

    def closeEvent(self, event):
        self._stop_prefetcher(); self.cleanup_temp_dir(); super().closeEvent(event)