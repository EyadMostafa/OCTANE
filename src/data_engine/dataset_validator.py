import sys
import os
import glob
import json
import cv2
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QSlider, QPushButton, QFileDialog,
                             QComboBox, QMessageBox, QProgressDialog)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QBrush

# COCO 17 Keypoint Connections
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),                            # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),                   # Torso & Arms
    (5, 11), (6, 12), (11, 12),                                # Hips
    (11, 13), (13, 15), (12, 14), (14, 16)                     # Legs
]

FIGHTER_COLORS = [
    QColor(0, 255, 255),   # Fighter 0: Cyan
    QColor(255, 0, 255),   # Fighter 1: Magenta
    QColor(255, 255, 0),   # Fighter 2: Yellow
]
OFFICIAL_COLOR = QColor(255, 50, 50)

class QAValidatorMain(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OCTANE Pipeline QA Validator")
        self.resize(1280, 720)

        self.current_mode = None  # 'YOLO' or 'TEMPORAL'
        self.frames_data = []     # List of dicts: {'img': QPixmap, 'bboxes': [...], 'skeletons': [...], 'officials': [...]}
        self.video_dir = None     # Directory containing source videos
        
        # Validation Meta State
        self.taxonomy_info = {}
        self.peak_frame = None
        self.reaction_frame = None
        self.target_fighter_id = 0
        
        self.total_frames = 0
        self.current_frame = 0
        
        self.playback_speed = 0
        self.speed_multipliers = [1, 2, 4, 8]
        self.speed_idx = 0
        
        self.fps = 30.0
        self.timer = QTimer()
        self.timer.timeout.connect(self.playback_loop)

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(10, 10, 10, 10)

        # --- TOP CONTROL BAR ---
        top_bar = QHBoxLayout()
        
        self.btn_load_yolo = QPushButton("🔍 Load YOLO Directory")
        self.btn_load_yolo.setStyleSheet("background-color: #D9534F; color: white; font-weight: bold; padding: 8px;")
        self.btn_load_yolo.clicked.connect(self.load_yolo_directory)
        self.btn_load_yolo.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.btn_load_temporal = QPushButton("📈 Load Temporal JSON")
        self.btn_load_temporal.setStyleSheet("background-color: #5CB85C; color: white; font-weight: bold; padding: 8px;")
        self.btn_load_temporal.clicked.connect(self.load_temporal_json)
        self.btn_load_temporal.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        
        self.btn_set_vid_dir = QPushButton("🎬 Set Parent Video Dir")
        self.btn_set_vid_dir.setStyleSheet("background-color: #337AB7; color: white; font-weight: bold; padding: 8px;")
        self.btn_set_vid_dir.clicked.connect(self.set_video_directory)
        self.btn_set_vid_dir.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        
        self.lbl_vid_dir = QLabel("Video Dir: Not Set")
        self.lbl_vid_dir.setStyleSheet("color: #AAA;")
        
        self.cb_sequences = QComboBox()
        self.cb_sequences.setMinimumWidth(250)
        self.cb_sequences.currentIndexChanged.connect(self.on_sequence_selected)
        self.cb_sequences.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        
        top_bar.addWidget(self.btn_load_yolo)
        top_bar.addWidget(self.btn_load_temporal)
        top_bar.addWidget(self.btn_set_vid_dir)
        top_bar.addWidget(self.lbl_vid_dir)
        top_bar.addWidget(QLabel("  Active Sequence:"))
        top_bar.addWidget(self.cb_sequences)
        top_bar.addStretch()
        
        layout.addLayout(top_bar)

        # --- VIDEO VIEWER ---
        self.video_label = QLabel("Load a dataset to begin QA Validation.")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: #555; font-size: 24px;")
        layout.addWidget(self.video_label, stretch=1)

        # --- SCRUBBER BAR ---
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.setEnabled(False)
        self.slider.sliderMoved.connect(self.seek_frame)
        self.slider.sliderPressed.connect(self.pause_playback)
        layout.addWidget(self.slider)

        # --- INFO BAR ---
        info_layout = QHBoxLayout()
        self.lbl_metadata = QLabel("Metadata: None")
        self.lbl_metadata.setStyleSheet("color: #00FF00; font-family: monospace;")
        
        self.lbl_controls = QLabel("QA Controls: [J] Rev | [K] Pause | [L] Fwd | [Arrows] Step")
        self.lbl_controls.setStyleSheet("color: gray;")
        
        self.lbl_speed = QLabel("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")
        
        self.lbl_frame = QLabel("Frame: 0 / 0")

        info_layout.addWidget(self.lbl_metadata)
        info_layout.addStretch()
        info_layout.addWidget(self.lbl_controls)
        info_layout.addSpacing(20)
        info_layout.addWidget(self.lbl_speed)
        info_layout.addSpacing(20)
        info_layout.addWidget(self.lbl_frame)
        layout.addLayout(info_layout)

    def set_video_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Directory Containing Source MP4s")
        if dir_path:
            self.video_dir = dir_path
            self.lbl_vid_dir.setText(f"Video Dir: {os.path.basename(dir_path)}")

    # ========================================================
    # MODE 1: YOLO DATASET QA
    # ========================================================
    def load_yolo_directory(self):
        img_dir = QFileDialog.getExistingDirectory(self, "Select YOLO 'images' folder")
        if not img_dir: return
        
        lbl_dir = os.path.join(os.path.dirname(img_dir), "labels")
        if not os.path.exists(lbl_dir):
            QMessageBox.warning(self, "Folder Error", f"Could not find matching 'labels' folder at:\n{lbl_dir}")
            return

        self.pause_playback()
        self.yolo_img_dir = img_dir
        self.yolo_lbl_dir = lbl_dir
        self.current_mode = 'YOLO'
        self.taxonomy_info = {}
        
        # Group files by sequence prefix (e.g. sequence_name_f0000.jpg -> sequence_name)
        img_files = glob.glob(os.path.join(img_dir, "*.jpg"))
        sequences = {}
        for f in img_files:
            basename = os.path.basename(f)
            idx = basename.rfind("_f")
            if idx != -1:
                seq_name = basename[:idx]
                if seq_name not in sequences:
                    sequences[seq_name] = []
                sequences[seq_name].append(basename)
                
        if not sequences:
            QMessageBox.warning(self, "No Data", "No YOLO frames matching the *_fXXXX.jpg pattern were found.")
            return
            
        self.yolo_sequences = sequences
        
        self.cb_sequences.blockSignals(True)
        self.cb_sequences.clear()
        self.cb_sequences.addItems(sorted(list(sequences.keys())))
        self.cb_sequences.blockSignals(False)
        
        self.load_yolo_sequence(self.cb_sequences.currentText())

    def load_yolo_sequence(self, seq_name):
        filenames = sorted(self.yolo_sequences[seq_name])
        self.frames_data = []
        
        progress = QProgressDialog(f"Loading {seq_name}...", "Cancel", 0, len(filenames), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        
        for i, fname in enumerate(filenames):
            if progress.wasCanceled(): break
            
            img_path = os.path.join(self.yolo_img_dir, fname)
            lbl_path = os.path.join(self.yolo_lbl_dir, fname.replace('.jpg', '.txt'))
            
            pixmap = QPixmap(img_path)
            w, h = pixmap.width(), pixmap.height()
            
            bboxes = []
            skeletons = []
            officials = []
            
            # Math Verification: Un-normalize YOLO values
            if os.path.exists(lbl_path):
                with open(lbl_path, 'r') as f:
                    for line in f:
                        parts = list(map(float, line.strip().split()))
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            x_c, y_c = parts[1] * w, parts[2] * h
                            box_w, box_h = parts[3] * w, parts[4] * h
                            x1, y1 = x_c - box_w/2, y_c - box_h/2
                            
                            if cls_id == 0: # Fighter
                                bboxes.append([x1, y1, box_w, box_h])
                                if len(parts) >= 56: # 5 + (17 * 3)
                                    kpts = []
                                    kpt_data = parts[5:]
                                    for k in range(17):
                                        kx = kpt_data[k*3] * w
                                        ky = kpt_data[k*3+1] * h
                                        vis = int(kpt_data[k*3+2])
                                        kpts.append((kx, ky, vis))
                                    skeletons.append(kpts)
                            elif cls_id == 1: # Official
                                officials.append([x1, y1, box_w, box_h])

            self.frames_data.append({
                'img': pixmap,
                'bboxes': bboxes,
                'skeletons': skeletons,
                'officials': officials
            })
            progress.setValue(i)
            
        progress.setValue(len(filenames))
        self.setup_playback()
        self.lbl_metadata.setText(f"MODE: YOLO QA | Sequence: {seq_name}")


    # ========================================================
    # MODE 2: TEMPORAL JSON QA
    # ========================================================
    def load_temporal_json(self):
        json_path, _ = QFileDialog.getOpenFileName(self, "Open Temporal JSON", "", "JSON Files (*.json)")
        if not json_path: return
        
        self.pause_playback()
        self.current_mode = 'TEMPORAL'
        
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "JSON Error", f"Failed to load JSON: {e}")
            return
            
        seq_id = data.get("sequence_id", "Unknown")
        meta = data.get("metadata", {})
        tax = data.get("taxonomy", {})
        seq_data = data.get("sequence_data", [])
        
        # Extract Taxonomy Validation Info
        self.peak_frame = tax.get("peak_frame_idx")
        self.reaction_frame = tax.get("reaction_frame_idx")
        self.target_fighter_id = meta.get("target_fighter_id", 0)
        self.taxonomy_info = {
            "Initiator ID": tax.get("initiator_id"),
            "Simultaneous": tax.get("is_simultaneous"),
            "Action": tax.get("offense_action"),
            "Limb": tax.get("offense_limb"),
            "Target": tax.get("offense_target"),
            "Reaction": tax.get("defense_reaction"),
            "Outcome": tax.get("exchange_outcome")
        }
        
        src_video = meta.get("source_video", "")
        start_f = meta.get("start_frame_global", 0)
        resolution = meta.get("resolution") or [1920, 1080]
        
        self.frames_data = []
        
        cap = None
        has_video = False
        if src_video:
            # 1. Try checking the predefined parent video directory first
            if self.video_dir:
                potential_path = os.path.join(self.video_dir, os.path.basename(src_video))
                if os.path.exists(potential_path):
                    cap = cv2.VideoCapture(potential_path)
                    has_video = True
            
            # 2. If not found, try direct path or ask user
            if not has_video:
                if os.path.exists(src_video):
                    cap = cv2.VideoCapture(src_video)
                    has_video = True
                else:
                    reply = QMessageBox.question(self, "Video Not Found", 
                                                 f"Source video '{src_video}' not found in selected directory.\nWould you like to locate it to view the background?",
                                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                    if reply == QMessageBox.StandardButton.Yes:
                        vid_path, _ = QFileDialog.getOpenFileName(self, f"Locate {os.path.basename(src_video)}", "", "Video Files (*.mp4 *.avi *.mkv)")
                        if vid_path:
                            cap = cv2.VideoCapture(vid_path)
                            has_video = True

        if has_video and cap is not None:
            # FIX: Sequential read to guarantee exact frame mapping instead of buggy cap.set()
            print(f"Seeking sequentially to frame {start_f}...")
            current_f = 0
            while current_f < start_f:
                ret = cap.grab() # grab() is faster than read() if we don't need the image
                if not ret:
                    print(f"Warning: Reached end of video before frame {start_f}")
                    break
                current_f += 1
            
        progress = QProgressDialog(f"Rendering Temporal Sequence...", "Cancel", 0, len(seq_data), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        
        for i, frame in enumerate(seq_data):
            if progress.wasCanceled(): break
            
            pixmap = None
            if has_video and cap is not None:
                ret, bgr = cap.read()
                if ret:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    img_q = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
                    pixmap = QPixmap.fromImage(img_q)
            
            # Fallback to black background if no video
            if pixmap is None:
                pixmap = QPixmap(resolution[0], resolution[1])
                pixmap.fill(Qt.GlobalColor.black)
                
            kpts = []
            for kp in frame.get("keypoints", []):
                if len(kp) >= 3:
                    x, y, conf = kp
                    # Convert float conf to discrete visibility state for QA
                    vis = 2 if conf > 0.0 else 0
                    kpts.append((x, y, vis))
                else:
                    kpts.append((0, 0, 0))
            
            self.frames_data.append({
                'img': pixmap,
                'bboxes': [], 
                'skeletons': [kpts],
                'officials': []
            })
            progress.setValue(i)
            
        if cap: cap.release()
        progress.setValue(len(seq_data))
        
        self.cb_sequences.blockSignals(True)
        self.cb_sequences.clear()
        self.cb_sequences.addItem(seq_id)
        self.cb_sequences.blockSignals(False)
        
        self.setup_playback()
        
        p_frame_str = self.peak_frame if self.peak_frame is not None else "None"
        self.lbl_metadata.setText(f"MODE: TEMPORAL QA | Target F{self.target_fighter_id} | Peak Frame: {p_frame_str}")


    # ========================================================
    # PLAYBACK ENGINE
    # ========================================================
    def on_sequence_selected(self, index):
        if self.current_mode == 'YOLO' and index >= 0:
            seq_name = self.cb_sequences.itemText(index)
            self.load_yolo_sequence(seq_name)

    def setup_playback(self):
        self.total_frames = len(self.frames_data)
        if self.total_frames > 0:
            self.slider.setEnabled(True)
            self.slider.setMaximum(self.total_frames - 1)
            self.current_frame = 0
            self.pause_playback()
            self.timer.start(int(1000 / self.fps))
            self.read_and_display()

    def playback_loop(self):
        if self.playback_speed == 0: return
        target = self.current_frame + self.playback_speed
        
        if target >= self.total_frames:
            target = self.total_frames - 1
            self.pause_playback()
        elif target < 0:
            target = 0
            self.pause_playback()
            
        self.current_frame = target
        self.slider.blockSignals(True)
        self.slider.setValue(self.current_frame)
        self.slider.blockSignals(False)
        self.read_and_display()

    def read_and_display(self):
        if not self.frames_data or self.current_frame >= self.total_frames: return
        
        frame_obj = self.frames_data[self.current_frame]
        base_pixmap = frame_obj['img']
        
        drawable = base_pixmap.copy()
        painter = QPainter(drawable)
        
        # 1. Draw Officials (Red BBoxes)
        painter.setPen(QPen(OFFICIAL_COLOR, 3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for box in frame_obj.get('officials', []):
            x, y, w, h = box
            painter.drawRect(int(x), int(y), int(w), int(h))
            
        # 2. Draw Fighters BBoxes
        for i, box in enumerate(frame_obj['bboxes']):
            color = FIGHTER_COLORS[i % len(FIGHTER_COLORS)]
            painter.setPen(QPen(color, 3))
            x, y, w, h = box
            painter.drawRect(int(x), int(y), int(w), int(h))
            
        # 3. Draw Skeletons with perfect visibility logic
        for i, kpts in enumerate(frame_obj['skeletons']):
            color = FIGHTER_COLORS[i % len(FIGHTER_COLORS)]
            
            # If in temporal mode, force the color to match the target_fighter_id
            if self.current_mode == 'TEMPORAL':
                color = FIGHTER_COLORS[self.target_fighter_id % len(FIGHTER_COLORS)]
                
            painter.setPen(QPen(color, 4))
            # Draw Connections
            for connection in SKELETON_CONNECTIONS:
                pt1_idx, pt2_idx = connection
                if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                    pt1, pt2 = kpts[pt1_idx], kpts[pt2_idx]
                    if len(pt1) >= 3 and len(pt2) >= 3:
                        if pt1[2] > 0 and pt2[2] > 0: # Only draw bone if both points are not hidden
                            painter.drawLine(int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]))
            
            # Draw Points
            kpt_thick = 6
            for pt in kpts:
                if len(pt) >= 3:
                    x, y, vis = pt
                    r = kpt_thick
                    painter.setPen(QPen(color, r))
                    if vis == 2:   # Solid: visible
                        painter.setBrush(color)
                        painter.drawEllipse(int(x) - r, int(y) - r, r*2, r*2)
                    elif vis == 1: # Hollow: occluded
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawEllipse(int(x) - r, int(y) - r, r*2, r*2)
                    elif vis == 0: # Red X: off-screen/hidden
                        painter.setPen(QPen(QColor(255, 0, 0), int(r/1.5)))
                        painter.drawLine(int(x) - r, int(y) - r, int(x) + r, int(y) + r)
                        painter.drawLine(int(x) + r, int(y) - r, int(x) - r, int(y) + r)
                        
        # 4. Draw Temporal UI Annotations (If viewing a JSON)
        img_w, img_h = drawable.width(), drawable.height()
        if self.current_mode == 'TEMPORAL':
            # Temporal Frame Anchors
            border_thick = 16
            if self.current_frame == self.peak_frame:
                color = FIGHTER_COLORS[self.target_fighter_id % len(FIGHTER_COLORS)]
                painter.setPen(QPen(color, border_thick))
                if self.target_fighter_id == 0:
                    painter.drawLine(border_thick//2, 0, border_thick//2, img_h)
                else:
                    painter.drawLine(img_w - border_thick//2, 0, img_w - border_thick//2, img_h)
                    
            if self.current_frame == self.reaction_frame:
                painter.setPen(QPen(QColor(255, 255, 0), border_thick))
                painter.drawLine(0, img_h - border_thick//2, img_w, img_h - border_thick//2)
                
            # Broadcast HUD for JSON Metadata
            if self.taxonomy_info:
                hud_x = img_w - 400
                hud_y = 20
                painter.setBrush(QBrush(QColor(0, 0, 0, 200)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(hud_x, hud_y, 380, 240, 10, 10)
                
                painter.setPen(QPen(QColor(255, 255, 255)))
                painter.setFont(QFont("Arial", 14, QFont.Weight.Bold))
                painter.drawText(hud_x + 15, hud_y + 30, "DATASET VALIDATION HUD")
                
                painter.setFont(QFont("Arial", 12))
                y_offset = hud_y + 60
                for k, v in self.taxonomy_info.items():
                    # Highlight issues if N/A is found
                    if str(v) == "None":
                        painter.setPen(QPen(QColor(255, 100, 100)))
                    elif k == "Outcome" and v == "Clean":
                        painter.setPen(QPen(QColor(0, 255, 0)))
                    else:
                        painter.setPen(QPen(QColor(220, 220, 220)))
                        
                    painter.drawText(hud_x + 15, y_offset, f"{k}: {v}")
                    y_offset += 25

        # Print basic frame text on top left
        painter.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        painter.setPen(QColor(255, 255, 0))
        painter.drawText(20, 40, f"Frame {self.current_frame}")

        painter.end()
        
        scaled = drawable.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(scaled)
        self.lbl_frame.setText(f"Frame: {self.current_frame} / {self.total_frames - 1}")

    def seek_frame(self, position):
        self.current_frame = position
        self.read_and_display()

    def pause_playback(self):
        self.playback_speed = 0
        self.speed_idx = 0
        self.lbl_speed.setText("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")

    def keyPressEvent(self, event):
        if not self.frames_data: return
        if event.key() == Qt.Key.Key_K: self.pause_playback()
        elif event.key() == Qt.Key.Key_L:
            if self.playback_speed <= 0: self.speed_idx, self.playback_speed = 0, self.speed_multipliers[0]
            else:
                self.speed_idx = min(self.speed_idx + 1, len(self.speed_multipliers) - 1)
                self.playback_speed = self.speed_multipliers[self.speed_idx]
            self.lbl_speed.setText(f"Speed: +{self.playback_speed}x (L)"); self.lbl_speed.setStyleSheet("color: green; font-weight: bold;")
        elif event.key() == Qt.Key.Key_J:
            if self.playback_speed >= 0: self.speed_idx, self.playback_speed = 0, -self.speed_multipliers[0]
            else:
                self.speed_idx = min(self.speed_idx + 1, len(self.speed_multipliers) - 1)
                self.playback_speed = -self.speed_multipliers[self.speed_idx]
            self.lbl_speed.setText(f"Speed: {self.playback_speed}x (J)"); self.lbl_speed.setStyleSheet("color: orange; font-weight: bold;")
        elif event.key() == Qt.Key.Key_Right:
            self.pause_playback()
            if self.current_frame < self.total_frames - 1:
                self.current_frame += 1
                self.slider.setValue(self.current_frame)
                self.read_and_display()
        elif event.key() == Qt.Key.Key_Left:
            self.pause_playback()
            if self.current_frame > 0:
                self.current_frame -= 1
                self.slider.setValue(self.current_frame)
                self.read_and_display()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.frames_data: self.read_and_display()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(palette.ColorRole.Window, Qt.GlobalColor.black)
    palette.setColor(palette.ColorRole.WindowText, Qt.GlobalColor.white)
    app.setPalette(palette)

    window = QAValidatorMain()
    window.show()
    sys.exit(app.exec())