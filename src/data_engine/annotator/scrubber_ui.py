import sys
import os
import shutil
import tempfile
import threading
import requests
import cv2
import json
import numpy as np
import math
import copy
import re
import uuid
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QSlider, QPushButton, QFileDialog,
                             QProgressDialog, QMessageBox, QLineEdit, QDialog, 
                             QFormLayout, QComboBox, QCheckBox, QSpinBox)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QEvent
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor

# Import our strict Pydantic data contract
try:
    from src.schemas.temporal_schema import TemporalSequence, FramePose, ClipMetadata, ActionTaxonomy
except ImportError:
    print("WARNING: temporal_schema.py not found in the same directory. Temporal JSON export will fail.")

PREFETCH_LOOKAHEAD = 60
MAX_CACHE_SIZE = 180

# Visual Constants
FIGHTER_COLORS = [
    QColor(0, 255, 255),   # Fighter 0: Cyan
    QColor(255, 0, 255),   # Fighter 1: Magenta
    QColor(255, 255, 0),   # Fighter 2: Yellow
    QColor(0, 255, 0),     # Fighter 3: Green
]

SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),                            # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),                   # Torso & Arms
    (5, 11), (6, 12), (11, 12),                                # Hips
    (11, 13), (13, 15), (12, 14), (14, 16)                     # Legs
]

# --- CONFIGURATION MANAGER ---
CONFIG_FILE = "nle_config.json"
DEFAULT_CONFIG = {
    "super_classes": "Strike, Grapple, Clinch, Movement",
    "specific_classes": "Jab, Cross, Lead Hook, Calf Kick, Double Leg, Sprawl",
    "yolo_export_dir": "./exports/yolo_dataset",
    "temporal_export_dir": "./exports/temporal_dataset",
    "skeleton_thickness": 6,
    "bbox_thickness": 2,
    "auto_close_on_export": True
}

def load_config():
    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
            
            # Migrate old stgcn configuration to temporal configuration seamlessly
            if "stgcn_export_dir" in config and "temporal_export_dir" not in config:
                config["temporal_export_dir"] = config.pop("stgcn_export_dir")
                
            # Merge missing keys
            for k, v in DEFAULT_CONFIG.items():
                if k not in config: config[k] = v
            return config
    except:
        return DEFAULT_CONFIG.copy()

def save_config(config):
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=4)


# --- SETTINGS DIALOG ---
class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("NLE Configuration")
        self.resize(500, 300)
        self.config = load_config()
        self.init_ui()

    def init_ui(self):
        layout = QFormLayout(self)
        
        self.inp_super = QLineEdit(self.config["super_classes"])
        self.inp_specific = QLineEdit(self.config["specific_classes"])
        
        self.inp_yolo = QLineEdit(self.config["yolo_export_dir"])
        self.btn_yolo = QPushButton("Browse")
        self.btn_yolo.clicked.connect(lambda: self.browse_dir(self.inp_yolo))
        hb_yolo = QHBoxLayout()
        hb_yolo.addWidget(self.inp_yolo); hb_yolo.addWidget(self.btn_yolo)
        
        self.inp_temporal = QLineEdit(self.config["temporal_export_dir"])
        self.btn_temporal = QPushButton("Browse")
        self.btn_temporal.clicked.connect(lambda: self.browse_dir(self.inp_temporal))
        hb_temporal = QHBoxLayout()
        hb_temporal.addWidget(self.inp_temporal); hb_temporal.addWidget(self.btn_temporal)
        
        self.spin_kpt = QSpinBox()
        self.spin_kpt.setRange(1, 20)
        self.spin_kpt.setValue(self.config["skeleton_thickness"])
        
        self.spin_bbox = QSpinBox()
        self.spin_bbox.setRange(1, 10)
        self.spin_bbox.setValue(self.config["bbox_thickness"])
        
        self.chk_autoclose = QCheckBox("Auto-close editor on Export")
        self.chk_autoclose.setChecked(self.config["auto_close_on_export"])
        
        layout.addRow("Super Classes (CSV):", self.inp_super)
        layout.addRow("Specific Classes (CSV):", self.inp_specific)
        layout.addRow("YOLO Export Dir:", hb_yolo)
        layout.addRow("Temporal Export Dir:", hb_temporal)
        layout.addRow("Keypoint Thickness:", self.spin_kpt)
        layout.addRow("BBox Thickness:", self.spin_bbox)
        layout.addRow("", self.chk_autoclose)
        
        btn_save = QPushButton("Save Settings")
        btn_save.clicked.connect(self.save_and_close)
        layout.addRow(btn_save)

    def browse_dir(self, line_edit):
        d = QFileDialog.getExistingDirectory(self, "Select Directory", line_edit.text())
        if d: line_edit.setText(d)
            
    def save_and_close(self):
        self.config["super_classes"] = self.inp_super.text()
        self.config["specific_classes"] = self.inp_specific.text()
        self.config["yolo_export_dir"] = self.inp_yolo.text()
        self.config["temporal_export_dir"] = self.inp_temporal.text()
        self.config["skeleton_thickness"] = self.spin_kpt.value()
        self.config["bbox_thickness"] = self.spin_bbox.value()
        self.config["auto_close_on_export"] = self.chk_autoclose.isChecked()
        save_config(self.config)
        self.accept()


# --- EXPORT DIALOG (UNIFIED) ---
class ExportDialog(QDialog):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Unified Batch Export")
        self.resize(400, 300)
        self.config = config
        
        layout = QVBoxLayout(self)
        form_layout = QFormLayout()
        
        super_classes = ["Skip/Do Not Export"] + [x.strip() for x in self.config["super_classes"].split(",") if x.strip()]
        specific_classes = [x.strip() for x in self.config["specific_classes"].split(",") if x.strip()]
        
        # Fighter 0 Settings
        self.cb_f0_super = QComboBox()
        self.cb_f0_super.addItems(super_classes)
        self.cb_f0_specific = QComboBox()
        self.cb_f0_specific.addItems(specific_classes)
        
        # Fighter 1 Settings
        self.cb_f1_super = QComboBox()
        self.cb_f1_super.addItems(super_classes)
        self.cb_f1_specific = QComboBox()
        self.cb_f1_specific.addItems(specific_classes)
        
        # YOLO Checkbox
        self.chk_yolo = QCheckBox("Export Raw YOLO Dataset Frames (Both Fighters)")
        self.chk_yolo.setChecked(True)
        
        form_layout.addRow(QLabel("<b>Fighter 0 (Cyan) Temporal Data</b>"))
        form_layout.addRow("Super Class:", self.cb_f0_super)
        form_layout.addRow("Specific Class:", self.cb_f0_specific)
        
        form_layout.addRow(QLabel(" ")) # Visual Spacer
        
        form_layout.addRow(QLabel("<b>Fighter 1 (Magenta) Temporal Data</b>"))
        form_layout.addRow("Super Class:", self.cb_f1_super)
        form_layout.addRow("Specific Class:", self.cb_f1_specific)
        
        layout.addLayout(form_layout)
        layout.addSpacing(15)
        layout.addWidget(self.chk_yolo)
        layout.addSpacing(15)
        
        btn_export = QPushButton("🚀 Run Batch Export")
        btn_export.setStyleSheet("background-color: green; color: white; font-weight: bold; padding: 8px;")
        btn_export.clicked.connect(self.accept)
        layout.addWidget(btn_export)
        
        self.results = {}
        
    def accept(self):
        self.results = {
            "f0": {
                "export": self.cb_f0_super.currentText() != "Skip/Do Not Export",
                "super": self.cb_f0_super.currentText(),
                "specific": self.cb_f0_specific.currentText()
            },
            "f1": {
                "export": self.cb_f1_super.currentText() != "Skip/Do Not Export",
                "super": self.cb_f1_super.currentText(),
                "specific": self.cb_f1_specific.currentText()
            },
            "yolo": self.chk_yolo.isChecked()
        }
        super().accept()


# --- CORE COMPONENTS ---
class FrameCache:
    def __init__(self, max_size: int = MAX_CACHE_SIZE):
        self._cache: dict[int, QPixmap] = {}
        self._lock = threading.Lock()
        self._max_size = max_size

    def get(self, idx: int) -> QPixmap | None:
        with self._lock: return self._cache.get(idx)

    def put(self, idx: int, pixmap: QPixmap) -> None:
        with self._lock:
            self._cache[idx] = pixmap
            if len(self._cache) > self._max_size:
                farthest = max(self._cache.keys(), key=lambda k: abs(k - idx))
                del self._cache[farthest]

    def clear(self) -> None:
        with self._lock: self._cache.clear()

    def __contains__(self, idx: int) -> bool:
        with self._lock: return idx in self._cache


class PrefetchWorker(threading.Thread):
    def __init__(self, cache: FrameCache, frame_paths: list[str]):
        super().__init__(daemon=True)
        self._cache = cache
        self._frame_paths = frame_paths
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._start_idx: int = 0
        self._direction: int = 1
        self._stop_flag: bool = False
        self._pending_restart: bool = False

    def restart(self, start_idx: int, direction: int) -> None:
        with self._condition:
            self._start_idx = start_idx
            self._direction = direction
            self._pending_restart = True
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stop_flag = True
            self._condition.notify_all()

    def run(self) -> None:
        while True:
            with self._condition:
                while not self._pending_restart and not self._stop_flag:
                    self._condition.wait()
                if self._stop_flag: return
                start = self._start_idx
                direction = self._direction
                self._pending_restart = False

            total = len(self._frame_paths)
            for offset in range(PREFETCH_LOOKAHEAD):
                with self._condition:
                    if self._pending_restart or self._stop_flag: break
                idx = start + offset * direction
                if idx < 0 or idx >= total: break
                if idx not in self._cache:
                    pixmap = QPixmap(self._frame_paths[idx])
                    if not pixmap.isNull(): self._cache.put(idx, pixmap)


class APIWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, api_url: str, frame_paths: list[str]):
        super().__init__()
        self.api_url = api_url.rstrip('/')
        self.frame_paths = frame_paths

    def run(self):
        file_objs = []
        try:
            files_to_send = []
            for i, path in enumerate(self.frame_paths):
                f = open(path, 'rb')
                file_objs.append(f)
                files_to_send.append(('files', (f'frame_{i}.jpg', f, 'image/jpeg')))
            
            response = requests.post(f"{self.api_url}/process_clip", files=files_to_send)
            response.raise_for_status()
            self.finished.emit(response.json())
        except Exception as e:
            self.error.emit(str(e))
        finally:
            for f in file_objs: f.close()


class ExtractionWindow(QMainWindow):
    def __init__(self, frame_paths, tracking_data, source_video_path="unknown.mp4", fps=30.0, global_start_frame=0, global_end_frame=0, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Annotation Pop-Up - [{len(frame_paths)} frames]")
        self.resize(1000, 700)
        
        self.config = load_config()
        self.frame_paths = frame_paths
        self.tracking_data = tracking_data.get("frames", [])
        self.total_frames = len(self.frame_paths)
        self.current_frame = 0
        
        self.source_video_path = source_video_path
        self.fps = fps
        self.global_start_frame = global_start_frame
        self.global_end_frame = global_end_frame

        # Memory for Smart Interpolation
        self.edited_frames = {}

        # Undo/Redo State Engine
        self.history = []
        self.redo_stack = []

        # Tracking active interaction
        self.dragging_node = None
        self.selected_node = None
        self.drag_offset = (0, 0)

        self.playback_speed = 0
        self.speed_multipliers = [1, 2, 4, 8, 16]
        self.speed_idx = 0

        self._cache = FrameCache(max_size=MAX_CACHE_SIZE)
        self._prefetcher = PrefetchWorker(self._cache, self.frame_paths)
        self._prefetcher.start()

        self.timer = QTimer()
        self.timer.timeout.connect(self.playback_loop)

        self.init_ui()
        
        self.pause_playback()
        self.timer.start(int(1000 / self.fps))
        self._kick_prefetcher()
        self.read_and_display()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #1e1e1e;")
        self.video_label.setMouseTracking(True)
        self.video_label.installEventFilter(self)
        layout.addWidget(self.video_label, stretch=1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.setMinimum(0)
        self.slider.setMaximum(self.total_frames - 1)
        self.slider.sliderMoved.connect(self.seek_frame)
        self.slider.sliderPressed.connect(self.pause_playback)
        layout.addWidget(self.slider)

        info_layout = QHBoxLayout()
        self.lbl_frame = QLabel(f"Frame: 0 / {self.total_frames - 1}")
        self.lbl_speed = QLabel("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")
        
        controls_lbl = QLabel("Tools: [S/X] Swap | [Shift+S/X] Prop. Swap | [Del] Wipe | [F] Fill | [M] Tween | [E] Export")
        controls_lbl.setStyleSheet("color: yellow; font-weight: bold;")
        
        self.btn_export = QPushButton("🚀 Export Data (E)")
        self.btn_export.setFocusPolicy(Qt.FocusPolicy.NoFocus) 
        self.btn_export.setStyleSheet("background-color: green; color: white; font-weight: bold;")
        self.btn_export.clicked.connect(self.run_export)

        info_layout.addWidget(controls_lbl)
        info_layout.addStretch()
        info_layout.addWidget(self.btn_export)
        info_layout.addSpacing(10)
        info_layout.addWidget(self.lbl_speed)
        info_layout.addSpacing(20)
        info_layout.addWidget(self.lbl_frame)
        layout.addLayout(info_layout)

    def save_state(self):
        if len(self.history) > 50: self.history.pop(0)
        self.history.append(copy.deepcopy(self.tracking_data))
        self.redo_stack.clear()

    def undo(self):
        if self.history:
            self.redo_stack.append(copy.deepcopy(self.tracking_data))
            self.tracking_data = self.history.pop()
            self.read_and_display()

    def redo(self):
        if self.redo_stack:
            self.history.append(copy.deepcopy(self.tracking_data))
            self.tracking_data = self.redo_stack.pop()
            self.read_and_display()

    def eventFilter(self, source, event):
        if source == self.video_label:
            if event.type() == QEvent.Type.MouseButtonPress: self.handle_mouse_press(event)
            elif event.type() == QEvent.Type.MouseMove: self.handle_mouse_move(event)
            elif event.type() == QEvent.Type.MouseButtonRelease: self.handle_mouse_release(event)
        return super().eventFilter(source, event)

    def map_pos_to_image(self, pos):
        if not self.video_label.pixmap() or not self.frame_paths: return None
        orig_pixmap = self._cache.get(self.current_frame)
        if orig_pixmap is None: orig_pixmap = QPixmap(self.frame_paths[self.current_frame])
        orig_w, orig_h = orig_pixmap.width(), orig_pixmap.height()
        if orig_w == 0 or orig_h == 0: return None
        label_w, label_h = self.video_label.width(), self.video_label.height()
        scale = min(label_w / orig_w, label_h / orig_h)
        offset_x = (label_w - orig_w * scale) / 2
        offset_y = (label_h - orig_h * scale) / 2
        return (pos.x() - offset_x) / scale, (pos.y() - offset_y) / scale

    def register_edit(self, fighter_idx):
        if fighter_idx not in self.edited_frames: self.edited_frames[fighter_idx] = set()
        self.edited_frames[fighter_idx].add(self.current_frame)

    def handle_mouse_press(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            img_coords = self.map_pos_to_image(event.pos())
            if not img_coords: return
            img_x, img_y = img_coords
            
            frame_data = self.tracking_data[self.current_frame] if self.current_frame < len(self.tracking_data) else None
            if not frame_data or "fighters" not in frame_data: return
            
            min_dist = 20.0 
            closest_kpt = None
            for f_idx, fighter in enumerate(frame_data["fighters"]):
                for kpt_idx, kp in enumerate(fighter.get("keypoints", [])):
                    if len(kp) >= 2:
                        dist = math.hypot(kp[0] - img_x, kp[1] - img_y)
                        if dist < min_dist:
                            min_dist = dist
                            closest_kpt = ("kpt", f_idx, kpt_idx)
            
            if closest_kpt:
                self.save_state()
                self.dragging_node = closest_kpt
                self.selected_node = closest_kpt
                self.pause_playback()
                self.read_and_display()
                return

            corner_radius = 30.0
            for f_idx, fighter in enumerate(frame_data["fighters"]):
                bbox = fighter.get("bbox", [])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                    for c_idx, (cx, cy) in enumerate(corners):
                        if math.hypot(cx - img_x, cy - img_y) < corner_radius:
                            self.save_state()
                            self.dragging_node = ("bbox_resize", f_idx, c_idx)
                            self.selected_node = ("bbox_resize", f_idx, c_idx)
                            self.pause_playback()
                            self.read_and_display()
                            return

            for f_idx, fighter in enumerate(frame_data["fighters"]):
                bbox = fighter.get("bbox", [])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                        self.save_state()
                        self.dragging_node = ("bbox_move", f_idx)
                        self.selected_node = ("bbox_move", f_idx)
                        self.drag_offset = (img_x - x1, img_y - y1)
                        self.pause_playback()
                        self.read_and_display()
                        return
                        
            if self.selected_node is not None:
                self.selected_node = None
                self.read_and_display()

    def handle_mouse_move(self, event):
        if self.dragging_node is not None:
            img_coords = self.map_pos_to_image(event.pos())
            if not img_coords: return
            img_x, img_y = img_coords
            
            node_type = self.dragging_node[0]
            f_idx = self.dragging_node[1]
            fighter = self.tracking_data[self.current_frame]["fighters"][f_idx]
            self.register_edit(f_idx)

            if node_type == "kpt":
                kpt_idx = self.dragging_node[2]
                fighter["keypoints"][kpt_idx][0] = img_x
                fighter["keypoints"][kpt_idx][1] = img_y

            elif node_type == "bbox_resize":
                c_idx = self.dragging_node[2]
                bbox = fighter["bbox"]
                if c_idx == 0:   bbox[0], bbox[1] = img_x, img_y
                elif c_idx == 1: bbox[2], bbox[1] = img_x, img_y
                elif c_idx == 2: bbox[2], bbox[3] = img_x, img_y
                elif c_idx == 3: bbox[0], bbox[3] = img_x, img_y

            elif node_type == "bbox_move":
                bbox = fighter["bbox"]
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                bbox[0] = img_x - self.drag_offset[0]
                bbox[1] = img_y - self.drag_offset[1]
                bbox[2] = bbox[0] + w
                bbox[3] = bbox[1] + h
            
            self.read_and_display()

    def handle_mouse_release(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging_node = None

    def fill_single_frame(self):
        if self.current_frame <= 0 or self.current_frame >= self.total_frames - 1: return
        self.save_state()
        prev_f, next_f = self.current_frame - 1, self.current_frame + 1
        filled_count = 0
        
        max_f_idx = max(len(self.tracking_data[prev_f].get("fighters", [])),
                        len(self.tracking_data[next_f].get("fighters", [])))
        
        for f_idx in range(max_f_idx):
            prev_data = self.tracking_data[prev_f].get("fighters", [])
            next_data = self.tracking_data[next_f].get("fighters", [])
            if len(prev_data) <= f_idx or len(next_data) <= f_idx: continue
            
            p_fighter, n_fighter = prev_data[f_idx], next_data[f_idx]
            if not p_fighter.get("bbox") or len(p_fighter["bbox"]) < 4: continue
            if not n_fighter.get("bbox") or len(n_fighter["bbox"]) < 4: continue
            
            curr_data = self.tracking_data[self.current_frame].setdefault("fighters", [])
            while len(curr_data) <= f_idx: curr_data.append({"bbox": [], "keypoints": []})
            c_fighter = curr_data[f_idx]
            
            if not c_fighter.get("bbox") or len(c_fighter["bbox"]) < 4: c_fighter["bbox"] = [0.0]*4
            if not c_fighter.get("keypoints") or len(c_fighter["keypoints"]) < len(p_fighter["keypoints"]):
                c_fighter["keypoints"] = [[0.0]*3 for _ in range(len(p_fighter["keypoints"]))]
            
            for c in range(4): c_fighter["bbox"][c] = (p_fighter["bbox"][c] + n_fighter["bbox"][c]) / 2.0
            for k in range(min(len(p_fighter["keypoints"]), len(n_fighter["keypoints"]))):
                c_fighter["keypoints"][k][0] = (p_fighter["keypoints"][k][0] + n_fighter["keypoints"][k][0]) / 2.0
                c_fighter["keypoints"][k][1] = (p_fighter["keypoints"][k][1] + n_fighter["keypoints"][k][1]) / 2.0
                c_conf_p = p_fighter["keypoints"][k][2] if len(p_fighter["keypoints"][k]) > 2 else 1.0
                c_conf_n = n_fighter["keypoints"][k][2] if len(n_fighter["keypoints"][k]) > 2 else 1.0
                c_fighter["keypoints"][k][2] = (c_conf_p + c_conf_n) / 2.0
            filled_count += 1
            
        if filled_count > 0: self.read_and_display()

    def interpolate_smart(self):
        self.save_state()
        curr_f = self.current_frame
        interpolated_count = 0
        
        for f_idx, frames_set in self.edited_frames.items():
            if curr_f not in frames_set: continue
            sorted_frames = sorted(list(frames_set))
            idx_in_list = sorted_frames.index(curr_f)
            if idx_in_list == 0: continue
            
            prev_f = sorted_frames[idx_in_list - 1]
            diff = curr_f - prev_f
            if diff <= 1: continue
            
            start_data = self.tracking_data[prev_f]["fighters"][f_idx]
            end_data = self.tracking_data[curr_f]["fighters"][f_idx]
            if not start_data.get("bbox") or len(start_data["bbox"]) < 4: continue
            if not end_data.get("bbox") or len(end_data["bbox"]) < 4: continue
            
            for i in range(1, diff):
                alpha = i / diff
                target_f = prev_f + i
                fighters_list = self.tracking_data[target_f].setdefault("fighters", [])
                while len(fighters_list) <= f_idx: fighters_list.append({"bbox": [], "keypoints": []})
                t_data = fighters_list[f_idx]
                
                if not t_data.get("bbox") or len(t_data["bbox"]) < 4: t_data["bbox"] = [0.0]*4
                if not t_data.get("keypoints") or len(t_data["keypoints"]) < len(start_data["keypoints"]):
                    t_data["keypoints"] = [[0.0]*3 for _ in range(len(start_data["keypoints"]))]
                
                for c in range(4): t_data["bbox"][c] = start_data["bbox"][c] + alpha * (end_data["bbox"][c] - start_data["bbox"][c])
                for k in range(min(len(start_data["keypoints"]), len(end_data["keypoints"]))):
                    t_data["keypoints"][k][0] = start_data["keypoints"][k][0] + alpha * (end_data["keypoints"][k][0] - start_data["keypoints"][k][0])
                    t_data["keypoints"][k][1] = start_data["keypoints"][k][1] + alpha * (end_data["keypoints"][k][1] - start_data["keypoints"][k][1])
                    conf_start = start_data["keypoints"][k][2] if len(start_data["keypoints"][k]) > 2 else 1.0
                    conf_end = end_data["keypoints"][k][2] if len(end_data["keypoints"][k]) > 2 else 1.0
                    t_data["keypoints"][k][2] = conf_start + alpha * (conf_end - conf_start)
                interpolated_count += 1
                
        if interpolated_count > 0:
            QMessageBox.information(self, "Interpolation Complete", f"Successfully interpolated {interpolated_count} frames!")
            self.read_and_display()

    def playback_loop(self):
        if self.playback_speed == 0: return
        target_frame = self.current_frame + self.playback_speed
        if target_frame >= self.total_frames:
            target_frame = self.total_frames - 1
            self.pause_playback()
        elif target_frame < 0:
            target_frame = 0
            self.pause_playback()
        self.current_frame = target_frame
        self.slider.blockSignals(True)
        self.slider.setValue(self.current_frame)
        self.slider.blockSignals(False)
        self.read_and_display()

    def read_and_display(self):
        if not self.frame_paths or self.current_frame >= self.total_frames: return
        pixmap = self._cache.get(self.current_frame)
        if pixmap is None:
            pixmap = QPixmap(self.frame_paths[self.current_frame])
            if not pixmap.isNull(): self._cache.put(self.current_frame, pixmap)

        if pixmap and not pixmap.isNull():
            drawable_pixmap = pixmap.copy()
            painter = QPainter(drawable_pixmap)
            
            kpt_thick = self.config.get("skeleton_thickness", 6)
            bbox_thick = self.config.get("bbox_thickness", 2)
            
            frame_data = self.tracking_data[self.current_frame] if self.current_frame < len(self.tracking_data) else None
            
            if frame_data and "fighters" in frame_data:
                for f_idx, fighter in enumerate(frame_data["fighters"]):
                    base_color = FIGHTER_COLORS[f_idx % len(FIGHTER_COLORS)]
                    
                    bbox = fighter.get("bbox", [])
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        if self.selected_node and self.selected_node[0] in ["bbox_move", "bbox_resize"] and self.selected_node[1] == f_idx:
                            painter.setPen(QPen(QColor(255, 255, 255), bbox_thick*2, Qt.PenStyle.DashLine))
                        else:
                            painter.setPen(QPen(base_color, bbox_thick))
                        painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                    
                    kpts = fighter.get("keypoints", [])
                    painter.setPen(QPen(base_color, int(kpt_thick/2)))
                    for connection in SKELETON_CONNECTIONS:
                        pt1_idx, pt2_idx = connection
                        if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                            pt1, pt2 = kpts[pt1_idx], kpts[pt2_idx]
                            if len(pt1) >= 2 and len(pt2) >= 2:
                                painter.drawLine(int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]))
                    
                    for kpt_idx, kp in enumerate(kpts):
                        if len(kp) >= 2:
                            if self.selected_node == ("kpt", f_idx, kpt_idx):
                                painter.setPen(QPen(QColor(255, 255, 255), kpt_thick*2))
                            else:
                                painter.setPen(QPen(base_color, kpt_thick))
                            painter.drawPoint(int(kp[0]), int(kp[1]))

            painter.end()
            scaled = drawable_pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.video_label.setPixmap(scaled)
            
        self.lbl_frame.setText(f"Frame: {self.current_frame} / {self.total_frames - 1}")

    def seek_frame(self, position):
        self.current_frame = position
        self._kick_prefetcher()
        self.read_and_display()

    def pause_playback(self):
        self.playback_speed = 0
        self.speed_idx = 0
        self.lbl_speed.setText("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")

    # --- DATA EXPORT ENGINE (BATCH) ---
    def run_export(self):
        self.pause_playback()
        dialog = ExportDialog(self.config, self)
        if dialog.exec():
            self.execute_export(dialog.results)
            
            if self.config.get("auto_close_on_export", True):
                self.close()

    def execute_export(self, results):
        yolo_dir = self.config["yolo_export_dir"]
        temporal_dir = self.config["temporal_export_dir"]
        
        yolo_img_dir = os.path.join(yolo_dir, "images")
        yolo_lbl_dir = os.path.join(yolo_dir, "labels")

        # Generate a Master Sequence ID for linkage
        uid_hash = uuid.uuid4().hex[:4]
        base_name = os.path.basename(self.source_video_path).rsplit('.', 1)[0]
        
        match = re.search(r'([a-fA-F0-9]+_round\d+)', base_name)
        if match:
            core_id = match.group(1)
        else:
            core_id = base_name
            
        master_seq_id = f"{core_id}_{uid_hash}"

        # Fetch native dimensions from the first frame for the metadata
        img_h, img_w = 0, 0
        if self.frame_paths:
            sample_img = cv2.imread(self.frame_paths[0])
            if sample_img is not None:
                img_h, img_w = sample_img.shape[:2]

        progress = QProgressDialog("Batch Exporting Dataset...", "Cancel", 0, self.total_frames, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)

        # 1. Setup Directories
        if results["yolo"]:
            os.makedirs(yolo_img_dir, exist_ok=True)
            os.makedirs(yolo_lbl_dir, exist_ok=True)

        if results["f0"]["export"] or results["f1"]["export"]:
            os.makedirs(temporal_dir, exist_ok=True)

        # 2. Initialize Pydantic Metadata Objects
        temporal_data = {}
        start_t = self.global_start_frame / self.fps if self.fps > 0 else 0.0
        end_t = self.global_end_frame / self.fps if self.fps > 0 else 0.0
        
        for f_idx in [0, 1]:
            fighter_key = f"f{f_idx}"
            if results[fighter_key]["export"]:
                try:
                    # Pass the standard attributes to metadata
                    meta_kwargs = {
                        "source_video": self.source_video_path,
                        "fps": self.fps,
                        "resolution": (img_w, img_h) if img_w and img_h else None,
                        "target_fighter_id": f_idx,
                        "extracted_at": datetime.now(),
                        "start_frame_global": self.global_start_frame,
                        "end_frame_global": self.global_end_frame,
                        "start_time_sec": round(start_t, 3),
                        "end_time_sec": round(end_t, 3),
                        "yolo_export_enabled": results["yolo"],
                        "yolo_frame_prefix": master_seq_id if results["yolo"] else None
                    }
                    
                    metadata_obj = ClipMetadata(**meta_kwargs)
                    
                    taxonomy_obj = ActionTaxonomy(
                        super_class=results[fighter_key]["super"],
                        specific_class=results[fighter_key]["specific"]
                    )
                    
                    # Create a specific ID for this fighter's JSON
                    spec_safe = results[fighter_key]["specific"].replace(' ', '_').lower()
                    seq_id = f"{core_id}_{spec_safe}_{uid_hash}_F{f_idx}"
                    
                    temporal_data[f_idx] = {
                        "metadata": metadata_obj,
                        "taxonomy": taxonomy_obj,
                        "frames": [],
                        "seq_id": seq_id
                    }
                except Exception as e:
                    QMessageBox.warning(self, "Schema Error", f"Failed to build metadata for Fighter {f_idx}: {e}")
                    return

        # 3. Main Frame Processing Loop
        for f in range(self.total_frames):
            if progress.wasCanceled(): break
            
            img_path = self.frame_paths[f]
            img = cv2.imread(img_path)
            if img is None: continue
            
            frame_data = self.tracking_data[f] if f < len(self.tracking_data) else {}
            fighters = frame_data.get("fighters", [])
            
            # --- YOLO EXPORT LOGIC ---
            if results["yolo"]:
                yolo_txt_path = os.path.join(yolo_lbl_dir, f"{master_seq_id}_f{f:04d}.txt")
                out_img_path = os.path.join(yolo_img_dir, f"{master_seq_id}_f{f:04d}.jpg")
                
                shutil.copy(img_path, out_img_path)
                
                with open(yolo_txt_path, 'w') as txt_file:
                    for fighter in fighters:
                        bbox = fighter.get("bbox", [])
                        if len(bbox) < 4: continue
                        
                        x1, y1, x2, y2 = bbox
                        w = x2 - x1
                        h = y2 - y1
                        if img_w > 0 and img_h > 0:
                            x_c = (x1 + w/2) / img_w
                            y_c = (y1 + h/2) / img_h
                            norm_w = w / img_w
                            norm_h = h / img_h
                            
                            line = f"0 {x_c:.6f} {y_c:.6f} {norm_w:.6f} {norm_h:.6f}"
                            
                            kpts = fighter.get("keypoints", [])
                            for kp in kpts:
                                if len(kp) >= 2 and kp[0] > 0 and kp[1] > 0:
                                    norm_x = kp[0] / img_w
                                    norm_y = kp[1] / img_h
                                    conf = kp[2] if len(kp) > 2 else 1.0
                                    vis = 2 if conf > 0.0 else 0
                                    line += f" {norm_x:.6f} {norm_y:.6f} {vis}"
                                else:
                                    line += " 0.0 0.0 0"
                            
                            txt_file.write(line + "\n")
            
            # --- TEMPORAL DATA ACCUMULATION ---
            for f_idx, t_data in temporal_data.items():
                temporal_kpts = []
                if f_idx < len(fighters):
                    f_data = fighters[f_idx]
                    for kp in f_data.get("keypoints", []):
                        if len(kp) >= 2:
                            temporal_kpts.append((float(kp[0]), float(kp[1]), float(kp[2]) if len(kp)>2 else 1.0))
                        else:
                            temporal_kpts.append((0.0, 0.0, 0.0))
                
                # Fill missing points with 0s to maintain strict 17-point length
                while len(temporal_kpts) < 17:
                    temporal_kpts.append((0.0, 0.0, 0.0))
                    
                temporal_kpts = temporal_kpts[:17]
                        
                try:
                    frame_pose = FramePose(
                        frame_idx=f,
                        keypoints=temporal_kpts
                    )
                    t_data["frames"].append(frame_pose)
                except Exception as e:
                    QMessageBox.warning(self, "Validation Error", f"Frame {f} failed schema validation: {e}")
                    return

            progress.setValue(f)
            
        # 4. Write Pydantic-Validated Temporal JSONs
        for f_idx, t_data in temporal_data.items():
            try:
                temporal_sequence = TemporalSequence(
                    sequence_id=t_data["seq_id"],
                    metadata=t_data["metadata"],
                    taxonomy=t_data["taxonomy"],
                    total_frames=self.total_frames,
                    sequence_data=t_data["frames"]
                )
                
                temporal_json_path = os.path.join(temporal_dir, f"{t_data['seq_id']}.json")
                with open(temporal_json_path, 'w') as jf:
                    jf.write(temporal_sequence.model_dump_json(indent=4))
                    
            except Exception as e:
                QMessageBox.critical(self, "Sequence Validation Failed", f"Fighter {f_idx} exported sequence violated schema:\n{e}")
                return
                
        progress.setValue(self.total_frames)
        
        # Build success message
        msg = "Batch Export Completed Successfully!\n\n"
        if results["yolo"]:
            msg += f"✅ YOLO Images/Labels Generated\n   Prefix: {master_seq_id}_fXXXX\n"
        for f_idx, t_data in temporal_data.items():
            msg += f"✅ Fighter {f_idx} Temporal JSON Generated\n"
            
        QMessageBox.information(self, "Export Complete", msg)

    def keyPressEvent(self, event):
        if not self.frame_paths: return

        if event.key() == Qt.Key.Key_E:
            self.run_export()
            return

        if event.key() == Qt.Key.Key_Z:
            if event.modifiers() == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
                self.redo(); return
            elif event.modifiers() == Qt.KeyboardModifier.ControlModifier:
                self.undo(); return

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
                self.current_frame += 1
                self.slider.setValue(self.current_frame)
                self._kick_prefetcher()
                self.read_and_display()
        elif event.key() == Qt.Key.Key_Left:
            self.pause_playback()
            if self.current_frame > 0:
                self.current_frame -= 1
                self.slider.setValue(self.current_frame)
                self._kick_prefetcher()
                self.read_and_display()
        
        elif event.key() == Qt.Key.Key_S:
            self.save_state()
            propagate = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            start_f = self.current_frame
            end_f = self.total_frames if propagate else start_f + 1
            for f in range(start_f, end_f):
                if f < len(self.tracking_data):
                    frame_data = self.tracking_data[f]
                    if "fighters" in frame_data:
                        while len(frame_data["fighters"]) < 2: frame_data["fighters"].append({"bbox": [], "keypoints": []})
                        frame_data["fighters"][0], frame_data["fighters"][1] = frame_data["fighters"][1], frame_data["fighters"][0]
                        if "fighter_id" in frame_data["fighters"][0]: frame_data["fighters"][0]["fighter_id"] = 0
                        if "fighter_id" in frame_data["fighters"][1]: frame_data["fighters"][1]["fighter_id"] = 1
            self.selected_node = None 
            self.read_and_display()

        elif event.key() == Qt.Key.Key_X:
            self.save_state()
            propagate = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            start_f = self.current_frame
            end_f = self.total_frames if propagate else start_f + 1
            for f in range(start_f, end_f):
                if f < len(self.tracking_data):
                    frame_data = self.tracking_data[f]
                    if "fighters" in frame_data:
                        while len(frame_data["fighters"]) < 2: frame_data["fighters"].append({"bbox": [], "keypoints": []})
                        kpts_0, kpts_1 = frame_data["fighters"][0].get("keypoints", []), frame_data["fighters"][1].get("keypoints", [])
                        frame_data["fighters"][0]["keypoints"] = kpts_1
                        frame_data["fighters"][1]["keypoints"] = kpts_0
            self.selected_node = None
            self.read_and_display()

        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.selected_node is not None:
                self.save_state()
                node_type, f_idx = self.selected_node[0], self.selected_node[1]
                frame_data = self.tracking_data[self.current_frame]
                if "fighters" in frame_data and f_idx < len(frame_data["fighters"]):
                    if node_type == "kpt": frame_data["fighters"][f_idx]["keypoints"] = []
                    elif node_type in ["bbox_move", "bbox_resize"]: frame_data["fighters"][f_idx]["bbox"] = []
                    
                    if f_idx in self.edited_frames and self.current_frame in self.edited_frames[f_idx]:
                        self.edited_frames[f_idx].remove(self.current_frame)
                        
                    self.selected_node, self.dragging_node = None, None
                    self.read_and_display()

        elif event.key() == Qt.Key.Key_F: self.fill_single_frame()
        elif event.key() == Qt.Key.Key_M: self.interpolate_smart()

    def _kick_prefetcher(self):
        if self._prefetcher is None: return
        direction = -1 if self.playback_speed < 0 else 1
        self._prefetcher.restart(self.current_frame, direction)

    def closeEvent(self, event):
        self.timer.stop()
        if self._prefetcher is not None:
            self._prefetcher.stop()
            self._prefetcher.join(timeout=1.0)
        if self._cache is not None:
            self._cache.clear()
        super().closeEvent(event)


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
        self.video_file_path = "unknown.mp4" # Store full path instead of just name

        self.in_frame = None
        self.out_frame = None
        self.popup_window = None
        self.api_worker = None

        self.playback_speed = 0
        self.speed_multipliers = [1, 2, 4, 8, 16]
        self.speed_idx = 0

        self._cache: FrameCache | None = None
        self._prefetcher: PrefetchWorker | None = None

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
        self.slider.setMinimum(0)
        self.slider.setMaximum(100)
        self.slider.setEnabled(False)
        self.slider.sliderMoved.connect(self.seek_frame)
        self.slider.sliderPressed.connect(self.pause_playback)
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
        self.btn_extract.clicked.connect(self.extract_clip)
        self.btn_extract.setEnabled(False)

        extract_layout.addWidget(self.lbl_selection)
        extract_layout.addStretch()
        extract_layout.addWidget(QLabel("Backend URL:"))
        extract_layout.addWidget(self.input_api_url)
        extract_layout.addWidget(self.btn_extract)
        layout.addLayout(extract_layout)

        info_layout = QHBoxLayout()
        self.btn_load = QPushButton("Load Video")
        self.btn_load.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_load.clicked.connect(self.load_video_dialog)
        
        self.btn_remove = QPushButton("Remove Video")
        self.btn_remove.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_remove.clicked.connect(self.remove_video)
        self.btn_remove.setEnabled(False)
        
        self.btn_settings = QPushButton("⚙️ Settings")
        self.btn_settings.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_settings.clicked.connect(self.open_settings)

        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_speed = QLabel("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")
        self.lbl_controls = QLabel("Controls: [J] Rev | [K] Pause | [L] Fwd | [Arrows] Step | [I] In | [O] Out")
        self.lbl_controls.setStyleSheet("color: gray;")

        info_layout.addWidget(self.btn_load)
        info_layout.addWidget(self.btn_remove)
        info_layout.addWidget(self.btn_settings)
        info_layout.addStretch()
        info_layout.addWidget(self.lbl_controls)
        info_layout.addStretch()
        info_layout.addWidget(self.lbl_speed)
        info_layout.addSpacing(20)
        info_layout.addWidget(self.lbl_frame)

        layout.addLayout(info_layout)

    def open_settings(self):
        dialog = SettingsDialog(self)
        dialog.exec()

    def mousePressEvent(self, event):
        self.setFocus()
        super().mousePressEvent(event)

    def update_selection_ui(self):
        if self.in_frame is not None and self.out_frame is not None:
            if self.in_frame < self.out_frame:
                count = self.out_frame - self.in_frame
                self.lbl_selection.setText(f"Selection: [{self.in_frame}] -> [{self.out_frame}] ({count} frames)")
                self.lbl_selection.setStyleSheet("color: #00FF00; font-weight: bold; font-size: 14px;")
                self.btn_extract.setEnabled(True)
            else:
                self.lbl_selection.setText(f"Selection Invalid")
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
        if not api_url:
            QMessageBox.warning(self, "Missing URL", "Please paste your Colab Ngrok URL into the field.")
            return

        if self.in_frame is not None and self.out_frame is not None and self.in_frame < self.out_frame:
            # Exclusive slice perfectly aligns frame counts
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
        # Pass the FULL absolute video path downwards
        self.popup_window = ExtractionWindow(
            self.sliced_paths, 
            tracking_data, 
            source_video_path=self.video_file_path, 
            fps=self.fps, 
            global_start_frame=self.in_frame,
            global_end_frame=self.out_frame,
            parent=self
        )
        self.popup_window.show()

    def on_api_error(self, error_msg):
        self.progress_dialog.close()
        QMessageBox.critical(self, "API Error", f"Failed to connect to Colab backend:\n\n{error_msg}")

    def load_video_dialog(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mkv)")
        if file_name: self.load_video_from_path(file_name)
            
    def load_video_from_path(self, file_path: str):
        self._stop_prefetcher()
        self.cleanup_temp_dir()
        self.temp_dir = tempfile.mkdtemp(prefix="octane_nle_")
        self.frame_paths = []
        
        # Save absolute file path instead of just the basename
        self.video_file_path = os.path.abspath(file_path)

        cap = cv2.VideoCapture(file_path)
        estimated_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        progress = QProgressDialog("Extracting frames to SSD for zero-latency scrubbing...", "Cancel", 0, estimated_total, self)
        progress.setWindowTitle("Caching Video")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(True)
        progress.show()

        extracted_count = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_filename = os.path.join(self.temp_dir, f"frame_{extracted_count:06d}.jpg")
            cv2.imwrite(frame_filename, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self.frame_paths.append(frame_filename)
            extracted_count += 1

            if extracted_count % 30 == 0:
                progress.setValue(extracted_count)
                QApplication.processEvents()
            if progress.wasCanceled(): break

        cap.release()
        self.total_frames = len(self.frame_paths)
        progress.setValue(estimated_total)

        if self.total_frames > 0:
            self.slider.setEnabled(True)
            self.slider.setMaximum(self.total_frames - 1)
            self.current_frame = 0
            
            self.in_frame, self.out_frame = None, None
            self.update_selection_ui()
            self._cache = FrameCache(max_size=MAX_CACHE_SIZE)
            self._prefetcher = PrefetchWorker(self._cache, self.frame_paths)
            self._prefetcher.start()
            self.btn_remove.setEnabled(True)
            self.pause_playback()
            self.timer.start(int(1000 / self.fps))
            self._kick_prefetcher()
            self.read_and_display()
        else:
            QMessageBox.warning(self, "Error", "Failed to extract frames.")
            self.cleanup_temp_dir()

    def remove_video(self):
        self.pause_playback()
        self.timer.stop()
        self._stop_prefetcher()
        self.cleanup_temp_dir()
        self.total_frames, self.current_frame = 0, 0
        self.in_frame, self.out_frame = None, None
        self.slider.setEnabled(False)
        self.slider.setValue(0)
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("Please load an MP4 video or Drag and Drop here.")
        self.lbl_frame.setText("Frame: 0 / 0")
        self.update_selection_ui()
        self.btn_remove.setEnabled(False)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            if event.mimeData().urls()[0].toLocalFile().lower().endswith(('.mp4', '.avi', '.mkv')):
                event.acceptProposedAction()
                return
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
        self.slider.blockSignals(True)
        self.slider.setValue(self.current_frame)
        self.slider.blockSignals(False)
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
        self.current_frame = position
        self._kick_prefetcher()
        self.read_and_display()

    def pause_playback(self):
        self.playback_speed = 0
        self.speed_idx = 0
        self.lbl_speed.setText("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")

    def keyPressEvent(self, event):
        if not self.frame_paths: return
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
                self.current_frame += 1
                self.slider.setValue(self.current_frame)
                self._kick_prefetcher()
                self.read_and_display()
        elif event.key() == Qt.Key.Key_Left:
            self.pause_playback()
            if self.current_frame > 0:
                self.current_frame -= 1
                self.slider.setValue(self.current_frame)
                self._kick_prefetcher()
                self.read_and_display()
        elif event.key() == Qt.Key.Key_I: self.in_frame = self.current_frame; self.update_selection_ui()
        elif event.key() == Qt.Key.Key_O: self.out_frame = self.current_frame; self.update_selection_ui()

    def _kick_prefetcher(self):
        if self._prefetcher is None: return
        direction = -1 if self.playback_speed < 0 else 1
        self._prefetcher.restart(self.current_frame, direction)

    def _stop_prefetcher(self):
        if self._prefetcher is not None:
            self._prefetcher.stop()
            self._prefetcher.join(timeout=1.0)
            self._prefetcher = None
        if self._cache is not None:
            self._cache.clear()
            self._cache = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.frame_paths: self.read_and_display()

    def cleanup_temp_dir(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            try: shutil.rmtree(self.temp_dir)
            except: pass
            self.temp_dir, self.frame_paths = None, []

    def closeEvent(self, event):
        self._stop_prefetcher()
        self.cleanup_temp_dir()
        super().closeEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(palette.ColorRole.Window, Qt.GlobalColor.black)
    palette.setColor(palette.ColorRole.WindowText, Qt.GlobalColor.white)
    app.setPalette(palette)

    window = StrikeAnnotatorMain()
    window.show()
    sys.exit(app.exec())