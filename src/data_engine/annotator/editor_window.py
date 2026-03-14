import os
import shutil
import cv2
import math
import copy
import re
import uuid
from datetime import datetime
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QSlider, QPushButton, QProgressDialog, QMessageBox)
from PyQt6.QtCore import Qt, QTimer, QEvent
from PyQt6.QtGui import QPixmap, QPainter, QPen, QColor, QBrush

from src.data_engine.annotator.config import load_config, FIGHTER_COLORS, OFFICIAL_COLOR, SKELETON_CONNECTIONS, MAX_CACHE_SIZE
from src.data_engine.annotator.workers import FrameCache, PrefetchWorker
from src.data_engine.annotator.dialogs import ExportDialog

try:
    # Ensure this path matches where your temporal_schema.py actually lives
    from src.schemas.temporal_schema import TemporalSequence, FramePose, ClipMetadata, ExchangeTaxonomy
except ImportError:
    print("WARNING: temporal_schema.py not found. Temporal JSON export will fail.")

class ExtractionWindow(QMainWindow):
    def __init__(self, frame_paths, tracking_data, source_video_path="unknown.mp4", fps=30.0, global_start_frame=0, global_end_frame=0, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Annotation Pop-Up - [{len(frame_paths)} frames]")
        self.resize(1200, 800)
        self.config = load_config()
        self.frame_paths = frame_paths
        self.tracking_data = tracking_data.get("frames", [])
        self.total_frames = len(self.frame_paths)
        self.current_frame = 0
        
        # New Context-Aware Temporal Anchors
        self.peak_frames = {0: None, 1: None}
        self.reaction_frame_idx = None
        
        # Visibility Toggles
        self.hidden_skeletons = set()
        self.hidden_bboxes = set()
        self.show_anchors = True
        
        self.source_video_path = source_video_path
        self.fps = fps
        self.global_start_frame = global_start_frame
        self.global_end_frame = global_end_frame
        self.edited_frames = {}
        self.history = []
        self.redo_stack = []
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
        self.slider.setMinimum(0); self.slider.setMaximum(self.total_frames - 1)
        self.slider.sliderMoved.connect(self.seek_frame)
        self.slider.sliderPressed.connect(self.pause_playback)
        layout.addWidget(self.slider)
        
        # --- UI ROW 1: CONTROLS & EXPORT ---
        row1 = QHBoxLayout()
        self.btn_help = QPushButton("❓ Shortcuts (H)")
        self.btn_help.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_help.clicked.connect(self.toggle_help)
        
        self.btn_export = QPushButton("🚀 Export Data (E)")
        self.btn_export.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_export.setStyleSheet("background-color: green; color: white; font-weight: bold;")
        self.btn_export.clicked.connect(self.run_export)
        
        row1.addWidget(self.btn_help)
        row1.addStretch()
        row1.addWidget(self.btn_export)
        
        # --- UI ROW 2: ANCHORS & METRICS ---
        row2 = QHBoxLayout()
        self.lbl_frame = QLabel(f"Frame: 0 / {self.total_frames - 1}")
        self.lbl_speed = QLabel("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")
        
        self.lbl_peak_0 = QLabel("F0 Peak: None"); self.lbl_peak_0.setStyleSheet("color: cyan; font-weight: bold;")
        self.lbl_peak_1 = QLabel("F1 Peak: None"); self.lbl_peak_1.setStyleSheet("color: magenta; font-weight: bold;")
        self.lbl_reaction = QLabel("Reaction: None"); self.lbl_reaction.setStyleSheet("color: yellow; font-weight: bold;")
        
        row2.addWidget(self.lbl_peak_0)
        row2.addSpacing(10)
        row2.addWidget(self.lbl_peak_1)
        row2.addSpacing(10)
        row2.addWidget(self.lbl_reaction)
        row2.addStretch()
        row2.addWidget(self.lbl_speed)
        row2.addSpacing(20)
        row2.addWidget(self.lbl_frame)
        
        layout.addLayout(row1)
        layout.addLayout(row2)

        # --- FLOATING SHORTCUTS OVERLAY ---
        self.help_overlay = QLabel(
            "<h2>Scrubber Shortcuts</h2>"
            "<b>Playback:</b><br>"
            "[J] / [K] / [L] - Rewind / Pause / Play<br>"
            "[Left] / [Right] - Step 1 Frame<br>"
            "[Space] - QA Jump to Error<br><br>"
            "<b>Editing Tools:</b><br>"
            "[V] - Toggle Keypoint Visibility (Occluded)<br>"
            "[Q] - Toggle Keypoint Visibility (Hidden)<br>"
            "[WASD] or [Arrows] - Nudge Selection (Hold Shift for 5px)<br>"
            "[Alt + Drag] - Move Entire Skeleton<br>"
            "[Del] - Delete Selection<br><br>"
            "<b>Visibility Toggles:</b><br>"
            "[C] - Toggle Selected Fighter's Skeleton<br>"
            "[B] - Toggle Selected Fighter's BBox<br>"
            "[A] - Toggle Anchor Borders (Peak/React)<br><br>"
            "<b>AI & Interpolation:</b><br>"
            "[F] - Single Frame Fill<br>"
            "[M] - Smart Tween (Interpolate between Edits)<br>"
            "[T] - Local Tracker (Track Box Forward)<br>"
            "[U] - Auto-Untangle Identity Swaps<br><br>"
            "<b>Temporal Anchors & Export:</b><br>"
            "[P] - Set/Unset Peak Frame (Select Fighter First)<br>"
            "[R] - Set/Unset Reaction Frame<br>"
            "[E] - Export Sequence",
            self.video_label
        )
        self.help_overlay.setStyleSheet(
            "background-color: rgba(20, 20, 20, 210); "
            "color: white; "
            "padding: 15px; "
            "border-radius: 10px; "
            "font-size: 13px;"
        )
        self.help_overlay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.help_overlay.move(20, 20)
        self.help_overlay.hide()

    def toggle_help(self):
        self.help_overlay.setVisible(not self.help_overlay.isVisible())

    def update_info_labels(self):
        p0 = self.peak_frames[0] if self.peak_frames[0] is not None else "None"
        p1 = self.peak_frames[1] if self.peak_frames[1] is not None else "None"
        r = self.reaction_frame_idx if self.reaction_frame_idx is not None else "None"
        self.lbl_peak_0.setText(f"F0 Peak: {p0}")
        self.lbl_peak_1.setText(f"F1 Peak: {p1}")
        self.lbl_reaction.setText(f"Reaction: {r}")

    def save_state(self):
        if len(self.history) > 50: self.history.pop(0)
        self.history.append(copy.deepcopy(self.tracking_data)); self.redo_stack.clear()

    def undo(self):
        if self.history:
            self.redo_stack.append(copy.deepcopy(self.tracking_data))
            self.tracking_data = self.history.pop(); self.read_and_display()

    def redo(self):
        if self.redo_stack:
            self.history.append(copy.deepcopy(self.tracking_data))
            self.tracking_data = self.redo_stack.pop(); self.read_and_display()

    def register_edit(self, fighter_idx):
        if fighter_idx not in self.edited_frames: self.edited_frames[fighter_idx] = set()
        self.edited_frames[fighter_idx].add(self.current_frame)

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
        offset_x = (label_w - orig_w * scale) / 2; offset_y = (label_h - orig_h * scale) / 2
        return (pos.x() - offset_x) / scale, (pos.y() - offset_y) / scale

    def handle_mouse_press(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            img_coords = self.map_pos_to_image(event.pos())
            if not img_coords: return
            img_x, img_y = img_coords
            frame_data = self.tracking_data[self.current_frame] if self.current_frame < len(self.tracking_data) else None
            if not frame_data: return
            if "officials" not in frame_data: frame_data["officials"] = []

            if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                for f_idx, fighter in enumerate(frame_data.get("fighters", [])):
                    bbox = fighter.get("bbox", [])
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                            self.save_state()
                            self.dragging_node = self.selected_node = ("skeleton_move", "fighter", f_idx, None)
                            self.drag_offset = (img_x, img_y)
                            self.pause_playback(); self.read_and_display(); return

            min_dist = 20.0; closest_kpt = None
            for f_idx, fighter in enumerate(frame_data.get("fighters", [])):
                for kpt_idx, kp in enumerate(fighter.get("keypoints", [])):
                    if len(kp) >= 2:
                        dist = math.hypot(kp[0] - img_x, kp[1] - img_y)
                        if dist < min_dist: min_dist = dist; closest_kpt = ("kpt", "fighter", f_idx, kpt_idx)
            if closest_kpt:
                self.save_state(); self.dragging_node = self.selected_node = closest_kpt
                self.pause_playback(); self.read_and_display(); return

            corner_radius = 30.0

            for o_idx, official in enumerate(frame_data.get("officials", [])):
                bbox = official.get("bbox", [])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    for c_idx, (cx, cy) in enumerate([(x1,y1),(x2,y1),(x2,y2),(x1,y2)]):
                        if math.hypot(cx - img_x, cy - img_y) < corner_radius:
                            self.save_state(); self.dragging_node = self.selected_node = ("bbox_resize", "official", o_idx, c_idx)
                            self.pause_playback(); self.read_and_display(); return

            for f_idx, fighter in enumerate(frame_data.get("fighters", [])):
                bbox = fighter.get("bbox", [])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    for c_idx, (cx, cy) in enumerate([(x1,y1),(x2,y1),(x2,y2),(x1,y2)]):
                        if math.hypot(cx - img_x, cy - img_y) < corner_radius:
                            self.save_state(); self.dragging_node = self.selected_node = ("bbox_resize", "fighter", f_idx, c_idx)
                            self.pause_playback(); self.read_and_display(); return

            for o_idx, official in enumerate(frame_data.get("officials", [])):
                bbox = official.get("bbox", [])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                        self.save_state(); self.dragging_node = self.selected_node = ("bbox_move", "official", o_idx, None)
                        self.drag_offset = (img_x - x1, img_y - y1)
                        self.pause_playback(); self.read_and_display(); return

            for f_idx, fighter in enumerate(frame_data.get("fighters", [])):
                bbox = fighter.get("bbox", [])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                        self.save_state(); self.dragging_node = self.selected_node = ("bbox_move", "fighter", f_idx, None)
                        self.drag_offset = (img_x - x1, img_y - y1)
                        self.pause_playback(); self.read_and_display(); return

            if self.selected_node is not None:
                self.selected_node = None; self.read_and_display()

    def handle_mouse_move(self, event):
        if self.dragging_node is None: return
        img_coords = self.map_pos_to_image(event.pos())
        if not img_coords: return
        img_x, img_y = img_coords

        node_type = self.dragging_node[0]
        entity_type = self.dragging_node[1]
        idx = self.dragging_node[2]
        frame_data = self.tracking_data[self.current_frame]

        if entity_type == "fighter":
            target_dict = frame_data["fighters"][idx]
            self.register_edit(idx)
            
            if node_type == "skeleton_move":
                dx = img_x - self.drag_offset[0]
                dy = img_y - self.drag_offset[1]
                for kp in target_dict.get("keypoints", []):
                    if len(kp) >= 2:
                        kp[0] += dx; kp[1] += dy
                if len(target_dict.get("bbox", [])) == 4:
                    target_dict["bbox"][0] += dx; target_dict["bbox"][1] += dy
                    target_dict["bbox"][2] += dx; target_dict["bbox"][3] += dy
                self.drag_offset = (img_x, img_y)
                self.read_and_display()
                return

            if node_type == "kpt":
                kpt_idx = self.dragging_node[3]
                target_dict["keypoints"][kpt_idx][0] = img_x
                target_dict["keypoints"][kpt_idx][1] = img_y
        else:
            target_dict = frame_data["officials"][idx]

        if node_type == "bbox_resize":
            c_idx = self.dragging_node[3]
            bbox = target_dict["bbox"]
            if c_idx == 0:   bbox[0], bbox[1] = img_x, img_y
            elif c_idx == 1: bbox[2], bbox[1] = img_x, img_y
            elif c_idx == 2: bbox[2], bbox[3] = img_x, img_y
            elif c_idx == 3: bbox[0], bbox[3] = img_x, img_y
        elif node_type == "bbox_move":
            bbox = target_dict["bbox"]
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            bbox[0] = img_x - self.drag_offset[0]; bbox[1] = img_y - self.drag_offset[1]
            bbox[2] = bbox[0] + w; bbox[3] = bbox[1] + h

        self.read_and_display()

    def handle_mouse_release(self, event):
        if event.button() == Qt.MouseButton.LeftButton: self.dragging_node = None

    def local_track_bbox(self, f_idx):
        frame_data = self.tracking_data[self.current_frame]
        fighter = frame_data.get("fighters", [])[f_idx]
        bbox = fighter.get("bbox", [])
        if len(bbox) < 4: return
        
        tracker = None
        try: tracker = cv2.TrackerCSRT_create()
        except AttributeError:
            try: tracker = cv2.legacy.TrackerCSRT_create()
            except AttributeError:
                try: tracker = cv2.TrackerKCF_create()
                except AttributeError:
                    QMessageBox.warning(self, "Tracker Error", "No OpenCV trackers available.")
                    return
                
        init_img = cv2.imread(self.frame_paths[self.current_frame])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        tracker.init(init_img, (x1, y1, w, h))
        
        self.save_state()
        track_len = min(30, self.total_frames - self.current_frame - 1)
        progress = QProgressDialog(f"Auto-Tracking Fighter {f_idx}...", "Cancel", 0, track_len, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        
        tracked_count = 0
        for i in range(1, track_len + 1):
            if progress.wasCanceled(): break
            f = self.current_frame + i
            img = cv2.imread(self.frame_paths[f])
            success, box = tracker.update(img)
            if success:
                nx, ny, nw, nh = box
                if "fighters" not in self.tracking_data[f]:
                    self.tracking_data[f]["fighters"] = []
                while len(self.tracking_data[f]["fighters"]) <= f_idx:
                    self.tracking_data[f]["fighters"].append({"bbox": [], "keypoints": []})
                self.tracking_data[f]["fighters"][f_idx]["bbox"] = [nx, ny, nx+nw, ny+nh]
                self.edited_frames.setdefault(f_idx, set()).add(f)
                tracked_count += 1
            else: break
            progress.setValue(i)
            
        progress.setValue(track_len)
        self.read_and_display()
        QMessageBox.information(self, "Tracking Complete", f"Successfully tracked BBox for {tracked_count} frames.")

    def untangle_ids(self):
        self.save_state()
        swaps = 0
        for f in range(1, self.total_frames):
            prev = self.tracking_data[f-1].get("fighters", [])
            curr = self.tracking_data[f].get("fighters", [])
            
            if len(prev) >= 2 and len(curr) >= 2:
                p0 = prev[0].get("bbox", []); p1 = prev[1].get("bbox", [])
                c0 = curr[0].get("bbox", []); c1 = curr[1].get("bbox", [])
                
                if len(p0)==4 and len(p1)==4 and len(c0)==4 and len(c1)==4:
                    p0_cx, p0_cy = (p0[0]+p0[2])/2, (p0[1]+p0[3])/2
                    p1_cx, p1_cy = (p1[0]+p1[2])/2, (p1[1]+p1[3])/2
                    c0_cx, c0_cy = (c0[0]+c0[2])/2, (c0[1]+c0[3])/2
                    c1_cx, c1_cy = (c1[0]+c1[2])/2, (c1[1]+c1[3])/2
                    
                    dist_keep = math.hypot(c0_cx-p0_cx, c0_cy-p0_cy) + math.hypot(c1_cx-p1_cx, c1_cy-p1_cy)
                    dist_swap = math.hypot(c1_cx-p0_cx, c1_cy-p0_cy) + math.hypot(c0_cx-p1_cx, c0_cy-p1_cy)
                    
                    if dist_swap < (dist_keep * 0.4):
                        curr[0], curr[1] = curr[1], curr[0]
                        curr[0]["fighter_id"] = 0; curr[1]["fighter_id"] = 1
                        swaps += 1
                        
        self.read_and_display()
        QMessageBox.information(self, "ID Untangle", f"Auto-cleaned IDs.\nPerformed {swaps} heuristic frame swaps.")

    def jump_to_next_error(self):
        self.selected_node = None
        for f in range(self.current_frame + 1, self.total_frames):
            frame_data = self.tracking_data[f]
            fighters = frame_data.get("fighters", [])
            
            if len(fighters) < 2:
                self.current_frame = f; self.slider.setValue(f); self.read_and_display()
                return
            
            prev_data = self.tracking_data[f-1].get("fighters", [])
            for f_idx, fighter in enumerate(fighters):
                kpts = fighter.get("keypoints", [])
                if any((len(kp) > 2 and kp[2] < 0.3) for kp in kpts):
                    self.current_frame = f; self.slider.setValue(f); self.read_and_display()
                    return
                
                if f_idx < len(prev_data):
                    p_bbox = prev_data[f_idx].get("bbox", [])
                    c_bbox = fighter.get("bbox", [])
                    if len(p_bbox) == 4 and len(c_bbox) == 4:
                        p_cx, p_cy = (p_bbox[0]+p_bbox[2])/2, (p_bbox[1]+p_bbox[3])/2
                        c_cx, c_cy = (c_bbox[0]+c_bbox[2])/2, (c_bbox[1]+c_bbox[3])/2
                        if math.hypot(c_cx - p_cx, c_cy - p_cy) > 100:
                            self.current_frame = f; self.slider.setValue(f); self.read_and_display()
                            return
                            
        QMessageBox.information(self, "QA Complete", "No obvious errors found ahead in the timeline.")

    def fill_single_frame(self):
        if self.current_frame <= 0 or self.current_frame >= self.total_frames - 1: return
        self.save_state()
        prev_f, next_f = self.current_frame - 1, self.current_frame + 1
        filled_count = 0
        prev_data = self.tracking_data[prev_f].get("fighters", [])
        next_data = self.tracking_data[next_f].get("fighters", [])
        max_f_idx = max(len(prev_data), len(next_data))

        for f_idx in range(max_f_idx):
            if len(prev_data) <= f_idx or len(next_data) <= f_idx: continue
            p_fighter, n_fighter = prev_data[f_idx], next_data[f_idx]
            p_bbox = p_fighter.get("bbox", []); n_bbox = n_fighter.get("bbox", [])
            if len(p_bbox) < 4 or len(n_bbox) < 4: continue

            if "fighters" not in self.tracking_data[self.current_frame]:
                self.tracking_data[self.current_frame]["fighters"] = []
            curr_data = self.tracking_data[self.current_frame]["fighters"]
            while len(curr_data) <= f_idx: curr_data.append({"bbox": [], "keypoints": []})

            new_bbox = [(p_bbox[c] + n_bbox[c]) / 2.0 for c in range(4)]

            new_kpts = []
            p_kpts = p_fighter.get("keypoints", []); n_kpts = n_fighter.get("keypoints", [])
            max_kpt_len = max(len(p_kpts), len(n_kpts))
            if max_kpt_len == 0: max_kpt_len = 17

            for k in range(max_kpt_len):
                p_valid = k < len(p_kpts) and len(p_kpts[k]) >= 2
                n_valid = k < len(n_kpts) and len(n_kpts[k]) >= 2
                if p_valid and n_valid:
                    avg_x = (p_kpts[k][0] + n_kpts[k][0]) / 2.0
                    avg_y = (p_kpts[k][1] + n_kpts[k][1]) / 2.0
                    c_p = float(p_kpts[k][2]) if len(p_kpts[k]) > 2 else 1.0
                    c_n = float(n_kpts[k][2]) if len(n_kpts[k]) > 2 else 1.0
                    avg_conf = (c_p + c_n) / 2.0
                    vis_p = int(p_kpts[k][3]) if len(p_kpts[k]) > 3 else 2
                    vis_n = int(n_kpts[k][3]) if len(n_kpts[k]) > 3 else 2
                    new_kpts.append([avg_x, avg_y, avg_conf, min(vis_p, vis_n)])
                elif p_valid:
                    new_kpts.append(list(p_kpts[k]))
                elif n_valid:
                    new_kpts.append(list(n_kpts[k]))
                else:
                    new_kpts.append([0.0, 0.0, 0.0, 0])

            curr_data[f_idx]["bbox"] = new_bbox
            curr_data[f_idx]["keypoints"] = new_kpts
            self.register_edit(f_idx)
            filled_count += 1

        if filled_count > 0:
            self.read_and_display()
        else:
            QMessageBox.warning(self, "Interpolation Failed", "Could not fill frame. Missing bounding boxes in the boundary frames.")

    def interpolate_smart(self):
        if not any(self.current_frame in frames_set for frames_set in self.edited_frames.values()):
            QMessageBox.warning(self, "Nothing to Tween",
                "Current frame has no registered edits.\n\n"
                "Drag a keypoint or BBox on a start frame, then drag on a later end frame "
                "and press M while on the end frame.")
            return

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
            s_bbox = start_data.get("bbox", []); e_bbox = end_data.get("bbox", [])
            if len(s_bbox) < 4 or len(e_bbox) < 4: continue
            s_kpts = start_data.get("keypoints", []); e_kpts = end_data.get("keypoints", [])

            for i in range(1, diff):
                alpha = i / diff
                target_f = prev_f + i
                if "fighters" not in self.tracking_data[target_f]:
                    self.tracking_data[target_f]["fighters"] = []
                fighters_list = self.tracking_data[target_f]["fighters"]
                while len(fighters_list) <= f_idx: fighters_list.append({"bbox": [], "keypoints": []})
                t_data = fighters_list[f_idx]

                new_bbox = [s_bbox[c] + alpha * (e_bbox[c] - s_bbox[c]) for c in range(4)]

                new_kpts = []
                max_kpt_len = max(len(s_kpts), len(e_kpts))
                if max_kpt_len == 0: max_kpt_len = 17

                for k in range(max_kpt_len):
                    s_valid = k < len(s_kpts) and len(s_kpts[k]) >= 2
                    e_valid = k < len(e_kpts) and len(e_kpts[k]) >= 2
                    if s_valid and e_valid:
                        interp_x = s_kpts[k][0] + alpha * (e_kpts[k][0] - s_kpts[k][0])
                        interp_y = s_kpts[k][1] + alpha * (e_kpts[k][1] - s_kpts[k][1])
                        c_s = float(s_kpts[k][2]) if len(s_kpts[k]) > 2 else 1.0
                        c_e = float(e_kpts[k][2]) if len(e_kpts[k]) > 2 else 1.0
                        interp_conf = c_s + alpha * (c_e - c_s)
                        vis_s = int(s_kpts[k][3]) if len(s_kpts[k]) > 3 else 2
                        vis_e = int(e_kpts[k][3]) if len(e_kpts[k]) > 3 else 2
                        new_kpts.append([interp_x, interp_y, interp_conf, min(vis_s, vis_e)])
                    elif s_valid:
                        new_kpts.append(list(s_kpts[k]))
                    elif e_valid:
                        new_kpts.append(list(e_kpts[k]))
                    else:
                        new_kpts.append([0.0, 0.0, 0.0, 0])

                t_data["bbox"] = new_bbox
                t_data["keypoints"] = new_kpts
                interpolated_count += 1

        if interpolated_count > 0:
            QMessageBox.information(self, "Interpolation Complete", f"Successfully interpolated {interpolated_count} frames!")
            self.read_and_display()
        else:
            QMessageBox.warning(self, "Interpolation Failed", "No valid bounding box anchors found in memory to interpolate from.")

    def seek_frame(self, position):
        self.current_frame = position
        self.selected_node = None
        self._kick_prefetcher()
        self.read_and_display()

    def pause_playback(self):
        self.playback_speed = 0
        self.speed_idx = 0
        self.lbl_speed.setText("Speed: PAUSED (K)")
        self.lbl_speed.setStyleSheet("color: red; font-weight: bold;")

    def playback_loop(self):
        if self.playback_speed == 0: return
        target_frame = self.current_frame + self.playback_speed
        if target_frame >= self.total_frames: 
            target_frame = self.total_frames - 1; self.pause_playback()
        elif target_frame < 0: 
            target_frame = 0; self.pause_playback()
            
        self.current_frame = target_frame
        self.selected_node = None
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

            if frame_data:
                for o_idx, official in enumerate(frame_data.get("officials", [])):
                    if f"official_{o_idx}" in self.hidden_bboxes: continue
                    bbox = official.get("bbox", [])
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        if self.selected_node and self.selected_node[0] in ["bbox_move", "bbox_resize"] and self.selected_node[1] == "official" and self.selected_node[2] == o_idx:
                            painter.setPen(QPen(QColor(255, 255, 255), bbox_thick*2, Qt.PenStyle.DashLine))
                        else:
                            painter.setPen(QPen(OFFICIAL_COLOR, bbox_thick))
                        painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))

                for f_idx, fighter in enumerate(frame_data.get("fighters", [])):
                    base_color = FIGHTER_COLORS[f_idx % len(FIGHTER_COLORS)]
                    
                    if f_idx not in self.hidden_bboxes:
                        bbox = fighter.get("bbox", [])
                        if len(bbox) >= 4:
                            x1, y1, x2, y2 = bbox[:4]
                            painter.setBrush(Qt.BrushStyle.NoBrush)
                            if self.selected_node and self.selected_node[0] in ["bbox_move", "bbox_resize", "skeleton_move"] and self.selected_node[1] == "fighter" and self.selected_node[2] == f_idx:
                                painter.setPen(QPen(QColor(255, 255, 255), bbox_thick*2, Qt.PenStyle.DashLine))
                            else:
                                painter.setPen(QPen(base_color, bbox_thick))
                            painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))

                    if f_idx not in self.hidden_skeletons:
                        kpts = fighter.get("keypoints", [])
                        painter.setPen(QPen(base_color, int(kpt_thick/2)))
                        for connection in SKELETON_CONNECTIONS:
                            pt1_idx, pt2_idx = connection
                            if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                                pt1, pt2 = kpts[pt1_idx], kpts[pt2_idx]
                                if len(pt1) >= 2 and len(pt2) >= 2:
                                    vis1 = pt1[3] if len(pt1) > 3 else 2
                                    vis2 = pt2[3] if len(pt2) > 3 else 2
                                    if vis1 != 0 and vis2 != 0:
                                        painter.drawLine(int(pt1[0]), int(pt1[1]), int(pt2[0]), int(pt2[1]))
    
                        for kpt_idx, kp in enumerate(kpts):
                            if len(kp) >= 2:
                                vis = kp[3] if len(kp) > 3 else 2
                                is_selected = self.selected_node == ("kpt", "fighter", f_idx, kpt_idx)
                                if is_selected:
                                    painter.setPen(QPen(QColor(255, 255, 255), kpt_thick))
                                else:
                                    painter.setPen(QPen(base_color, kpt_thick))
                                x, y = int(kp[0]), int(kp[1]); r = int(kpt_thick)
                                if vis == 2:   
                                    painter.setBrush(base_color if not is_selected else QColor(255, 255, 255))
                                    painter.drawEllipse(x - r, y - r, r*2, r*2)
                                elif vis == 1: 
                                    painter.setBrush(Qt.BrushStyle.NoBrush)
                                    painter.drawEllipse(x - r, y - r, r*2, r*2)
                                elif vis == 0: 
                                    painter.setPen(QPen(QColor(255, 0, 0), int(kpt_thick/1.5)))
                                    painter.drawLine(x - r, y - r, x + r, y + r)
                                    painter.drawLine(x + r, y - r, x - r, y + r)
    
                                if self.config.get("show_kpt_numbers", False) and vis != 0:
                                    painter.setPen(QPen(QColor(255, 255, 255)))
                                    font = painter.font()
                                    font.setPointSize(max(6, int(kpt_thick * 1.2)))
                                    font.setBold(True)
                                    painter.setFont(font)
                                    painter.drawText(x + r + 2, y - r - 2, str(kpt_idx))
                                
            if self.show_anchors:
                w = drawable_pixmap.width()
                h = drawable_pixmap.height()
                border_thick = 12
                
                if self.current_frame == self.peak_frames.get(0):
                    painter.setPen(QPen(FIGHTER_COLORS[0], border_thick))
                    painter.drawLine(border_thick//2, 0, border_thick//2, h)
                    
                if self.current_frame == self.peak_frames.get(1):
                    painter.setPen(QPen(FIGHTER_COLORS[1], border_thick))
                    painter.drawLine(w - border_thick//2, 0, w - border_thick//2, h)
                    
                if self.current_frame == self.reaction_frame_idx:
                    painter.setPen(QPen(QColor(255, 255, 0), border_thick))
                    painter.drawLine(0, h - border_thick//2, w, h - border_thick//2)

            painter.end()
            scaled = drawable_pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.video_label.setPixmap(scaled)

        self.lbl_frame.setText(f"Frame: {self.current_frame} / {self.total_frames - 1}")

    def run_export(self):
        self.pause_playback()
        dialog = ExportDialog(self.config, self.peak_frames, self.reaction_frame_idx, self)
        if dialog.exec():
            self.execute_export(dialog.results)
            if self.config.get("auto_close_on_export", True): self.close()

    def execute_export(self, results):
        yolo_dir = self.config["yolo_export_dir"]; temporal_dir = self.config["temporal_export_dir"]
        yolo_img_dir = os.path.join(yolo_dir, "images"); yolo_lbl_dir = os.path.join(yolo_dir, "labels")
        uid_hash = uuid.uuid4().hex[:4]
        base_name = os.path.basename(self.source_video_path).rsplit('.', 1)[0]
        match = re.search(r'([a-fA-F0-9]+_round\d+)', base_name)
        core_id = match.group(1) if match else base_name
        master_seq_id = f"{core_id}_{uid_hash}"
        img_h, img_w = 0, 0
        if self.frame_paths:
            sample_img = cv2.imread(self.frame_paths[0])
            if sample_img is not None: img_h, img_w = sample_img.shape[:2]
        
        progress = QProgressDialog("Batch Exporting Dataset...", "Cancel", 0, self.total_frames, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        if results["yolo"]: os.makedirs(yolo_img_dir, exist_ok=True); os.makedirs(yolo_lbl_dir, exist_ok=True)
        if results["f0_export"] or results["f1_export"]: os.makedirs(temporal_dir, exist_ok=True)

        temporal_data = {}
        last_valid_kpts = {0: [(0.0, 0.0)] * 17, 1: [(0.0, 0.0)] * 17}
        
        # --- EXPLICIT TEMPORAL METRICS ---
        start_t = self.global_start_frame / self.fps if self.fps > 0 else 0.0
        end_t = self.global_end_frame / self.fps if self.fps > 0 else 0.0
        # Sanitize source video to strictly be the filename to avoid local path leaking
        clean_source_filename = os.path.basename(self.source_video_path)

        for f_idx in [0, 1]:
            if results[f"f{f_idx}_export"]:
                try:
                    meta_kwargs = {
                        "source_video": clean_source_filename, 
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
                    
                    if results["is_simultaneous"]:
                        action = results[f"f{f_idx}_action"]
                        limb = results[f"f{f_idx}_limb"]
                        target = results[f"f{f_idx}_target"]
                        outcome = results[f"f{f_idx}_outcome"]
                        reaction = "N/A"
                        init_id = f_idx
                    else:
                        action = results["action"]
                        limb = results["limb"]
                        target = results["target"]
                        outcome = results["outcome"]
                        reaction = results["reaction"]
                        init_id = results["initiator_id"]
                    
                    taxonomy_kwargs = {
                        "peak_frame_idx": self.peak_frames.get(f_idx),
                        "reaction_frame_idx": self.reaction_frame_idx,
                        "is_simultaneous": results["is_simultaneous"],
                        "initiator_id": init_id,
                        "offense_action": action,
                        "offense_limb": limb,
                        "offense_target": target,
                        "defense_reaction": reaction,
                        "exchange_outcome": outcome
                    }
                    taxonomy_obj = ExchangeTaxonomy(**taxonomy_kwargs)
                    
                    spec_safe = action.replace(' ', '_').lower()
                    seq_id = f"{core_id}_{spec_safe}_{uid_hash}_F{f_idx}"
                    temporal_data[f_idx] = {"metadata": metadata_obj, "taxonomy": taxonomy_obj, "frames": [], "seq_id": seq_id}
                except Exception as e:
                    QMessageBox.warning(self, "Schema Error", f"Failed to build metadata for Fighter {f_idx}: {e}"); return

        for f in range(self.total_frames):
            if progress.wasCanceled(): break
            img_path = self.frame_paths[f]
            img = cv2.imread(img_path)
            if img is None: continue
            frame_data = self.tracking_data[f] if f < len(self.tracking_data) else {}
            fighters = frame_data.get("fighters", [])
            officials = frame_data.get("officials", [])

            if results["yolo"]:
                yolo_txt_path = os.path.join(yolo_lbl_dir, f"{master_seq_id}_f{f:04d}.txt")
                out_img_path = os.path.join(yolo_img_dir, f"{master_seq_id}_f{f:04d}.jpg")
                shutil.copy(img_path, out_img_path)
                with open(yolo_txt_path, 'w') as txt_file:
                    for fighter in fighters:
                        bbox = fighter.get("bbox", [])
                        if len(bbox) < 4: continue
                        x1, y1, x2, y2 = bbox; w, h = x2-x1, y2-y1
                        if img_w > 0 and img_h > 0:
                            line = f"0 {(x1+w/2)/img_w:.6f} {(y1+h/2)/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}"
                            for kp in fighter.get("keypoints", []):
                                if len(kp) >= 2:
                                    kx_abs, ky_abs = float(kp[0]), float(kp[1])
                                    vis = int(kp[3]) if len(kp) > 3 else 2
                                    if kx_abs < 0 or kx_abs > img_w or ky_abs < 0 or ky_abs > img_h: vis = 0
                                    if vis == 0: line += " 0.0 0.0 0"
                                    else: line += f" {kx_abs/img_w:.6f} {ky_abs/img_h:.6f} {vis}"
                                else: line += " 0.0 0.0 0"
                            txt_file.write(line + "\n")
                    for official in officials:
                        bbox = official.get("bbox", [])
                        if len(bbox) >= 4:
                            x1, y1, x2, y2 = bbox[:4]; w, h = x2-x1, y2-y1
                            if img_w > 0 and img_h > 0:
                                line = f"1 {(x1+w/2)/img_w:.6f} {(y1+h/2)/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}"
                                for _ in range(17): line += " 0.0 0.0 0"
                                txt_file.write(line + "\n")

            for f_idx, t_data in temporal_data.items():
                temporal_kpts = []
                if f_idx < len(fighters):
                    f_data = fighters[f_idx]; raw_kpts = f_data.get("keypoints", [])
                    for k_idx in range(17):
                        if k_idx < len(raw_kpts) and len(raw_kpts[k_idx]) >= 2:
                            kx, ky = float(raw_kpts[k_idx][0]), float(raw_kpts[k_idx][1])
                            conf = float(raw_kpts[k_idx][2]) if len(raw_kpts[k_idx]) > 2 else 1.0
                            vis = int(raw_kpts[k_idx][3]) if len(raw_kpts[k_idx]) > 3 else 2
                            is_out_of_bounds = kx < 0 or kx > img_w or ky < 0 or ky > img_h
                            if is_out_of_bounds or vis == 0 or conf < 0.3:
                                last_x, last_y = last_valid_kpts[f_idx][k_idx]
                                temporal_kpts.append((last_x, last_y, 0.0))
                            else:
                                temporal_kpts.append((kx, ky, conf))
                                last_valid_kpts[f_idx][k_idx] = (kx, ky)
                        else:
                            last_x, last_y = last_valid_kpts[f_idx][k_idx]
                            temporal_kpts.append((last_x, last_y, 0.0))
                else:
                    for k_idx in range(17):
                        last_x, last_y = last_valid_kpts[f_idx][k_idx]
                        temporal_kpts.append((last_x, last_y, 0.0))

                temporal_kpts = temporal_kpts[:17]
                try:
                    t_data["frames"].append(FramePose(frame_idx=f, keypoints=temporal_kpts))
                except Exception as e:
                    QMessageBox.warning(self, "Validation Error", f"Frame {f} failed schema validation: {e}"); return

            progress.setValue(f)

        for f_idx, t_data in temporal_data.items():
            try:
                temporal_sequence = TemporalSequence(
                    sequence_id=t_data["seq_id"], metadata=t_data["metadata"],
                    taxonomy=t_data["taxonomy"], total_frames=self.total_frames,
                    sequence_data=t_data["frames"]
                )
                temporal_json_path = os.path.join(temporal_dir, f"{t_data['seq_id']}.json")
                with open(temporal_json_path, 'w') as jf: jf.write(temporal_sequence.model_dump_json(indent=4))
            except Exception as e:
                QMessageBox.critical(self, "Sequence Validation Failed", f"Fighter {f_idx} exported sequence violated schema:\n{e}"); return

        progress.setValue(self.total_frames)
        msg = "Batch Export Completed Successfully!\n\n"
        if results["yolo"]: msg += f"✅ YOLO Images/Labels Generated\n   Prefix: {master_seq_id}_fXXXX\n"
        for f_idx, t_data in temporal_data.items():
            if results[f"f{f_idx}_export"]:
                msg += f"✅ Fighter {f_idx} Temporal JSON Generated\n"
        QMessageBox.information(self, "Export Complete", msg)

    def keyPressEvent(self, event):
        if not self.frame_paths: return

        if event.key() == Qt.Key.Key_H: self.toggle_help(); return
        if event.key() == Qt.Key.Key_E: self.run_export(); return
        
        if event.key() == Qt.Key.Key_C:
            if self.selected_node and self.selected_node[1] == "fighter":
                f_idx = self.selected_node[2]
                if f_idx in self.hidden_skeletons: self.hidden_skeletons.remove(f_idx)
                else: self.hidden_skeletons.add(f_idx)
                self.read_and_display()
            return
            
        if event.key() == Qt.Key.Key_B:
            if self.selected_node:
                idx = self.selected_node[2]
                entity_type = self.selected_node[1]
                key = idx if entity_type == "fighter" else f"official_{idx}"
                if key in self.hidden_bboxes: self.hidden_bboxes.remove(key)
                else: self.hidden_bboxes.add(key)
                self.read_and_display()
            return

        if event.key() == Qt.Key.Key_A:
            self.show_anchors = not self.show_anchors
            self.read_and_display()
            return
        
        if event.key() == Qt.Key.Key_Space: self.jump_to_next_error(); return
        
        if event.key() == Qt.Key.Key_P:
            if self.selected_node is not None and self.selected_node[1] == "fighter":
                f_idx = self.selected_node[2]
                if self.peak_frames[f_idx] == self.current_frame: self.peak_frames[f_idx] = None
                else: self.peak_frames[f_idx] = self.current_frame
                self.update_info_labels()
                self.read_and_display()
            else:
                QMessageBox.warning(self, "No Fighter Selected", "Please select a fighter (click their keypoint or bounding box) before pressing 'P' to assign their Peak Frame.")
            return

        if event.key() == Qt.Key.Key_R:
            if self.reaction_frame_idx == self.current_frame: self.reaction_frame_idx = None
            else: self.reaction_frame_idx = self.current_frame
            self.update_info_labels()
            self.read_and_display()
            return
            
        if event.key() == Qt.Key.Key_T:
            if self.selected_node is not None and self.selected_node[1] == "fighter":
                self.local_track_bbox(self.selected_node[2])
            return
            
        if event.key() == Qt.Key.Key_U: self.untangle_ids(); return

        if event.key() == Qt.Key.Key_Z:
            if event.modifiers() == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier): self.redo(); return
            elif event.modifiers() == Qt.KeyboardModifier.ControlModifier: self.undo(); return

        nudges = {
            Qt.Key.Key_W: (0, -1), Qt.Key.Key_Up: (0, -1),
            Qt.Key.Key_S: (0, 1),  Qt.Key.Key_Down: (0, 1),
            Qt.Key.Key_A: (-1, 0), Qt.Key.Key_Left: (-1, 0),
            Qt.Key.Key_D: (1, 0),  Qt.Key.Key_Right: (1, 0),
        }
        
        if event.key() in nudges and self.selected_node is not None:
            self.save_state()
            dx, dy = nudges[event.key()]
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                dx *= 5; dy *= 5
            node_type, entity_type, idx = self.selected_node[0], self.selected_node[1], self.selected_node[2]
            frame_data = self.tracking_data[self.current_frame]
            if entity_type == "fighter":
                target_dict = frame_data["fighters"][idx]
                self.register_edit(idx)
            else:
                target_dict = frame_data["officials"][idx]
                
            if node_type == "kpt":
                kpt_idx = self.selected_node[3]
                target_dict["keypoints"][kpt_idx][0] += dx
                target_dict["keypoints"][kpt_idx][1] += dy
            elif node_type in ["bbox_move", "skeleton_move"]:
                if len(target_dict.get("bbox", [])) == 4:
                    target_dict["bbox"][0] += dx; target_dict["bbox"][1] += dy
                    target_dict["bbox"][2] += dx; target_dict["bbox"][3] += dy
                if node_type == "skeleton_move":
                    for kp in target_dict.get("keypoints", []):
                        if len(kp) >= 2:
                            kp[0] += dx; kp[1] += dy
            elif node_type == "bbox_resize":
                c_idx = self.selected_node[3]
                if c_idx == 0:   target_dict["bbox"][0] += dx; target_dict["bbox"][1] += dy
                elif c_idx == 1: target_dict["bbox"][2] += dx; target_dict["bbox"][1] += dy
                elif c_idx == 2: target_dict["bbox"][2] += dx; target_dict["bbox"][3] += dy
                elif c_idx == 3: target_dict["bbox"][0] += dx; target_dict["bbox"][3] += dy
            self.read_and_display()
            return

        if event.key() == Qt.Key.Key_K: self.pause_playback()
        elif event.key() == Qt.Key.Key_L:
            self.selected_node = None
            if self.playback_speed <= 0: self.speed_idx, self.playback_speed = 0, self.speed_multipliers[0]
            else:
                self.speed_idx = min(self.speed_idx + 1, len(self.speed_multipliers) - 1)
                self.playback_speed = self.speed_multipliers[self.speed_idx]
            self.lbl_speed.setText(f"Speed: +{self.playback_speed}x (L)"); self.lbl_speed.setStyleSheet("color: green; font-weight: bold;")
            self._kick_prefetcher()
        elif event.key() == Qt.Key.Key_J:
            self.selected_node = None
            if self.playback_speed >= 0: self.speed_idx, self.playback_speed = 0, -self.speed_multipliers[0]
            else:
                self.speed_idx = min(self.speed_idx + 1, len(self.speed_multipliers) - 1)
                self.playback_speed = -self.speed_multipliers[self.speed_idx]
            self.lbl_speed.setText(f"Speed: {self.playback_speed}x (J)"); self.lbl_speed.setStyleSheet("color: orange; font-weight: bold;")
            self._kick_prefetcher()
        elif event.key() == Qt.Key.Key_Right:
            self.pause_playback(); self.selected_node = None
            if self.current_frame < self.total_frames - 1:
                self.current_frame += 1; self.slider.setValue(self.current_frame); self._kick_prefetcher(); self.read_and_display()
        elif event.key() == Qt.Key.Key_Left:
            self.pause_playback(); self.selected_node = None
            if self.current_frame > 0:
                self.current_frame -= 1; self.slider.setValue(self.current_frame); self._kick_prefetcher(); self.read_and_display()

        elif event.key() == Qt.Key.Key_V:
            if self.selected_node is not None and self.selected_node[0] == "kpt" and self.selected_node[1] == "fighter":
                self.save_state()
                f_idx, kpt_idx = self.selected_node[2], self.selected_node[3]
                kp = self.tracking_data[self.current_frame]["fighters"][f_idx]["keypoints"][kpt_idx]
                if len(kp) < 4: kp.append(2)
                kp[3] = 1 if kp[3] == 2 else 2
                self.read_and_display()

        elif event.key() == Qt.Key.Key_Q:
            if self.selected_node is not None and self.selected_node[0] == "kpt" and self.selected_node[1] == "fighter":
                self.save_state()
                f_idx, kpt_idx = self.selected_node[2], self.selected_node[3]
                kp = self.tracking_data[self.current_frame]["fighters"][f_idx]["keypoints"][kpt_idx]
                if len(kp) < 4: kp.append(2)
                kp[3] = 0 if kp[3] != 0 else 2
                self.read_and_display()

        elif event.key() == Qt.Key.Key_S:
            self.save_state()
            propagate = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            start_f = self.current_frame
            end_f = self.total_frames if propagate else start_f + 1
            for f in range(start_f, end_f):
                if f < len(self.tracking_data) and "fighters" in self.tracking_data[f]:
                    fd = self.tracking_data[f]
                    while len(fd["fighters"]) < 2: fd["fighters"].append({"bbox": [], "keypoints": []})
                    fd["fighters"][0], fd["fighters"][1] = fd["fighters"][1], fd["fighters"][0]
                    for i in range(2):
                        if "fighter_id" in fd["fighters"][i]: fd["fighters"][i]["fighter_id"] = i
            self.selected_node = None; self.read_and_display()

        elif event.key() == Qt.Key.Key_X:
            self.save_state()
            propagate = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            start_f = self.current_frame
            end_f = self.total_frames if propagate else start_f + 1
            for f in range(start_f, end_f):
                if f < len(self.tracking_data) and "fighters" in self.tracking_data[f]:
                    fd = self.tracking_data[f]
                    while len(fd["fighters"]) < 2: fd["fighters"].append({"bbox": [], "keypoints": []})
                    kpts_0, kpts_1 = fd["fighters"][0].get("keypoints", []), fd["fighters"][1].get("keypoints", [])
                    fd["fighters"][0]["keypoints"] = kpts_1; fd["fighters"][1]["keypoints"] = kpts_0
            self.selected_node = None; self.read_and_display()

        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.selected_node is not None:
                self.save_state()
                node_type, entity_type, idx = self.selected_node[0], self.selected_node[1], self.selected_node[2]
                frame_data = self.tracking_data[self.current_frame]
                if entity_type == "fighter" and "fighters" in frame_data and idx < len(frame_data["fighters"]):
                    if node_type == "kpt": frame_data["fighters"][idx]["keypoints"] = []
                    elif node_type in ["bbox_move", "bbox_resize", "skeleton_move"]: frame_data["fighters"][idx]["bbox"] = []
                    if idx in self.edited_frames and self.current_frame in self.edited_frames[idx]:
                        self.edited_frames[idx].remove(self.current_frame)
                elif entity_type == "official" and "officials" in frame_data and idx < len(frame_data["officials"]):
                    frame_data["officials"][idx]["bbox"] = []
                self.selected_node, self.dragging_node = None, None; self.read_and_display()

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
        if self._cache is not None: self._cache.clear()
        super().closeEvent(event)