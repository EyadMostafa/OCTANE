from PyQt6.QtWidgets import (QDialog, QFormLayout, QLineEdit, QPushButton, 
                             QHBoxLayout, QSpinBox, QCheckBox, QVBoxLayout, 
                             QLabel, QComboBox, QGroupBox, QFileDialog, QWidget)
from PyQt6.QtCore import Qt
from src.data_engine.annotator.config import load_config, save_config, DEFAULT_CONFIG

class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("NLE Configuration")
        self.resize(550, 500)
        self.config = load_config()
        self.init_ui()

    def init_ui(self):
        layout = QFormLayout(self)
        self.inp_action = QLineEdit(self.config.get("offense_actions", DEFAULT_CONFIG["offense_actions"]))
        self.inp_limb = QLineEdit(self.config.get("offense_limbs", DEFAULT_CONFIG["offense_limbs"]))
        self.inp_target = QLineEdit(self.config.get("offense_targets", DEFAULT_CONFIG["offense_targets"]))
        self.inp_reaction = QLineEdit(self.config.get("defense_reactions", DEFAULT_CONFIG["defense_reactions"]))
        self.inp_outcome = QLineEdit(self.config.get("exchange_outcomes", DEFAULT_CONFIG["exchange_outcomes"]))
        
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
        
        self.spin_kpt = QSpinBox(); self.spin_kpt.setRange(1, 20); self.spin_kpt.setValue(self.config["skeleton_thickness"])
        self.spin_bbox = QSpinBox(); self.spin_bbox.setRange(1, 10); self.spin_bbox.setValue(self.config["bbox_thickness"])
        
        self.chk_autoclose = QCheckBox("Auto-close editor on Export")
        self.chk_autoclose.setChecked(self.config["auto_close_on_export"])
        
        self.chk_kpt_nums = QCheckBox("Show Keypoint Indices (0-16)")
        self.chk_kpt_nums.setChecked(self.config.get("show_kpt_numbers", False))
        
        layout.addRow("Offense Actions (CSV):", self.inp_action)
        layout.addRow("Offense Limbs (CSV):", self.inp_limb)
        layout.addRow("Offense Targets (CSV):", self.inp_target)
        layout.addRow("Defense Reactions (CSV):", self.inp_reaction)
        layout.addRow("Exchange Outcomes (CSV):", self.inp_outcome)
        layout.addRow("YOLO Export Dir:", hb_yolo)
        layout.addRow("Temporal Export Dir:", hb_temporal)
        layout.addRow("Keypoint Thickness:", self.spin_kpt)
        layout.addRow("BBox Thickness:", self.spin_bbox)
        layout.addRow("", self.chk_kpt_nums)
        layout.addRow("", self.chk_autoclose)
        
        btn_save = QPushButton("Save Settings")
        btn_save.clicked.connect(self.save_and_close)
        layout.addRow(btn_save)

    def browse_dir(self, line_edit):
        d = QFileDialog.getExistingDirectory(self, "Select Directory", line_edit.text())
        if d: line_edit.setText(d)

    def save_and_close(self):
        self.config["offense_actions"] = self.inp_action.text()
        self.config["offense_limbs"] = self.inp_limb.text()
        self.config["offense_targets"] = self.inp_target.text()
        self.config["defense_reactions"] = self.inp_reaction.text()
        self.config["exchange_outcomes"] = self.inp_outcome.text()
        self.config["yolo_export_dir"] = self.inp_yolo.text()
        self.config["temporal_export_dir"] = self.inp_temporal.text()
        self.config["skeleton_thickness"] = self.spin_kpt.value()
        self.config["bbox_thickness"] = self.spin_bbox.value()
        self.config["auto_close_on_export"] = self.chk_autoclose.isChecked()
        self.config["show_kpt_numbers"] = self.chk_kpt_nums.isChecked()
        save_config(self.config)
        self.accept()


class ExportDialog(QDialog):
    def __init__(self, config, peak_frames, reaction_frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Story-Based Batch Export")
        self.resize(600, 500)
        self.config = config
        self.peak_frames = peak_frames
        self.reaction_frame = reaction_frame
        
        layout = QVBoxLayout(self)
        
        # --- ANCHOR WARNINGS ---
        warnings = []
        if peak_frames[0] is None: warnings.append("Fighter 0 Peak [P]")
        if peak_frames[1] is None: warnings.append("Fighter 1 Peak [P]")
        if reaction_frame is None: warnings.append("Reaction Frame [R]")
        
        if warnings:
            warn_lbl = QLabel(f"⚠️ WARNING: Missing Anchors: {', '.join(warnings)}.")
            warn_lbl.setStyleSheet("color: orange; font-weight: bold;")
            layout.addWidget(warn_lbl)
        
        # --- THE STORY BUILDER ---
        self.chk_simultaneous = QCheckBox("Simultaneous Exchange (Both Fighters Attacking)")
        self.chk_simultaneous.setStyleSheet("font-weight: bold; padding: 5px;")
        self.chk_simultaneous.stateChanged.connect(self.toggle_simultaneous)
        layout.addWidget(self.chk_simultaneous)
        
        # Lists for dropdowns
        actions = [x.strip() for x in self.config["offense_actions"].split(",") if x.strip()]
        limbs = [x.strip() for x in self.config.get("offense_limbs", DEFAULT_CONFIG["offense_limbs"]).split(",") if x.strip()]
        targets = [x.strip() for x in self.config["offense_targets"].split(",") if x.strip()]
        reactions = [x.strip() for x in self.config["defense_reactions"].split(",") if x.strip()]
        outcomes = [x.strip() for x in self.config["exchange_outcomes"].split(",") if x.strip()]

        # === MODE 1: NORMAL EXCHANGE (Single Initiator) ===
        self.w_normal = QWidget()
        l_normal = QFormLayout(self.w_normal)
        self.cb_initiator = QComboBox(); self.cb_initiator.addItems(["Fighter 0 (Cyan)", "Fighter 1 (Magenta)"])
        self.cb_action = QComboBox(); self.cb_action.addItems(actions)
        self.cb_limb = QComboBox(); self.cb_limb.addItems(limbs)
        self.cb_target = QComboBox(); self.cb_target.addItems(targets)
        self.cb_reaction = QComboBox(); self.cb_reaction.addItems(reactions)
        self.cb_outcome = QComboBox(); self.cb_outcome.addItems(outcomes)
        l_normal.addRow("Initiator:", self.cb_initiator)
        l_normal.addRow("Offense Action:", self.cb_action)
        l_normal.addRow("Offense Limb:", self.cb_limb)
        l_normal.addRow("Target Area:", self.cb_target)
        l_normal.addRow("Defense Reaction:", self.cb_reaction)
        l_normal.addRow("Exchange Outcome:", self.cb_outcome)
        layout.addWidget(self.w_normal)

        # === MODE 2: SIMULTANEOUS EXCHANGE (Double Attack) ===
        self.w_simul = QWidget()
        l_simul = QHBoxLayout(self.w_simul)
        
        # F0 Attack Column
        f0_box = QGroupBox("Fighter 0 (Cyan) Attack")
        f0_box.setStyleSheet("QGroupBox { border: 1px solid cyan; margin-top: 1ex; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; color: cyan; }")
        l_f0 = QFormLayout(f0_box)
        self.cb_f0_action = QComboBox(); self.cb_f0_action.addItems(actions)
        self.cb_f0_limb = QComboBox(); self.cb_f0_limb.addItems(limbs)
        self.cb_f0_target = QComboBox(); self.cb_f0_target.addItems(targets)
        self.cb_f0_outcome = QComboBox(); self.cb_f0_outcome.addItems(outcomes)
        l_f0.addRow("Action:", self.cb_f0_action)
        l_f0.addRow("Limb:", self.cb_f0_limb)
        l_f0.addRow("Target:", self.cb_f0_target)
        l_f0.addRow("Outcome:", self.cb_f0_outcome)
        l_simul.addWidget(f0_box)
        
        # F1 Attack Column
        f1_box = QGroupBox("Fighter 1 (Magenta) Attack")
        f1_box.setStyleSheet("QGroupBox { border: 1px solid magenta; margin-top: 1ex; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; color: magenta; }")
        l_f1 = QFormLayout(f1_box)
        self.cb_f1_action = QComboBox(); self.cb_f1_action.addItems(actions)
        self.cb_f1_limb = QComboBox(); self.cb_f1_limb.addItems(limbs)
        self.cb_f1_target = QComboBox(); self.cb_f1_target.addItems(targets)
        self.cb_f1_outcome = QComboBox(); self.cb_f1_outcome.addItems(outcomes)
        l_f1.addRow("Action:", self.cb_f1_action)
        l_f1.addRow("Limb:", self.cb_f1_limb)
        l_f1.addRow("Target:", self.cb_f1_target)
        l_f1.addRow("Outcome:", self.cb_f1_outcome)
        l_simul.addWidget(f1_box)
        
        self.w_simul.setVisible(False)
        layout.addWidget(self.w_simul)
        
        layout.addSpacing(15)
        
        # --- EXPORT TOGGLES ---
        self.chk_f0 = QCheckBox("Export Fighter 0 Temporal Data"); self.chk_f0.setChecked(True)
        self.chk_f1 = QCheckBox("Export Fighter 1 Temporal Data"); self.chk_f1.setChecked(True)
        self.chk_yolo = QCheckBox("Export Raw YOLO Frames"); self.chk_yolo.setChecked(True)
        
        layout.addWidget(QLabel("<b>Export Outputs</b>"))
        layout.addWidget(self.chk_f0)
        layout.addWidget(self.chk_f1)
        layout.addWidget(self.chk_yolo)
        layout.addSpacing(15)
        
        btn_export = QPushButton("🚀 Run Batch Export")
        btn_export.setStyleSheet("background-color: green; color: white; font-weight: bold; padding: 8px;")
        btn_export.clicked.connect(self.accept)
        layout.addWidget(btn_export)
        self.results = {}

    def toggle_simultaneous(self, state):
        is_simul = (state == Qt.CheckState.Checked.value)
        self.w_normal.setVisible(not is_simul)
        self.w_simul.setVisible(is_simul)

    def accept(self):
        self.results = {
            "f0_export": self.chk_f0.isChecked(),
            "f1_export": self.chk_f1.isChecked(),
            "yolo": self.chk_yolo.isChecked(),
            "is_simultaneous": self.chk_simultaneous.isChecked(),
            
            # Normal Fields
            "initiator_id": 0 if self.cb_initiator.currentIndex() == 0 else 1,
            "action": self.cb_action.currentText(),
            "limb": self.cb_limb.currentText(),
            "target": self.cb_target.currentText(),
            "reaction": self.cb_reaction.currentText(),
            "outcome": self.cb_outcome.currentText(),
            
            # Simul F0 Fields
            "f0_action": self.cb_f0_action.currentText(),
            "f0_limb": self.cb_f0_limb.currentText(),
            "f0_target": self.cb_f0_target.currentText(),
            "f0_outcome": self.cb_f0_outcome.currentText(),
            
            # Simul F1 Fields
            "f1_action": self.cb_f1_action.currentText(),
            "f1_limb": self.cb_f1_limb.currentText(),
            "f1_target": self.cb_f1_target.currentText(),
            "f1_outcome": self.cb_f1_outcome.currentText()
        }
        super().accept()