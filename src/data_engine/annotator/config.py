import os
import json
from PyQt6.QtGui import QColor

# --- CONSTANTS ---
PREFETCH_LOOKAHEAD = 60
MAX_CACHE_SIZE = 180

FIGHTER_COLORS = [
    QColor(0, 255, 255),   # Fighter 0: Cyan
    QColor(255, 0, 255),   # Fighter 1: Magenta
    QColor(255, 255, 0),   # Fighter 2: Yellow
    QColor(0, 255, 0),     # Fighter 3: Green
]

OFFICIAL_COLOR = QColor(255, 50, 50)

SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]

CONFIG_FILE = "nle_config.json"

DEFAULT_CONFIG = {
    "offense_actions": "straight, hook, uppercut, overhand, spinning backfist, hammerfist, roundhouse kick, "
                       "switch kick, front kick, side kick, spinning kick, axe kick, standard knee, flying knee, "
                       "horizontal elbow, vertical elbow, spinning elbow",
    "offense_limbs": "lead arm, rear arm, lead leg, rear leg, N/A",
    "offense_targets": "head, body, leg, ground",
    "defense_reactions": "absorbed, guarded, checked, evaded, no reaction",
    "exchange_outcomes": "clean, glancing, blocked, whiffed-evasion, whiffed-range",
    "yolo_export_dir": "./exports/yolo_dataset",
    "temporal_export_dir": "./exports/temporal_dataset",
    "skeleton_thickness": 6,
    "bbox_thickness": 2,
    "auto_close_on_export": True,
    "show_kpt_numbers": False
}

# --- FUNCTIONS ---
def load_config():
    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
            # Legacy migration
            if "stgcn_export_dir" in config and "temporal_export_dir" not in config:
                config["temporal_export_dir"] = config.pop("stgcn_export_dir")
            # Ensure all default keys exist
            for k, v in DEFAULT_CONFIG.items():
                if k not in config: config[k] = v
            return config
    except Exception:
        return DEFAULT_CONFIG.copy()

def save_config(config):
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=4)