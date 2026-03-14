import sys
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from src.data_engine.annotator.main_window import StrikeAnnotatorMain

def run():
    app = QApplication(sys.argv)
    
    # Clean Dark Theme Initialization
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(palette.ColorRole.Window, Qt.GlobalColor.black)
    palette.setColor(palette.ColorRole.WindowText, Qt.GlobalColor.white)
    app.setPalette(palette)
    
    window = StrikeAnnotatorMain()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    run()