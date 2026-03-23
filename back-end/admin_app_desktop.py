import os
import re
import sys
import json
import pickle
import csv
import datetime
import numpy as np
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem, QLabel, QPushButton, QFileDialog,
    QSplitter, QTextEdit, QFrame, QHeaderView, QComboBox, QProgressBar,
    QMessageBox, QStatusBar, QStackedWidget, QAbstractItemView,
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import (
    QColor, QFont, QPalette, QPainter, QBrush, QLinearGradient,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
UPLOADS_DIR = Path(__file__).parent / "uploads"

# ── Color palette ──────────────────────────────────────────────────────────────
C = {
    "bg":           "#0D1117",
    "surface":      "#161B22",
    "surface2":     "#1C2333",
    "border":       "#30363D",
    "accent":       "#2F81F7",
    "accent_hover": "#388BFD",
    "success":      "#3FB950",
    "warning":      "#D29922",
    "danger":       "#F85149",
    "text":         "#E6EDF3",
    "text_muted":   "#7D8590",
    "text_dim":     "#484F58",
    "shortlist":    "#1A3A2A",
    "shortlist_fg": "#3FB950",
    "reject":       "#3A1A1A",
    "reject_fg":    "#F85149",
    "pending":      "#2A2520",
    "pending_fg":   "#D29922",
}

CATEGORY_COLORS = [
    "#2F81F7", "#3FB950", "#D29922", "#F85149", "#A371F7",
    "#39D353", "#FF7B72", "#FFA657", "#79C0FF", "#56D364",
    "#E3B341", "#FF6E96", "#BC8CFF", "#58A6FF", "#7EE787",
    "#F0883E", "#FDA8A8", "#B0C4DE", "#98D8C8", "#DDA0DD",
    "#87CEEB", "#F4A460", "#20B2AA", "#778899",
]


# ══════════════════════════════════════════════════════════════════════════════
# Model Loader (singleton)
# ══════════════════════════════════════════════════════════════════════════════

class ModelLoader:
    _instance = None

    def __init__(self):
        self.model      = None
        self.vectorizer = None
        self.labels     = None
        self.config     = None
        self.loaded     = False
        self.error      = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load(self):
        try:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(
                os.path.join(os.path.dirname(__file__), "classifier.keras")
            )

            with open(os.path.join(os.path.dirname(__file__), "vectorizer_vocab.pkl"), "rb") as f:
                vocab = pickle.load(f)

            with open(os.path.join(os.path.dirname(__file__), "model_config.json")) as f:
                self.config = json.load(f)

            self.vectorizer = tf.keras.layers.TextVectorization(
                max_tokens=self.config["max_words"],
                output_mode="int",
                output_sequence_length=self.config["max_len"],
            )
            self.vectorizer.set_vocabulary(vocab)

            with open(os.path.join(os.path.dirname(__file__), "label_classes.json")) as f:
                self.labels = json.load(f)

            self.loaded = True

        except Exception as e:
            self.error = str(e)
            self.loaded = False
            print(f"❌ MODEL LOAD ERROR: {e}")
            import traceback
            traceback.print_exc()

    def predict(self, text: str, top_k: int = 3) -> list:
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        cleaned    = self._clean(text)
        arr        = np.array([cleaned])
        vectorized = self.vectorizer(arr).numpy()
        probs      = self.model.predict(vectorized, verbose=0)[0]
        top_idx    = np.argsort(probs)[::-1][:top_k]
        return [
            {
                "rank":       i + 1,
                "category":   self.labels[idx],
                "confidence": round(float(probs[idx]) * 100, 2),
            }
            for i, idx in enumerate(top_idx)
        ]

    def _clean(self, text: str) -> str:
        text = re.sub(r'http\S+\s*', ' ', text)
        text = re.sub(r'[^\x00-\x7f]', ' ', text)
        text = re.sub(r'\s+', ' ', text).lower()
        return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# Model Load Thread
# ══════════════════════════════════════════════════════════════════════════════

class ModelLoadThread(QThread):
    done = Signal(bool, str)  # success, error_message

    def run(self):
        ml = ModelLoader.get()
        ml.load()
        self.done.emit(ml.loaded, ml.error or "")


# ══════════════════════════════════════════════════════════════════════════════
# Classify Worker Thread
# ══════════════════════════════════════════════════════════════════════════════

class ClassifyWorker(QThread):
    result   = Signal(int, list, str)  # row_index, predictions, extracted_text
    error    = Signal(int, str)        # row_index, error_message
    progress = Signal(int)             # 0–100

    def __init__(self, tasks: list):
        super().__init__()
        self.tasks       = tasks   # list of (row_index, file_path)
        self._is_running = True    # stop flag for clean shutdown

    def stop(self):
        """Signal the run loop to exit at the next safe checkpoint."""
        self._is_running = False

    def run(self):
        ml = ModelLoader.get()
        for i, (row_idx, file_path) in enumerate(self.tasks):
            # Check stop flag before processing each file
            if not self._is_running:
                break
            try:
                text  = self._extract(file_path)
                preds = ml.predict(text)
                self.result.emit(row_idx, preds, text)
            except Exception as e:
                self.error.emit(row_idx, str(e))
            self.progress.emit(int((i + 1) / len(self.tasks) * 100))

    def _extract(self, path: str) -> str:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            import fitz
            doc  = fitz.open(path)
            text = "\n".join(p.get_text() for p in doc)
            doc.close()
            return text
        elif ext in (".docx", ".doc"):
            from docx import Document
            doc = Document(path)
            return "\n".join(p.text for p in doc.paragraphs)
        elif ext == ".txt":
            return Path(path).read_text(encoding="utf-8", errors="ignore")
        else:
            raise ValueError(f"Unsupported format: {ext}")


# ══════════════════════════════════════════════════════════════════════════════
# Bar Chart Widget
# ══════════════════════════════════════════════════════════════════════════════

class BarChartWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = {}
        self.setMinimumHeight(220)

    def set_data(self, data: dict):
        self.data = dict(
            sorted(data.items(), key=lambda x: x[1], reverse=True)[:12]
        )
        self.update()

    def paintEvent(self, event):
        if not self.data:
            painter = QPainter(self)
            painter.setPen(QColor(C["text_dim"]))
            painter.setFont(QFont("Segoe UI", 11))
            painter.drawText(
                self.rect(), Qt.AlignCenter, "No classification data yet"
            )
            painter.end()
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h    = self.width(), self.height()
        pad     = 48
        max_val = max(self.data.values()) or 1
        n       = len(self.data)
        bar_w   = max(16, (w - pad * 2) // n - 6)
        total_w = n * (bar_w + 6)
        x_start = (w - total_w) // 2

        painter.setFont(QFont("Courier New", 8))

        for i, (cat, count) in enumerate(self.data.items()):
            bar_h = int((count / max_val) * (h - pad * 2 - 20))
            x     = x_start + i * (bar_w + 6)
            y     = h - pad - bar_h

            grad = QLinearGradient(x, y, x, y + bar_h)
            col  = QColor(CATEGORY_COLORS[i % len(CATEGORY_COLORS)])
            grad.setColorAt(0, col)
            grad.setColorAt(1, col.darker(150))
            painter.setBrush(QBrush(grad))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(x, y, bar_w, bar_h, 3, 3)

            painter.setPen(QColor(C["text"]))
            painter.drawText(x, y - 4, bar_w, 14, Qt.AlignCenter, str(count))

            painter.save()
            painter.translate(x + bar_w // 2, h - pad + 4)
            painter.rotate(-40)
            painter.setPen(QColor(C["text_muted"]))
            short = cat[:10] + ".." if len(cat) > 10 else cat
            painter.drawText(0, 0, short)
            painter.restore()

        painter.end()


# ══════════════════════════════════════════════════════════════════════════════
# Stat Card
# ══════════════════════════════════════════════════════════════════════════════

class StatCard(QFrame):
    def __init__(self, title: str, value: str, color: str, parent=None):
        super().__init__(parent)
        self.setFixedHeight(90)
        self.setStyleSheet(f"""
            QFrame {{
                background: {C['surface']};
                border: 1px solid {C['border']};
                border-left: 3px solid {color};
                border-radius: 8px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)

        self.value_label = QLabel(value)
        self.value_label.setFont(QFont("Courier New", 22, QFont.Bold))
        self.value_label.setStyleSheet(f"color: {color}; border: none;")

        title_label = QLabel(title)
        title_label.setStyleSheet(
            f"color: {C['text_muted']}; font-size: 11px; border: none;"
        )
        layout.addWidget(self.value_label)
        layout.addWidget(title_label)

    def set_value(self, v: str):
        self.value_label.setText(v)


# ══════════════════════════════════════════════════════════════════════════════
# Main Window
# ══════════════════════════════════════════════════════════════════════════════

class AdminApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TalentBridge AI — Admin Console")
        self.setMinimumSize(1280, 800)
        self.resize(1400, 900)

        self.resume_data  = []    # list of dicts, one per resume row
        self.worker       = None  # ClassifyWorker instance
        self._load_thread = None  # ModelLoadThread instance

        self._apply_theme()
        self._build_ui()
        self._load_model_async()

    # ── Theme ──────────────────────────────────────────────────────────────────
    def _apply_theme(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {C['bg']};
                color: {C['text']};
                font-family: 'Segoe UI', 'SF Pro Display', sans-serif;
                font-size: 13px;
            }}
            QTableWidget {{
                background: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 8px;
                gridline-color: {C['border']};
                selection-background-color: {C['accent']};
                outline: none;
            }}
            QTableWidget::item {{
                padding: 6px 10px;
                border: none;
            }}
            QTableWidget::item:selected {{
                background: rgba(47,129,247,0.25);
                color: {C['text']};
            }}
            QHeaderView::section {{
                background: {C['surface2']};
                color: {C['text_muted']};
                border: none;
                border-bottom: 1px solid {C['border']};
                padding: 8px 10px;
                font-size: 11px;
                font-weight: bold;
                letter-spacing: 0.5px;
            }}
            QPushButton {{
                background: {C['surface2']};
                color: {C['text']};
                border: 1px solid {C['border']};
                border-radius: 6px;
                padding: 7px 16px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background: {C['accent']};
                border-color: {C['accent']};
                color: white;
            }}
            QPushButton:pressed {{ background: {C['accent_hover']}; }}
            QPushButton:disabled {{
                color: {C['text_dim']};
                border-color: {C['border']};
                background: {C['surface']};
            }}
            QPushButton#primary {{
                background: {C['accent']};
                border-color: {C['accent']};
                color: white;
                font-weight: bold;
            }}
            QPushButton#primary:hover {{ background: {C['accent_hover']}; }}
            QPushButton#danger {{
                background: rgba(248,81,73,0.15);
                border-color: {C['danger']};
                color: {C['danger']};
            }}
            QPushButton#danger:hover {{
                background: {C['danger']};
                color: white;
            }}
            QTextEdit {{
                background: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 8px;
                color: {C['text']};
                font-family: 'Courier New', monospace;
                font-size: 12px;
                padding: 10px;
            }}
            QComboBox {{
                background: {C['surface2']};
                border: 1px solid {C['border']};
                border-radius: 6px;
                padding: 5px 10px;
                color: {C['text']};
                min-width: 110px;
            }}
            QComboBox::drop-down {{ border: none; width: 20px; }}
            QComboBox QAbstractItemView {{
                background: {C['surface2']};
                border: 1px solid {C['border']};
                selection-background-color: {C['accent']};
                color: {C['text']};
            }}
            QProgressBar {{
                background: {C['surface2']};
                border: 1px solid {C['border']};
                border-radius: 4px;
                height: 6px;
                color: transparent;
            }}
            QProgressBar::chunk {{
                background: {C['accent']};
                border-radius: 4px;
            }}
            QScrollBar:vertical {{
                background: {C['surface']};
                width: 8px;
                border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: {C['border']};
                border-radius: 4px;
                min-height: 30px;
            }}
            QScrollBar::handle:vertical:hover {{ background: {C['text_muted']}; }}
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {{ height: 0; }}
            QSplitter::handle {{ background: {C['border']}; width: 1px; }}
            QStatusBar {{
                background: {C['surface']};
                border-top: 1px solid {C['border']};
                color: {C['text_muted']};
                font-size: 11px;
            }}
            QLabel#sectionTitle {{
                font-size: 15px;
                font-weight: bold;
                color: {C['text']};
            }}
            QLabel#muted {{
                color: {C['text_muted']};
                font-size: 12px;
            }}
        """)

    # ── Build UI ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_dashboard_page())   # index 0
        self.stack.addWidget(self._build_resumes_page())     # index 1
        root.addWidget(self.stack, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(160)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

        self.model_status = QLabel("⏳ Model loading...")
        self.model_status.setStyleSheet(
            f"color: {C['warning']}; font-size: 11px;"
        )
        self.status_bar.addPermanentWidget(self.model_status)
        self._status("Loading classifier model...")

    # ── Sidebar ────────────────────────────────────────────────────────────────
    def _build_sidebar(self):
        sidebar = QFrame()
        sidebar.setFixedWidth(200)
        sidebar.setStyleSheet(f"""
            QFrame {{
                background: {C['surface']};
                border-right: 1px solid {C['border']};
            }}
        """)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        logo_frame = QFrame()
        logo_frame.setFixedHeight(64)
        logo_frame.setStyleSheet(f"border-bottom: 1px solid {C['border']};")
        logo_layout = QHBoxLayout(logo_frame)
        logo = QLabel("⬡ TalentBridge")
        logo.setFont(QFont("Courier New", 13, QFont.Bold))
        logo.setStyleSheet(f"color: {C['accent']}; border: none;")
        logo_layout.addWidget(logo)
        layout.addWidget(logo_frame)

        nav_items = [("📊  Dashboard", 0), ("📄  Resumes", 1)]
        self.nav_buttons = []
        for label, idx in nav_items:
            btn = QPushButton(label)
            btn.setFixedHeight(44)
            btn.setCheckable(True)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent;
                    border: none;
                    border-radius: 0;
                    text-align: left;
                    padding-left: 20px;
                    font-size: 13px;
                    color: {C['text_muted']};
                }}
                QPushButton:hover {{
                    background: rgba(47,129,247,0.1);
                    color: {C['text']};
                }}
                QPushButton:checked {{
                    background: rgba(47,129,247,0.15);
                    color: {C['accent']};
                    border-left: 3px solid {C['accent']};
                    padding-left: 17px;
                }}
            """)
            btn.clicked.connect(lambda _, i=idx: self._nav(i))
            self.nav_buttons.append(btn)
            layout.addWidget(btn)

        self.nav_buttons[0].setChecked(True)
        layout.addStretch()

        ver = QLabel("v3.0.0 · Admin")
        ver.setStyleSheet(
            f"color: {C['text_dim']}; font-size: 10px; "
            "padding: 12px 20px; border: none;"
        )
        layout.addWidget(ver)
        return sidebar

    def _nav(self, index: int):
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == index)

    # ── Dashboard Page ─────────────────────────────────────────────────────────
    def _build_dashboard_page(self):
        page   = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(20)

        hdr = QLabel("Dashboard")
        hdr.setObjectName("sectionTitle")
        layout.addWidget(hdr)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        self.card_total      = StatCard("Total Resumes", "0", C["accent"])
        self.card_classified = StatCard("Classified",    "0", C["success"])
        self.card_shortlist  = StatCard("Shortlisted",   "0", C["warning"])
        self.card_rejected   = StatCard("Rejected",      "0", C["danger"])
        for card in [self.card_total, self.card_classified,
                     self.card_shortlist, self.card_rejected]:
            cards_row.addWidget(card)
        layout.addLayout(cards_row)

        chart_frame = QFrame()
        chart_frame.setStyleSheet(f"""
            QFrame {{
                background: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 8px;
            }}
        """)
        chart_layout = QVBoxLayout(chart_frame)
        chart_layout.setContentsMargins(16, 14, 16, 14)

        chart_title = QLabel("Category Distribution")
        chart_title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        chart_title.setStyleSheet(f"color: {C['text']}; border: none;")
        chart_layout.addWidget(chart_title)

        self.chart = BarChartWidget()
        chart_layout.addWidget(self.chart)
        layout.addWidget(chart_frame, 1)
        return page

    # ── Resumes Page ───────────────────────────────────────────────────────────
    def _build_resumes_page(self):
        page   = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        hdr_row = QHBoxLayout()
        hdr = QLabel("Resume Manager")
        hdr.setObjectName("sectionTitle")
        hdr_row.addWidget(hdr)
        hdr_row.addStretch()

        self.btn_add          = QPushButton("＋ Add Resumes")
        self.btn_classify     = QPushButton("⚡ Classify Selected")
        self.btn_classify_all = QPushButton("⚡ Classify All")
        self.btn_export       = QPushButton("↓ Export CSV")
        self.btn_clear        = QPushButton("✕ Clear")

        self.btn_add.setObjectName("primary")
        self.btn_clear.setObjectName("danger")

        for btn in [self.btn_add, self.btn_classify, self.btn_classify_all,
                    self.btn_export, self.btn_clear]:
            btn.setFixedHeight(34)
            hdr_row.addWidget(btn)
        layout.addLayout(hdr_row)

        self.classify_progress = QProgressBar()
        self.classify_progress.setVisible(False)
        self.classify_progress.setFixedHeight(6)
        layout.addWidget(self.classify_progress)

        splitter = QSplitter(Qt.Horizontal)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            "File", "Category", "Confidence",
            "#2 Match", "#3 Match", "Status", "Added",
        ])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 7):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet(
            self.table.styleSheet()
            + f"QTableWidget {{ alternate-background-color: {C['surface2']}; }}"
        )
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        splitter.addWidget(self.table)

        # Preview panel
        preview_frame = QFrame()
        preview_frame.setFixedWidth(320)
        preview_frame.setStyleSheet(f"""
            QFrame {{
                background: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 8px;
            }}
        """)
        prev_layout = QVBoxLayout(preview_frame)
        prev_layout.setContentsMargins(14, 14, 14, 14)
        prev_layout.setSpacing(10)

        self.preview_title = QLabel("Select a resume to preview")
        self.preview_title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.preview_title.setStyleSheet(f"color: {C['text']}; border: none;")
        self.preview_title.setWordWrap(True)

        self.preview_category = QLabel("")
        self.preview_category.setStyleSheet(
            f"color: {C['accent']}; font-size: 12px; border: none;"
        )

        status_row = QHBoxLayout()
        status_lbl = QLabel("Status:")
        status_lbl.setObjectName("muted")
        self.status_combo = QComboBox()
        self.status_combo.addItems(["Pending", "Shortlisted", "Rejected"])
        self.status_combo.currentTextChanged.connect(self._on_status_changed)
        status_row.addWidget(status_lbl)
        status_row.addWidget(self.status_combo)
        status_row.addStretch()

        self.preview_text = QTextEdit()
        self.preview_text.setReadOnly(True)
        self.preview_text.setPlaceholderText("Resume text will appear here...")

        prev_layout.addWidget(self.preview_title)
        prev_layout.addWidget(self.preview_category)
        prev_layout.addLayout(status_row)
        prev_layout.addWidget(self.preview_text, 1)
        splitter.addWidget(preview_frame)

        splitter.setSizes([860, 320])
        layout.addWidget(splitter, 1)

        self.btn_add.clicked.connect(self._add_resumes)
        self.btn_classify.clicked.connect(self._classify_selected)
        self.btn_classify_all.clicked.connect(self._classify_all)
        self.btn_export.clicked.connect(self._export_csv)
        self.btn_clear.clicked.connect(self._clear_all)
        return page

    # ── Load Model ─────────────────────────────────────────────────────────────
    def _load_model_async(self):
        self._load_thread = ModelLoadThread()
        self._load_thread.done.connect(self._on_model_loaded)
        self._load_thread.start()

    def _on_model_loaded(self, success: bool, error: str):
        if success:
            self.model_status.setText("✅ Model ready")
            self.model_status.setStyleSheet(
                f"color: {C['success']}; font-size: 11px;"
            )
            self._status("Model loaded. Add resumes to get started.")
        else:
            self.model_status.setText("❌ Model not found")
            self.model_status.setStyleSheet(
                f"color: {C['danger']}; font-size: 11px;"
            )
            self._status(
                f"Model error: {error} — "
                "Train the model first using train_classifier.ipynb"
            )

    # ── Add Resumes ────────────────────────────────────────────────────────────
    def _add_resumes(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Resume Files", str(UPLOADS_DIR),
            "Resume Files (*.pdf *.docx *.doc *.txt)",
        )
        if not paths:
            return

        added = 0
        for path in paths:
            if any(d["path"] == path for d in self.resume_data):
                continue
            row_data = {
                "path":        path,
                "filename":    Path(path).name,
                "predictions": None,
                "text":        "",
                "status":      "Pending",
                "added":       datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            self.resume_data.append(row_data)
            self._add_table_row(row_data)
            added += 1

        self._refresh_stats()
        self._status(
            f"Added {added} resume(s). Click 'Classify All' to run predictions."
        )

    def _add_table_row(self, data: dict):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setRowHeight(row, 38)
        self.table.setItem(row, 0, QTableWidgetItem(data["filename"]))
        self.table.setItem(row, 1, QTableWidgetItem("—"))
        self.table.setItem(row, 2, QTableWidgetItem("—"))
        self.table.setItem(row, 3, QTableWidgetItem("—"))
        self.table.setItem(row, 4, QTableWidgetItem("—"))
        self._set_status_cell(row, data["status"])
        self.table.setItem(row, 6, QTableWidgetItem(data["added"]))

    def _set_status_cell(self, row: int, status: str):
        item = QTableWidgetItem(status)
        if status == "Shortlisted":
            item.setForeground(QColor(C["shortlist_fg"]))
            item.setBackground(QColor(C["shortlist"]))
        elif status == "Rejected":
            item.setForeground(QColor(C["reject_fg"]))
            item.setBackground(QColor(C["reject"]))
        else:
            item.setForeground(QColor(C["pending_fg"]))
            item.setBackground(QColor(C["pending"]))
        self.table.setItem(row, 5, item)

    # ── Classify ───────────────────────────────────────────────────────────────
    def _classify_selected(self):
        rows = list({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            self._status("No rows selected.")
            return
        self._run_classify(rows)

    def _classify_all(self):
        self._run_classify(list(range(len(self.resume_data))))

    def _run_classify(self, row_indices: list):
        if not ModelLoader.get().loaded:
            QMessageBox.warning(
                self, "Model Not Ready",
                "The classifier model is not loaded.\n\n"
                "Train the model first using train_classifier.ipynb "
                "and copy the model/ folder here.",
            )
            return
        if self.worker and self.worker.isRunning():
            self._status("Classification already in progress...")
            return

        tasks = [(i, self.resume_data[i]["path"]) for i in row_indices]
        self.classify_progress.setVisible(True)
        self.classify_progress.setValue(0)
        self.btn_classify_all.setEnabled(False)
        self.btn_classify.setEnabled(False)

        self.worker = ClassifyWorker(tasks)
        self.worker.result.connect(self._on_classify_result)
        self.worker.error.connect(self._on_classify_error)
        self.worker.progress.connect(self.classify_progress.setValue)
        self.worker.finished.connect(self._on_classify_done)
        self.worker.start()
        self._status(f"Classifying {len(tasks)} resume(s)...")

    def _on_classify_result(self, row_idx: int, preds: list, text: str):
        self.resume_data[row_idx]["predictions"] = preds
        self.resume_data[row_idx]["text"]        = text

        top   = preds[0]
        sec   = preds[1] if len(preds) > 1 else {"category": "—", "confidence": 0}
        third = preds[2] if len(preds) > 2 else {"category": "—", "confidence": 0}

        self.table.item(row_idx, 1).setText(top["category"])
        self.table.item(row_idx, 2).setText(f"{top['confidence']}%")
        self.table.item(row_idx, 3).setText(
            f"{sec['category']} ({sec['confidence']}%)"
        )
        self.table.item(row_idx, 4).setText(
            f"{third['category']} ({third['confidence']}%)"
        )

        conf_item = self.table.item(row_idx, 2)
        if top["confidence"] >= 70:
            conf_item.setForeground(QColor(C["success"]))
        elif top["confidence"] >= 40:
            conf_item.setForeground(QColor(C["warning"]))
        else:
            conf_item.setForeground(QColor(C["danger"]))

        self._refresh_stats()

    def _on_classify_error(self, row_idx: int, error: str):
        self.table.item(row_idx, 1).setText("Error")
        self.table.item(row_idx, 1).setForeground(QColor(C["danger"]))
        self._status(f"Error on row {row_idx + 1}: {error}")

    def _on_classify_done(self):
        self.classify_progress.setVisible(False)
        self.btn_classify_all.setEnabled(True)
        self.btn_classify.setEnabled(True)
        classified = sum(1 for d in self.resume_data if d["predictions"])
        self._status(
            f"Done. {classified}/{len(self.resume_data)} resumes classified."
        )

    # ── Row Selection → Preview ────────────────────────────────────────────────
    def _on_row_selected(self):
        rows = list({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            return
        data = self.resume_data[rows[0]]

        self.preview_title.setText(data["filename"])

        if data["predictions"]:
            top = data["predictions"][0]
            self.preview_category.setText(
                f"🎯 {top['category']}  ·  {top['confidence']}% confidence"
            )
        else:
            self.preview_category.setText("Not classified yet")

        self.preview_text.setPlainText(
            data["text"] if data["text"]
            else "Resume text will appear here after classification."
        )

        self.status_combo.blockSignals(True)
        self.status_combo.setCurrentText(data["status"])
        self.status_combo.blockSignals(False)

    def _on_status_changed(self, new_status: str):
        rows = list({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            return
        row_idx = rows[0]
        self.resume_data[row_idx]["status"] = new_status
        self._set_status_cell(row_idx, new_status)
        self._refresh_stats()

    # ── Export CSV ─────────────────────────────────────────────────────────────
    def _export_csv(self):
        if not self.resume_data:
            self._status("No data to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", "talentbridge_results.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Filename", "Top Category", "Confidence",
                "2nd Match", "3rd Match", "Status", "Added",
            ])
            for data in self.resume_data:
                preds = data["predictions"] or []
                top   = preds[0] if preds else {}
                sec   = preds[1] if len(preds) > 1 else {}
                third = preds[2] if len(preds) > 2 else {}
                writer.writerow([
                    data["filename"],
                    top.get("category", "—"),
                    f"{top.get('confidence', '—')}%",
                    f"{sec.get('category','—')} ({sec.get('confidence','—')}%)",
                    f"{third.get('category','—')} ({third.get('confidence','—')}%)",
                    data["status"],
                    data["added"],
                ])
        self._status(f"Exported {len(self.resume_data)} records to {path}")

    # ── Clear Table ────────────────────────────────────────────────────────────
    def _clear_all(self):
        if not self.resume_data:
            return
        reply = QMessageBox.question(
            self, "Confirm Clear",
            "Remove all resumes from the table?\n(Files on disk are not deleted)",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.resume_data.clear()
            self.table.setRowCount(0)
            self.preview_title.setText("Select a resume to preview")
            self.preview_category.setText("")
            self.preview_text.clear()
            self._refresh_stats()
            self._status("Table cleared.")

    # ── Refresh Stats + Chart ──────────────────────────────────────────────────
    def _refresh_stats(self):
        total      = len(self.resume_data)
        classified = sum(1 for d in self.resume_data if d["predictions"])
        shortlist  = sum(1 for d in self.resume_data if d["status"] == "Shortlisted")
        rejected   = sum(1 for d in self.resume_data if d["status"] == "Rejected")

        self.card_total.set_value(str(total))
        self.card_classified.set_value(str(classified))
        self.card_shortlist.set_value(str(shortlist))
        self.card_rejected.set_value(str(rejected))

        counts = {}
        for d in self.resume_data:
            if d["predictions"]:
                cat = d["predictions"][0]["category"]
                counts[cat] = counts.get(cat, 0) + 1
        self.chart.set_data(counts)

    # ── Status Bar Helper ──────────────────────────────────────────────────────
    def _status(self, msg: str):
        self.status_bar.showMessage(f"  {msg}")

    # ── Clean Shutdown ─────────────────────────────────────────────────────────
    def closeEvent(self, event):
        """
        Cleanly stop all running threads before the window closes.
        Fixes: QThread: Destroyed while thread '' is still running
        """
        # Stop classify worker
        if self.worker and self.worker.isRunning():
            self.worker.stop()       # set _is_running = False → loop exits
            self.worker.quit()       # ask Qt event loop to stop
            self.worker.wait(3000)   # wait up to 3 seconds
            if self.worker.isRunning():
                self.worker.terminate()
                self.worker.wait()

        # Stop model load thread
        if self._load_thread and self._load_thread.isRunning():
            self._load_thread.quit()
            self._load_thread.wait(3000)
            if self._load_thread.isRunning():
                self._load_thread.terminate()
                self._load_thread.wait()

        event.accept()


# ══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("TalentBridge AI Admin")
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window,          QColor(C["bg"]))
    palette.setColor(QPalette.WindowText,      QColor(C["text"]))
    palette.setColor(QPalette.Base,            QColor(C["surface"]))
    palette.setColor(QPalette.AlternateBase,   QColor(C["surface2"]))
    palette.setColor(QPalette.Text,            QColor(C["text"]))
    palette.setColor(QPalette.Button,          QColor(C["surface2"]))
    palette.setColor(QPalette.ButtonText,      QColor(C["text"]))
    palette.setColor(QPalette.Highlight,       QColor(C["accent"]))
    palette.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(palette)

    window = AdminApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()