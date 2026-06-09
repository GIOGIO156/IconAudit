from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
from typing import Iterable

from PIL import Image
from PIL.ImageQt import ImageQt
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QSpinBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .analysis import (
    AnalysisResult,
    Status,
    analyze_batch,
    analyze_image,
    crop_subject_batch,
    export_split_components,
    is_supported_image,
    load_image,
    remove_background_batch,
    fit_image_batch,
)


PASS_COLOR = QColor("#10B981")
WARNING_COLOR = QColor("#F59E0B")
FAIL_COLOR = QColor("#EF4444")
NEUTRAL_COLOR = QColor("#64748B")
CANVAS_CENTER_COLOR = QColor("#EF4444")
GEOMETRY_CENTER_COLOR = QColor("#F59E0B")
VISUAL_CENTER_COLOR = QColor("#06B6D4")
BBOX_COLOR = QColor("#22C55E")
BACKGROUND_DARK = QColor("#0F172A")
BACKGROUND_LIGHT = QColor("#F8FAFC")
CARD_BORDER = QColor("#CBD5E1")


@dataclass(slots=True)
class FileEntry:
    path: Path
    result: AnalysisResult | None = None


class AnnotatedPreview(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 420)
        self._pixmap: QPixmap | None = None
        self._image_size: tuple[int, int] | None = None
        self._result: AnalysisResult | None = None
        self._title: str = 'No image loaded'

    def set_content(self, path: Path | None, result: AnalysisResult | None) -> None:
        self._result = result
        if path is None or not path.exists():
            self._pixmap = None
            self._image_size = None
            self._title = 'No image loaded'
            self.update()
            return

        try:
            image, _ = load_image(path)
            self._pixmap = _pil_to_pixmap(image)
            self._image_size = image.size
            self._title = path.name
        except Exception:
            self._pixmap = QPixmap(str(path))
            if self._pixmap.isNull():
                self._image_size = None
                self._title = path.name
            else:
                self._image_size = (self._pixmap.width(), self._pixmap.height())
                self._title = path.name
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._paint_checkerboard(painter)

        draw_area = self.rect().adjusted(20, 44, -20, -20)
        painter.setPen(QColor('#1F2937'))
        painter.drawText(22, 28, self._title)

        if self._pixmap is None or self._pixmap.isNull() or self._image_size is None:
            painter.setPen(QColor('#94A3B8'))
            painter.drawText(draw_area, Qt.AlignmentFlag.AlignCenter, 'Select a PNG or SVG file to preview')
            self._paint_frame(painter)
            return

        source_w, source_h = self._image_size
        scale = min(draw_area.width() / source_w, draw_area.height() / source_h)
        scale = max(scale, 0.01)
        render_w = int(round(source_w * scale))
        render_h = int(round(source_h * scale))
        render_x = draw_area.x() + (draw_area.width() - render_w) // 2
        render_y = draw_area.y() + (draw_area.height() - render_h) // 2
        render_rect = (render_x, render_y, render_w, render_h)

        painter.drawPixmap(render_x, render_y, self._pixmap.scaled(
            QSize(render_w, render_h),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

        self._paint_frame(painter)
        self._paint_annotations(painter, render_rect)

    def _paint_checkerboard(self, painter: QPainter) -> None:
        tile = 18
        light = QColor('#E5E7EB')
        dark = QColor('#CBD5E1')
        for y in range(0, self.height(), tile):
            for x in range(0, self.width(), tile):
                painter.fillRect(x, y, tile, tile, light if ((x // tile + y // tile) % 2 == 0) else dark)

    def _paint_frame(self, painter: QPainter) -> None:
        painter.setPen(QColor('#94A3B8'))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 18, 18)

    def _paint_annotations(self, painter: QPainter, render_rect: tuple[int, int, int, int]) -> None:
        if self._result is None or self._result.bbox is None or self._image_size is None:
            return

        x, y, w, h = render_rect
        source_w, source_h = self._image_size
        scale_x = w / source_w
        scale_y = h / source_h

        bbox = self._result.bbox
        bbox_rect = (
            x + bbox.left * scale_x,
            y + bbox.top * scale_y,
            bbox.width * scale_x,
            bbox.height * scale_y,
        )

        canvas_cx = x + w / 2.0
        canvas_cy = y + h / 2.0
        geometry_cx = x + (bbox.left + bbox.right) / 2.0 * scale_x
        geometry_cy = y + (bbox.top + bbox.bottom) / 2.0 * scale_y
        visual_cx = x + self._result.visual_center.x * scale_x if self._result.visual_center else canvas_cx
        visual_cy = y + self._result.visual_center.y * scale_y if self._result.visual_center else canvas_cy

        painter.save()
        painter.setPen(QPen(BBOX_COLOR, 2))
        painter.drawRect(int(round(bbox_rect[0])), int(round(bbox_rect[1])), int(round(bbox_rect[2])), int(round(bbox_rect[3])))
        self._draw_crosshair(painter, canvas_cx, canvas_cy, CANVAS_CENTER_COLOR, 'Canvas Center')
        self._draw_crosshair(painter, geometry_cx, geometry_cy, GEOMETRY_CENTER_COLOR, 'BBox Center')
        self._draw_crosshair(painter, visual_cx, visual_cy, VISUAL_CENTER_COLOR, 'Visual Center')
        self._draw_legend(painter)
        painter.restore()

    def _draw_crosshair(self, painter: QPainter, cx: float, cy: float, color: QColor, label: str) -> None:
        painter.setPen(QPen(color, 2))
        painter.drawLine(int(round(cx - 10)), int(round(cy)), int(round(cx + 10)), int(round(cy)))
        painter.drawLine(int(round(cx)), int(round(cy - 10)), int(round(cx)), int(round(cy + 10)))
        painter.setBrush(color)
        painter.drawEllipse(int(round(cx - 3)), int(round(cy - 3)), 6, 6)
        painter.setPen(color)
        painter.drawText(int(round(cx + 12)), int(round(cy - 6)), label)

    def _draw_legend(self, painter: QPainter) -> None:
        legend = [
            ('BBox', BBOX_COLOR),
            ('Canvas', CANVAS_CENTER_COLOR),
            ('Geometry', GEOMETRY_CENTER_COLOR),
            ('Visual', VISUAL_CENTER_COLOR),
        ]
        x = 24
        y = self.height() - 24
        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        for text, color in legend:
            painter.setPen(color)
            painter.setBrush(color)
            painter.drawEllipse(x, y - 10, 8, 8)
            painter.setPen(QColor('#0F172A'))
            painter.drawText(x + 12, y - 2, text)
            x += 86


class ResultPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(360)
        self.path_label = QLabel('No file selected')
        self.canvas_label = QLabel('-')
        self.transparency_label = QLabel('-')
        self.geometry_label = QLabel('-')
        self.visual_label = QLabel('-')
        self.occupancy_label = QLabel('-')
        self.score_label = QLabel('-')
        self.grade_label = QLabel('-')
        self.batch_label = QLabel('-')
        self.suggestions_label = QLabel('-')
        self.notes_label = QLabel('-')
        self.warning_label = QLabel('-')

        for label in [
            self.path_label,
            self.canvas_label,
            self.transparency_label,
            self.geometry_label,
            self.visual_label,
            self.occupancy_label,
            self.score_label,
            self.grade_label,
            self.batch_label,
            self.suggestions_label,
            self.notes_label,
            self.warning_label,
        ]:
            label.setWordWrap(True)

        self.path_label.setStyleSheet('font-size: 16px; font-weight: 700; color: #0F172A;')
        self.score_label.setStyleSheet('font-size: 24px; font-weight: 800;')
        self.grade_label.setStyleSheet('font-size: 20px; font-weight: 800;')

        layout = QVBoxLayout(self)
        title = QLabel('Analysis Result')
        title.setStyleSheet('font-size: 18px; font-weight: 800; color: #0F172A;')
        layout.addWidget(title)
        layout.addWidget(self.path_label)

        card = QFrame()
        card.setObjectName('ResultCard')
        form = QFormLayout(card)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.addRow('Canvas', self.canvas_label)
        form.addRow('Transparency', self.transparency_label)
        form.addRow('Geometry Center', self.geometry_label)
        form.addRow('Visual Center', self.visual_label)
        form.addRow('Occupancy', self.occupancy_label)
        form.addRow('Score', self.score_label)
        form.addRow('Grade', self.grade_label)
        form.addRow('Batch', self.batch_label)
        form.addRow('Suggestions', self.suggestions_label)
        form.addRow('Notes', self.notes_label)
        form.addRow('Warnings', self.warning_label)
        layout.addWidget(card)
        layout.addStretch(1)

        card.setStyleSheet(
            '#ResultCard { background: white; border: 1px solid #CBD5E1; border-radius: 16px; padding: 12px; }'
        )

    def show_result(self, result: AnalysisResult | None) -> None:
        if result is None:
            self.path_label.setText('No file selected')
            self.canvas_label.setText('-')
            self.transparency_label.setText('-')
            self.geometry_label.setText('-')
            self.visual_label.setText('-')
            self.occupancy_label.setText('-')
            self.score_label.setText('-')
            self.grade_label.setText('-')
            self.batch_label.setText('-')
            self.suggestions_label.setText('-')
            self.notes_label.setText('-')
            self.warning_label.setText('-')
            return

        self.path_label.setText(result.path.name)
        self.canvas_label.setText(f'{result.canvas_width} x {result.canvas_height}')
        self.transparency_label.setText(self._format_metric(result.transparency_status, f'透明像素占比 {result.transparency_percent:.1f}% | Alpha {"Yes" if result.has_alpha_channel else "No"} | Edge {"Yes" if result.edge_transparent else "No"}'))
        self.geometry_label.setText(self._format_metric(result.geometry_status, f'dx {result.geometry_dx:+.1f}px, dy {result.geometry_dy:+.1f}px'))
        self.visual_label.setText(self._format_metric(result.visual_status, f'dx {result.visual_dx:+.1f}px, dy {result.visual_dy:+.1f}px'))
        self.occupancy_label.setText(self._format_metric(result.occupancy_status, f'{result.occupancy * 100:.1f}%'))
        self.score_label.setText(str(result.score))
        self.grade_label.setText(result.grade)
        self.batch_label.setText(self._format_batch(result))
        self.suggestions_label.setText('\n'.join(result.suggestions) if result.suggestions else '-')
        self.notes_label.setText(' | '.join(result.notes) if result.notes else '-')
        self.warning_label.setText('尺寸异常：偏离批量平均值' if result.occupancy_outlier else '-')

    def _format_metric(self, status: Status, content: str) -> str:
        color = _status_color(status)
        return f'<span style="color:{color}; font-weight:700;">{status.value}</span>  <span style="color:#1F2937;">{content}</span>'

    def _format_batch(self, result: AnalysisResult) -> str:
        if result.batch_mean_occupancy is None:
            return '-'
        return f'mean {result.batch_mean_occupancy * 100:.1f}% | std {result.batch_std_occupancy * 100:.2f}%'


class IconAuditWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle('IconAudit')
        self.resize(1760, 1020)
        self.setMinimumSize(1380, 860)
        self._entries: list[FileEntry] = []
        self._current_path: Path | None = None
        self._build_ui()
        self._apply_styles()

    def _build_ui(self) -> None:
        toolbar = QToolBar('Actions')
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        add_files_action = QAction('Add Files', self)
        add_files_action.triggered.connect(self.add_files)
        toolbar.addAction(add_files_action)

        add_folder_action = QAction('Add Folder', self)
        add_folder_action.triggered.connect(self.add_folder)
        toolbar.addAction(add_folder_action)

        select_all_action = QAction('Select All', self)
        select_all_action.setShortcut(QKeySequence.StandardKey.SelectAll)
        select_all_action.triggered.connect(self.select_all_files)
        toolbar.addAction(select_all_action)

        analyze_selected_action = QAction('Analyze Selected', self)
        analyze_selected_action.triggered.connect(self.analyze_selected)
        toolbar.addAction(analyze_selected_action)

        analyze_all_action = QAction('Analyze All', self)
        analyze_all_action.triggered.connect(self.analyze_all)
        toolbar.addAction(analyze_all_action)

        crop_selected_action = QAction('Crop Selected', self)
        crop_selected_action.triggered.connect(self.crop_selected)
        toolbar.addAction(crop_selected_action)

        remove_background_action = QAction('Remove Background Selected', self)
        remove_background_action.triggered.connect(self.remove_background_selected)
        toolbar.addAction(remove_background_action)

        split_selected_action = QAction('Split Selected', self)
        split_selected_action.triggered.connect(self.split_selected)
        toolbar.addAction(split_selected_action)

        export_csv_action = QAction('Export CSV', self)
        export_csv_action.triggered.connect(self.export_csv)
        toolbar.addAction(export_csv_action)

        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root_layout.addWidget(splitter, 1)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_title = QLabel('Files')
        left_title.setStyleSheet('font-size: 18px; font-weight: 800; color: #0F172A;')
        left_layout.addWidget(left_title)

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText('Filter by filename or path')
        self.filter_edit.textChanged.connect(self._apply_filter)
        left_layout.addWidget(self.filter_edit)

        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.currentItemChanged.connect(self._on_current_item_changed)
        left_layout.addWidget(self.file_list, 1)

        button_row_1 = QHBoxLayout()
        self.select_all_button = QPushButton('Select All')
        self.select_all_button.clicked.connect(self.select_all_files)
        self.remove_button = QPushButton('Remove')
        self.remove_button.clicked.connect(self.remove_selected)
        button_row_1.addWidget(self.select_all_button)
        button_row_1.addWidget(self.remove_button)
        left_layout.addLayout(button_row_1)

        button_row_2 = QHBoxLayout()
        self.analyze_selected_button = QPushButton('Analyze Selected')
        self.analyze_selected_button.clicked.connect(self.analyze_selected)
        self.crop_selected_button = QPushButton('Crop Selected')
        self.crop_selected_button.clicked.connect(self.crop_selected)
        button_row_2.addWidget(self.analyze_selected_button)
        button_row_2.addWidget(self.crop_selected_button)
        left_layout.addLayout(button_row_2)

        button_row_3 = QHBoxLayout()
        self.remove_background_button = QPushButton('Remove Background')
        self.remove_background_button.clicked.connect(self.remove_background_selected)
        self.split_selected_button_left = QPushButton('Split Selected')
        self.split_selected_button_left.clicked.connect(self.split_selected)
        button_row_3.addWidget(self.remove_background_button)
        button_row_3.addWidget(self.split_selected_button_left)
        left_layout.addLayout(button_row_3)

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_title = QLabel('Preview')
        center_title.setStyleSheet('font-size: 18px; font-weight: 800; color: #0F172A;')
        center_layout.addWidget(center_title)
        self.preview = AnnotatedPreview()
        center_layout.addWidget(self.preview, 1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_title = QLabel('Analysis Result')
        right_title.setStyleSheet('font-size: 18px; font-weight: 800; color: #0F172A;')
        right_layout.addWidget(right_title)

        settings_card = QFrame()
        settings_card.setObjectName('SettingsCard')
        settings_form = QFormLayout(settings_card)
        self.crop_padding_spin = QSpinBox()
        self.crop_padding_spin.setRange(0, 64)
        self.crop_padding_spin.setValue(0)
        settings_form.addRow('Crop padding', self.crop_padding_spin)

        self.output_width_spin = QSpinBox()
        self.output_width_spin.setRange(1, 4096)
        self.output_width_spin.setValue(256)
        settings_form.addRow('Output width', self.output_width_spin)

        self.output_height_spin = QSpinBox()
        self.output_height_spin.setRange(1, 4096)
        self.output_height_spin.setValue(256)
        settings_form.addRow('Output height', self.output_height_spin)

        self.split_padding_spin = QSpinBox()
        self.split_padding_spin.setRange(0, 64)
        self.split_padding_spin.setValue(0)
        settings_form.addRow('Split padding', self.split_padding_spin)

        self.split_bridge_spin = QSpinBox()
        self.split_bridge_spin.setRange(0, 24)
        self.split_bridge_spin.setValue(3)
        settings_form.addRow('Split bridge radius', self.split_bridge_spin)

        self.split_min_area_spin = QSpinBox()
        self.split_min_area_spin.setRange(1, 10000)
        self.split_min_area_spin.setValue(32)
        settings_form.addRow('Split min area', self.split_min_area_spin)

        self.output_folder_edit = QLineEdit()
        self.output_folder_edit.setPlaceholderText('Optional output folder')
        self.output_folder_button = QPushButton('Browse')
        self.output_folder_button.clicked.connect(self.choose_output_folder)
        folder_row = QWidget()
        folder_row_layout = QHBoxLayout(folder_row)
        folder_row_layout.setContentsMargins(0, 0, 0, 0)
        folder_row_layout.addWidget(self.output_folder_edit, 1)
        folder_row_layout.addWidget(self.output_folder_button)
        settings_form.addRow('Output folder', folder_row)
        right_layout.addWidget(settings_card)

        self.result_panel = ResultPanel()
        right_layout.addWidget(self.result_panel, 1)

        metric_row = QHBoxLayout()
        self.crop_bottom_button = QPushButton('Crop Selected')
        self.crop_bottom_button.clicked.connect(self.crop_selected)
        self.fit_canvas_button = QPushButton('Fit to Target Canvas')
        self.fit_canvas_button.clicked.connect(self.fit_selected)
        self.remove_background_bottom_button = QPushButton('Remove Background')
        self.remove_background_bottom_button.clicked.connect(self.remove_background_selected)
        self.split_selected_button = QPushButton('Split Selected')
        self.split_selected_button.clicked.connect(self.split_selected)
        self.export_csv_button = QPushButton('Export CSV')
        self.export_csv_button.clicked.connect(self.export_csv)
        metric_row.addWidget(self.crop_bottom_button)
        metric_row.addWidget(self.fit_canvas_button)
        metric_row.addWidget(self.remove_background_bottom_button)
        metric_row.addWidget(self.split_selected_button)
        metric_row.addWidget(self.export_csv_button)
        right_layout.addLayout(metric_row)

        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([360, 820, 520])

        self.statusBar().showMessage('Ready')

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            f'''
            QMainWindow {{ background: {BACKGROUND_LIGHT.name()}; }}
            QListWidget {{ background: white; border: 1px solid {CARD_BORDER.name()}; border-radius: 12px; }}
            QListWidget::item {{ padding: 8px 10px; margin: 2px; border-radius: 8px; }}
            QListWidget::item:selected {{ background: #2563EB; color: #FFFFFF; }}
            QLineEdit {{ background: white; border: 1px solid {CARD_BORDER.name()}; border-radius: 10px; padding: 8px 10px; }}
            QPushButton {{ background: {BACKGROUND_DARK.name()}; color: white; border: none; border-radius: 10px; padding: 9px 14px; font-weight: 700; }}
            QPushButton:hover {{ background: #1E293B; }}
            QToolBar {{ background: transparent; spacing: 8px; border: none; }}
            QToolButton {{ background: white; border: 1px solid {CARD_BORDER.name()}; border-radius: 8px; padding: 6px 10px; }}
            QFrame#SettingsCard {{ background: white; border: 1px solid {CARD_BORDER.name()}; border-radius: 16px; padding: 10px; }}
            QDoubleSpinBox {{ background: white; border: 1px solid {CARD_BORDER.name()}; border-radius: 8px; padding: 4px 8px; }}
            '''
        )

    def add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, 'Select PNG or SVG files', '', 'Images (*.png *.svg)')
        if not files:
            return
        self._add_paths(Path(name) for name in files)

    def add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, 'Select icon folder')
        if not folder:
            return
        folder_path = Path(folder)
        paths = [path for path in folder_path.rglob('*') if path.is_file() and is_supported_image(path)]
        self._add_paths(paths)

    def choose_output_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, 'Select output folder for fixed PNG files')
        if folder:
            self.output_folder_edit.setText(folder)

    def _output_canvas_size(self) -> tuple[int, int]:
        return (self.output_width_spin.value(), self.output_height_spin.value())

    def _add_paths(self, paths: Iterable[Path]) -> None:
        added = 0
        for path in paths:
            resolved = path.resolve()
            if any(entry.path == resolved for entry in self._entries):
                continue
            entry = FileEntry(path=resolved)
            self._entries.append(entry)
            item = QListWidgetItem(resolved.name)
            item.setData(Qt.ItemDataRole.UserRole, str(resolved))
            self.file_list.addItem(item)
            added += 1
        self._refresh_all_item_styles()
        if self.file_list.currentItem() is None and self.file_list.count() > 0:
            self.file_list.setCurrentRow(0)
        self.statusBar().showMessage(f'Added {added} file(s)')

    def select_all_files(self) -> None:
        self.file_list.selectAll()

    def remove_selected(self) -> None:
        selected_items = list(self.file_list.selectedItems())
        if not selected_items:
            return
        removed_paths = {Path(item.data(Qt.ItemDataRole.UserRole)).resolve() for item in selected_items}
        self._entries = [entry for entry in self._entries if entry.path not in removed_paths]
        for item in selected_items:
            row = self.file_list.row(item)
            self.file_list.takeItem(row)
        self._refresh_all_item_styles()
        self._refresh_current_view()

    def analyze_selected(self) -> None:
        entries = self._selected_entries()
        if not entries:
            QMessageBox.information(self, 'IconAudit', 'Please select at least one file.')
            return
        self._analyze_entries(entries)

    def analyze_all(self) -> None:
        if not self._entries:
            QMessageBox.information(self, 'IconAudit', 'Please add PNG or SVG files first.')
            return
        self._analyze_entries(self._entries)

    def crop_selected(self) -> None:
        entries = self._selected_entries()
        if not entries:
            QMessageBox.information(self, 'IconAudit', 'Please select at least one file.')
            return

        output_folder_text = self.output_folder_edit.text().strip()
        if output_folder_text:
            output_folder = Path(output_folder_text)
        else:
            folder = QFileDialog.getExistingDirectory(self, 'Select output folder for fixed PNG files')
            if not folder:
                return
            output_folder = Path(folder)

        output_folder.mkdir(parents=True, exist_ok=True)
        crop_padding = self.crop_padding_spin.value()
        target_canvas_size = self._output_canvas_size()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            exported = crop_subject_batch(
                [entry.path for entry in entries],
                output_folder,
                padding=crop_padding,
                target_canvas_size=target_canvas_size,
            )
        finally:
            QApplication.restoreOverrideCursor()
        self._on_export_finished('Crop', len(exported), output_folder)

    def fit_selected(self) -> None:
        entries = self._selected_entries()
        if not entries:
            QMessageBox.information(self, 'IconAudit', 'Please select at least one file.')
            return

        output_folder_text = self.output_folder_edit.text().strip()
        if output_folder_text:
            output_folder = Path(output_folder_text)
        else:
            folder = QFileDialog.getExistingDirectory(self, 'Select output folder for fitted PNG files')
            if not folder:
                return
            output_folder = Path(folder)

        target_canvas_size = self._output_canvas_size()
        output_folder.mkdir(parents=True, exist_ok=True)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            exported = fit_image_batch([entry.path for entry in entries], output_folder, target_canvas_size=target_canvas_size)
        finally:
            QApplication.restoreOverrideCursor()
        self._on_export_finished('Fit to Target Canvas', len(exported), output_folder)

    def remove_background_selected(self) -> None:
        entries = self._selected_entries()
        if not entries:
            QMessageBox.information(self, 'IconAudit', 'Please select at least one file.')
            return

        output_folder_text = self.output_folder_edit.text().strip()
        if output_folder_text:
            output_folder = Path(output_folder_text)
        else:
            folder = QFileDialog.getExistingDirectory(self, 'Select output folder for background removed PNG files')
            if not folder:
                return
            output_folder = Path(folder)

        output_folder.mkdir(parents=True, exist_ok=True)
        target_canvas_size = self._output_canvas_size()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            exported = remove_background_batch(
                [entry.path for entry in entries],
                output_folder,
                target_canvas_size=target_canvas_size,
            )
        finally:
            QApplication.restoreOverrideCursor()
        self._on_export_finished('Remove Background', len(exported), output_folder)

    def split_selected(self) -> None:
        entries = self._selected_entries()
        if not entries:
            QMessageBox.information(self, 'IconAudit', 'Please select at least one file.')
            return

        output_folder_text = self.output_folder_edit.text().strip()
        if output_folder_text:
            output_folder = Path(output_folder_text)
        else:
            folder = QFileDialog.getExistingDirectory(self, 'Select output folder for split PNG files')
            if not folder:
                return
            output_folder = Path(folder)

        padding = self.split_padding_spin.value()
        bridge_radius = self.split_bridge_spin.value()
        min_area = self.split_min_area_spin.value()
        target_canvas_size = self._output_canvas_size()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            exported_count = self._split_selected_entries(
                entries,
                output_folder,
                min_area,
                padding,
                bridge_radius,
                target_canvas_size,
            )
        finally:
            QApplication.restoreOverrideCursor()
        self._on_export_finished('Split', exported_count, output_folder)

    def export_csv(self) -> None:
        analyzed = [entry.result for entry in self._entries if entry.result is not None]
        if not analyzed:
            QMessageBox.information(self, 'IconAudit', 'Run analysis before exporting CSV.')
            return
        file_path, _ = QFileDialog.getSaveFileName(self, 'Save CSV report', 'icon_audit_report.csv', 'CSV Files (*.csv)')
        if not file_path:
            return
        with open(file_path, 'w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.writer(handle)
            writer.writerow([
                'file',
                'format',
                'canvas_width',
                'canvas_height',
                'transparency_status',
                'transparency_percent',
                'geometry_status',
                'geometry_dx',
                'geometry_dy',
                'visual_status',
                'visual_dx',
                'visual_dy',
                'occupancy_status',
                'occupancy',
                'score',
                'grade',
                'batch_mean_occupancy',
                'batch_std_occupancy',
                'occupancy_outlier',
                'suggestions',
            ])
            for result in analyzed:
                writer.writerow([
                    str(result.path),
                    result.format_name,
                    result.canvas_width,
                    result.canvas_height,
                    result.transparency_status.value,
                    f'{result.transparency_percent:.2f}',
                    result.geometry_status.value,
                    f'{result.geometry_dx:.2f}' if result.geometry_dx is not None else '',
                    f'{result.geometry_dy:.2f}' if result.geometry_dy is not None else '',
                    result.visual_status.value,
                    f'{result.visual_dx:.2f}' if result.visual_dx is not None else '',
                    f'{result.visual_dy:.2f}' if result.visual_dy is not None else '',
                    result.occupancy_status.value,
                    f'{result.occupancy * 100:.2f}' if result.occupancy is not None else '',
                    result.score,
                    result.grade,
                    f'{result.batch_mean_occupancy * 100:.2f}' if result.batch_mean_occupancy is not None else '',
                    f'{result.batch_std_occupancy * 100:.2f}' if result.batch_std_occupancy is not None else '',
                    'Yes' if result.occupancy_outlier else 'No',
                    ' | '.join(result.suggestions),
                ])
        self.statusBar().showMessage(f'CSV exported to {file_path}')
        QMessageBox.information(self, 'IconAudit', f'CSV exported to:\n{file_path}')

    def _selected_entries(self) -> list[FileEntry]:
        selected_items = self.file_list.selectedItems()
        if not selected_items:
            current_item = self.file_list.currentItem()
            if current_item is None:
                return []
            selected_items = [current_item]
        selected_paths = {Path(item.data(Qt.ItemDataRole.UserRole)).resolve() for item in selected_items}
        return [entry for entry in self._entries if entry.path in selected_paths]

    def _split_selected_entries(
        self,
        entries: list[FileEntry],
        output_folder: Path,
        min_area: int,
        padding: int,
        bridge_radius: int,
        target_canvas_size: tuple[int, int],
    ) -> int:
        exported_count = 0
        for entry in entries:
            component_folder = output_folder / entry.path.stem
            exported = export_split_components(
                entry.path,
                component_folder,
                min_area=min_area,
                padding=padding,
                bridge_radius=bridge_radius,
                target_canvas_size=target_canvas_size,
            )
            exported_count += len(exported)
        return exported_count

    def _on_export_finished(self, action_name: str, exported_count: int, output_folder: Path) -> None:
        self.statusBar().showMessage(f'{action_name} completed: {exported_count} file(s) into {output_folder}')
        QMessageBox.information(self, 'IconAudit', f'{action_name} completed: {exported_count} file(s).')

    def _analyze_entries(self, entries: list[FileEntry]) -> None:
        paths = [entry.path for entry in entries]
        results, summary = analyze_batch(paths)
        result_map = {result.path.resolve(): result for result in results}
        for entry in self._entries:
            if entry.path in result_map:
                entry.result = result_map[entry.path]
        self._refresh_all_item_styles()
        self._refresh_current_view()
        self._apply_batch_summary(summary)
        self.statusBar().showMessage(f'Analyzed {len(results)} file(s)')

    def _apply_batch_summary(self, summary) -> None:
        if summary is None:
            return
        selected = self._selected_entries()
        if selected:
            for entry in selected:
                if entry.result is not None:
                    entry.result.batch_mean_occupancy = summary.mean_occupancy
                    entry.result.batch_std_occupancy = summary.std_occupancy
                    entry.result.occupancy_outlier = entry.path in summary.outlier_paths

    def _refresh_all_item_styles(self) -> None:
        for index in range(self.file_list.count()):
            item = self.file_list.item(index)
            path = Path(item.data(Qt.ItemDataRole.UserRole)).resolve()
            entry = next((entry for entry in self._entries if entry.path == path), None)
            if entry is None or entry.result is None:
                item.setBackground(QColor('white'))
                item.setForeground(QColor('#0F172A'))
                item.setText(path.name)
                continue
            self._style_result_item(item, entry.result)

    def _style_result_item(self, item: QListWidgetItem, result: AnalysisResult) -> None:
        worst = _worst_status([result.transparency_status, result.geometry_status, result.visual_status, result.occupancy_status])
        if result.grade == 'A':
            background = QColor('#DCFCE7')
        elif result.grade == 'B':
            background = QColor('#E0F2FE')
        elif result.grade == 'C':
            background = QColor('#FEF3C7')
        else:
            background = QColor('#FEE2E2')
        if result.occupancy_outlier:
            background = QColor('#EDE9FE')
        item.setBackground(background)
        item.setForeground(QColor('#0F172A'))
        badge = f'[{result.grade}]'
        if worst == Status.FAIL:
            badge = f'[FAIL {result.grade}]'
        elif worst == Status.WARNING:
            badge = f'[WARN {result.grade}]'
        if result.occupancy_outlier:
            badge = f'[OUTLIER {result.grade}]'
        item.setText(f'{badge} {result.path.name}')

    def _refresh_current_view(self) -> None:
        current_item = self.file_list.currentItem()
        if current_item is None:
            self._current_path = None
            self.preview.set_content(None, None)
            self.result_panel.show_result(None)
            return
        path = Path(current_item.data(Qt.ItemDataRole.UserRole)).resolve()
        self._current_path = path
        entry = next((entry for entry in self._entries if entry.path == path), None)
        if entry is None:
            self.preview.set_content(path, None)
            self.result_panel.show_result(None)
            return
        self.preview.set_content(path, entry.result)
        self.result_panel.show_result(entry.result)

    def _on_current_item_changed(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:  # noqa: ARG002
        self._refresh_current_view()

    def _apply_filter(self, text: str) -> None:
        query = text.strip().lower()
        for index in range(self.file_list.count()):
            item = self.file_list.item(index)
            path = item.data(Qt.ItemDataRole.UserRole)
            haystack = f'{item.text()} {path}'.lower()
            item.setHidden(query not in haystack if query else False)


def _pil_to_pixmap(image: Image.Image) -> QPixmap:
    rgba = image.convert('RGBA')
    width, height = rgba.size
    data = rgba.tobytes('raw', 'RGBA')
    qimage = QImage(data, width, height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimage.copy())


def _status_color(status: Status) -> str:
    if status == Status.PASS:
        return PASS_COLOR.name()
    if status == Status.WARNING:
        return WARNING_COLOR.name()
    return FAIL_COLOR.name()


def _worst_status(statuses: Iterable[Status]) -> Status:
    if any(status == Status.FAIL for status in statuses):
        return Status.FAIL
    if any(status == Status.WARNING for status in statuses):
        return Status.WARNING
    return Status.PASS


def main() -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName('IconAudit')
    app.setOrganizationName('IconAudit')
    window = IconAuditWindow()
    window.show()
    return app.exec()
