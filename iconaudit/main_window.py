from __future__ import annotations

import csv
import math
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from PIL import ImageQt
from PySide6.QtCore import Qt, QRectF, QSize
from PySide6.QtGui import QAction, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QToolBar,
    QVBoxLayout,
    QWidget,
    QAbstractItemView,
    QLineEdit,
)

from .analysis import (
    AnalysisResult,
    BatchSummary,
    FixedImage,
    Status,
    analyze_batch,
    analyze_image,
    analyze_paths,
    auto_fix_image,
    is_supported_image,
)


class CheckerboardPreview(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._title = 'No image loaded'
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_image(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self._pixmap = None
            self._title = 'No image loaded'
        else:
            self._pixmap = QPixmap(str(path))
            self._title = path.name
        self.update()

    def set_pixmap(self, pixmap: QPixmap | None, title: str = '') -> None:
        self._pixmap = pixmap
        self._title = title or self._title
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._paint_checkerboard(painter)
        self._paint_frame(painter)
        if self._pixmap and not self._pixmap.isNull():
            available = self.rect().adjusted(28, 48, -28, -28)
            scaled = self._pixmap.scaled(
                available.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = available.x() + (available.width() - scaled.width()) // 2
            y = available.y() + (available.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
        else:
            painter.setPen(QColor('#6B7280'))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Load PNG or SVG files to inspect')

        painter.setPen(QColor('#111827'))
        painter.drawText(20, 30, self._title)

    def _paint_checkerboard(self, painter: QPainter) -> None:
        tile = 16
        light = QColor('#F3F4F6')
        dark = QColor('#E5E7EB')
        for y in range(0, self.height(), tile):
            for x in range(0, self.width(), tile):
                painter.fillRect(x, y, tile, tile, light if ((x // tile + y // tile) % 2 == 0) else dark)

    def _paint_frame(self, painter: QPainter) -> None:
        painter.setPen(QColor('#CBD5E1'))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 14, 14)


class ResultPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.file_label = QLabel('No file selected')
        self.size_label = QLabel('-')
        self.transparency_label = QLabel('-')
        self.geometry_label = QLabel('-')
        self.visual_label = QLabel('-')
        self.occupancy_label = QLabel('-')
        self.score_label = QLabel('-')
        self.grade_label = QLabel('-')
        self.recommendation_label = QLabel('-')
        self.batch_label = QLabel('-')
        self.notes_label = QLabel('-')
        self.warning_label = QLabel('-')
        self._configure_label(self.file_label, bold=True)
        self._configure_label(self.score_label, bold=True)
        self._configure_label(self.grade_label, bold=True)
        self.recommendation_label.setWordWrap(True)
        self.notes_label.setWordWrap(True)
        self.warning_label.setWordWrap(True)
        self.batch_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        header = QLabel('Analysis Result')
        header.setStyleSheet('font-size: 18px; font-weight: 700; color: #111827;')
        layout.addWidget(header)
        layout.addWidget(self.file_label)

        card = QFrame()
        card.setObjectName('ResultCard')
        form = QFormLayout(card)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.addRow('Canvas Size', self.size_label)
        form.addRow('Transparency', self.transparency_label)
        form.addRow('Geometry Center', self.geometry_label)
        form.addRow('Visual Center', self.visual_label)
        form.addRow('Occupancy', self.occupancy_label)
        form.addRow('Score', self.score_label)
        form.addRow('Grade', self.grade_label)
        form.addRow('Batch Consistency', self.batch_label)
        form.addRow('Notes', self.notes_label)
        form.addRow('Suggestions', self.recommendation_label)
        form.addRow('Warnings', self.warning_label)
        layout.addWidget(card)
        layout.addStretch(1)

        card.setStyleSheet(
            '#ResultCard { background: white; border: 1px solid #D1D5DB; border-radius: 14px; padding: 12px; }'
        )

    def _configure_label(self, label: QLabel, bold: bool = False) -> None:
        label.setWordWrap(True)
        if bold:
            label.setStyleSheet('font-weight: 700; color: #111827;')
        else:
            label.setStyleSheet('color: #1F2937;')

    def show_result(self, result: AnalysisResult | None) -> None:
        if result is None:
            self.file_label.setText('No file selected')
            self.size_label.setText('-')
            self.transparency_label.setText('-')
            self.geometry_label.setText('-')
            self.visual_label.setText('-')
            self.occupancy_label.setText('-')
            self.score_label.setText('-')
            self.grade_label.setText('-')
            self.recommendation_label.setText('-')
            self.notes_label.setText('-')
            self.warning_label.setText('-')
            self.batch_label.setText('-')
            return

        self.file_label.setText(result.path.name)
        self.size_label.setText(f'{result.canvas_width} x {result.canvas_height}')
        self.transparency_label.setText(
            f'{result.transparency_status.value} | 透明像素占比：{result.transparency_percent:.1f}% | '
            f'Alpha: {"Yes" if result.has_alpha_channel else "No"} | Edge Transparent: {"Yes" if result.edge_transparent else "No"}'
        )
        self.geometry_label.setText(
            f'{result.geometry_status.value} | dx = {result.geometry_dx:+.1f}px, dy = {result.geometry_dy:+.1f}px'
        )
        self.visual_label.setText(
            f'{result.visual_status.value} | 视觉偏移：{self._direction_text(result.visual_dx, result.visual_dy)}'
        )
        self.occupancy_label.setText(f'{result.occupancy_status.value} | 占比：{result.occupancy * 100:.1f}%')
        self.score_label.setText(str(result.score))
        self.grade_label.setText(result.grade)
        self.recommendation_label.setText('\n'.join(result.suggestions))
        self.notes_label.setText(' | '.join(result.notes))
        if result.batch_mean_occupancy is not None:
            self.batch_label.setText(
                f'平均 {result.batch_mean_occupancy * 100:.1f}% / 标准差 {result.batch_std_occupancy * 100:.2f}%'
            )
        else:
            self.batch_label.setText('-')
        if result.occupancy_outlier:
            self.warning_label.setText('尺寸异常：该图标偏离批量平均值，建议调整尺寸一致性。')
        else:
            self.warning_label.setText('')

    def _direction_text(self, dx: float | None, dy: float | None) -> str:
        if dx is None or dy is None:
            return '-'
        horizontal = '居中'
        if dx > 0:
            horizontal = f'右偏 {abs(round(dx))}px'
        elif dx < 0:
            horizontal = f'左偏 {abs(round(dx))}px'
        vertical = '居中'
        if dy > 0:
            vertical = f'下偏 {abs(round(dy))}px'
        elif dy < 0:
            vertical = f'上偏 {abs(round(dy))}px'
        return f'{horizontal} / {vertical}'


class IconAuditWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle('IconAudit')
        self.resize(1600, 980)
        self.setMinimumSize(1320, 840)
        self._items: dict[Path, QListWidgetItem] = {}
        self._results: dict[Path, AnalysisResult] = {}
        self._batch_summary: BatchSummary | None = None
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

        analyze_action = QAction('Analyze All', self)
        analyze_action.triggered.connect(self.analyze_all)
        toolbar.addAction(analyze_action)

        export_csv_action = QAction('Export CSV', self)
        export_csv_action.triggered.connect(self.export_csv)
        toolbar.addAction(export_csv_action)

        fix_action = QAction('Auto Fix', self)
        fix_action.triggered.connect(self.auto_fix_current)
        toolbar.addAction(fix_action)

        export_fixed_action = QAction('Export Fixed PNG', self)
        export_fixed_action.triggered.connect(self.export_fixed_current)
        toolbar.addAction(export_fixed_action)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(12, 12, 12, 12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_title = QLabel('Files')
        left_title.setStyleSheet('font-size: 18px; font-weight: 700; color: #111827;')
        left_layout.addWidget(left_title)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText('Filter by filename...')
        self.filter_edit.textChanged.connect(self._apply_filter)
        left_layout.addWidget(self.filter_edit)
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.currentItemChanged.connect(self._on_current_item_changed)
        left_layout.addWidget(self.file_list, 1)

        list_button_row = QHBoxLayout()
        self.remove_button = QPushButton('Remove')
        self.remove_button.clicked.connect(self.remove_selected)
        self.analyze_button = QPushButton('Analyze Selected')
        self.analyze_button.clicked.connect(self.analyze_selected)
        list_button_row.addWidget(self.remove_button)
        list_button_row.addWidget(self.analyze_button)
        left_layout.addLayout(list_button_row)

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_title = QLabel('Preview')
        center_title.setStyleSheet('font-size: 18px; font-weight: 700; color: #111827;')
        center_layout.addWidget(center_title)
        self.preview = CheckerboardPreview()
        center_layout.addWidget(self.preview, 1)

        right_panel = ResultPanel()

        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([360, 760, 440])

        self.result_panel = right_panel

        self.statusBar().showMessage('Ready')

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            'QMainWindow { background: #F8FAFC; }'
            'QListWidget { background: white; border: 1px solid #D1D5DB; border-radius: 10px; padding: 4px; }'
            'QListWidget::item { padding: 8px; }'
            'QListWidget::item:selected { background: #DBEAFE; color: #111827; }'
            'QLineEdit { background: white; border: 1px solid #D1D5DB; border-radius: 10px; padding: 8px 10px; }'
            'QPushButton { background: #111827; color: white; border: none; border-radius: 10px; padding: 10px 14px; font-weight: 600; }'
            'QPushButton:hover { background: #1F2937; }'
            'QToolBar { spacing: 8px; background: #F8FAFC; border: none; padding: 4px; }'
            'QToolButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 8px; padding: 6px 10px; }'
        )

    def add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            'Select PNG or SVG files',
            '',
            'Image Files (*.png *.svg)',
        )
        if not files:
            return
        self._add_paths(Path(file) for file in files)

    def add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, 'Select icon folder')
        if not folder:
            return
        folder_path = Path(folder)
        paths = [path for path in folder_path.rglob('*') if path.is_file() and is_supported_image(path)]
        self._add_paths(paths)

    def _add_paths(self, paths: Iterable[Path]) -> None:
        added = 0
        for path in paths:
            resolved = path.resolve()
            if resolved in self._items:
                continue
            item = QListWidgetItem(resolved.name)
            item.setToolTip(str(resolved))
            item.setData(Qt.ItemDataRole.UserRole, str(resolved))
            self.file_list.addItem(item)
            self._items[resolved] = item
            added += 1
        if added:
            self.statusBar().showMessage(f'Added {added} file(s)')
            if self.file_list.currentItem() is None:
                self.file_list.setCurrentRow(0)

    def remove_selected(self) -> None:
        for item in self.file_list.selectedItems():
            path = Path(item.data(Qt.ItemDataRole.UserRole))
            self._items.pop(path, None)
            self._results.pop(path, None)
            self.file_list.takeItem(self.file_list.row(item))
        self._refresh_current_view()

    def analyze_selected(self) -> None:
        selected = self._selected_paths()
        if not selected:
            QMessageBox.information(self, 'IconAudit', 'Please select at least one file to analyze.')
            return
        self._analyze_paths(selected)

    def analyze_all(self) -> None:
        paths = self._all_paths()
        if not paths:
            QMessageBox.information(self, 'IconAudit', 'Please add PNG or SVG files first.')
            return
        self._analyze_paths(paths)

    def _analyze_paths(self, paths: list[Path]) -> None:
        try:
            results, summary = analyze_batch(paths)
        except Exception as exc:
            QMessageBox.critical(self, 'IconAudit', f'Analysis failed:\n{exc}')
            return

        self._batch_summary = summary
        for result in results:
            self._results[result.path] = result
            item = self._items.get(result.path)
            if item is not None:
                item.setText(f'{result.path.name}  [{result.grade}]')
        self._refresh_current_view()
        self.statusBar().showMessage(f'Analyzed {len(results)} file(s)')

    def export_csv(self) -> None:
        if not self._results:
            QMessageBox.information(self, 'IconAudit', 'Run analysis before exporting CSV.')
            return
        file_path, _ = QFileDialog.getSaveFileName(self, 'Save CSV report', 'icon_audit_report.csv', 'CSV Files (*.csv)')
        if not file_path:
            return
        try:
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
                for result in self._results.values():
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
                        f'{result.occupancy:.4f}' if result.occupancy is not None else '',
                        result.score,
                        result.grade,
                        f'{result.batch_mean_occupancy:.4f}' if result.batch_mean_occupancy is not None else '',
                        f'{result.batch_std_occupancy:.4f}' if result.batch_std_occupancy is not None else '',
                        'Yes' if result.occupancy_outlier else 'No',
                        ' | '.join(result.suggestions),
                    ])
            self.statusBar().showMessage(f'CSV exported to {file_path}')
        except Exception as exc:
            QMessageBox.critical(self, 'IconAudit', f'Failed to export CSV:\n{exc}')

    def auto_fix_current(self) -> None:
        current = self._current_path
        if current is None:
            QMessageBox.information(self, 'IconAudit', 'Select a file first.')
            return
        try:
            fixed = auto_fix_image(current)
        except Exception as exc:
            QMessageBox.critical(self, 'IconAudit', f'Auto Fix failed:\n{exc}')
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            'Save fixed PNG',
            current.with_suffix('.fixed.png').name,
            'PNG Files (*.png)',
        )
        if not save_path:
            return
        try:
            fixed.save(save_path, 'PNG')
            self.statusBar().showMessage(f'Fixed PNG saved to {save_path}')
        except Exception as exc:
            QMessageBox.critical(self, 'IconAudit', f'Failed to save PNG:\n{exc}')

    def export_fixed_current(self) -> None:
        current = self._current_path
        if current is None:
            QMessageBox.information(self, 'IconAudit', 'Select a file first.')
            return
        target_folder = QFileDialog.getExistingDirectory(self, 'Select output folder for fixed PNG')
        if not target_folder:
            return
        self._export_fixed([current], Path(target_folder))

    def _export_fixed(self, paths: Iterable[Path], output_folder: Path) -> None:
        output_folder.mkdir(parents=True, exist_ok=True)
        exported = 0
        for path in paths:
            try:
                fixed = auto_fix_image(path)
                fixed.save(output_folder / path.with_suffix('.png').name, 'PNG')
                exported += 1
            except Exception as exc:
                QMessageBox.warning(self, 'IconAudit', f'Failed to fix {path.name}: {exc}')
        self.statusBar().showMessage(f'Exported {exported} fixed PNG file(s)')

    def _selected_paths(self) -> list[Path]:
        paths: list[Path] = []
        for item in self.file_list.selectedItems():
            paths.append(Path(item.data(Qt.ItemDataRole.UserRole)))
        return paths

    def _all_paths(self) -> list[Path]:
        paths: list[Path] = []
        for index in range(self.file_list.count()):
            item = self.file_list.item(index)
            if item is None:
                continue
            paths.append(Path(item.data(Qt.ItemDataRole.UserRole)))
        return paths

    def _on_current_item_changed(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:  # noqa: ARG002
        self._refresh_current_view()

    def _refresh_current_view(self) -> None:
        current_item = self.file_list.currentItem()
        if current_item is None:
            self._current_path = None
            self.preview.set_image(None)
            self.result_panel.show_result(None)
            return

        path = Path(current_item.data(Qt.ItemDataRole.UserRole))
        self._current_path = path
        self.preview.set_image(path)
        result = self._results.get(path)
        if result is not None:
            self.result_panel.show_result(result)
        else:
            self.result_panel.show_result(None)

    def _apply_filter(self, text: str) -> None:
        pattern = text.strip().lower()
        for index in range(self.file_list.count()):
            item = self.file_list.item(index)
            if item is None:
                continue
            visible = pattern in item.text().lower() or pattern in item.toolTip().lower()
            item.setHidden(not visible)


def main() -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName('IconAudit')
    app.setOrganizationName('IconAudit')
    window = IconAuditWindow()
    window.show()
    return app.exec()
