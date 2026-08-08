from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
from PIL import Image

try:
    from PySide6.QtCore import QBuffer, QIODevice, QSize
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
except Exception:  # pragma: no cover - optional during headless validation
    QBuffer = None
    QIODevice = None
    QSize = None
    QImage = None
    QPainter = None
    QSvgRenderer = None


SUPPORTED_IMAGE_EXTENSIONS = {'.png', '.svg'}
TARGET_OCCUPANCY = 0.775
MIN_PASS_OCCUPANCY = 0.70
MAX_PASS_OCCUPANCY = 0.85
WARNING_LOW_OCCUPANCY = 0.60
WARNING_HIGH_OCCUPANCY = 0.92
CENTER_PASS_RATIO = 0.05
CENTER_WARNING_RATIO = 0.10


class Status(str, Enum):
    PASS = 'PASS'
    WARNING = 'WARNING'
    FAIL = 'FAIL'


@dataclass(slots=True)
class BoundingBox:
    left: int
    right: int
    top: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left + 1)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top + 1)


@dataclass(slots=True)
class CenterPoint:
    x: float
    y: float


@dataclass(slots=True)
class AnalysisResult:
    path: Path
    format_name: str
    canvas_width: int
    canvas_height: int
    has_alpha_channel: bool
    transparency_percent: float
    edge_transparent: bool
    bbox: BoundingBox | None
    geometry_center: CenterPoint | None
    visual_center: CenterPoint | None
    geometry_dx: float | None
    geometry_dy: float | None
    visual_dx: float | None
    visual_dy: float | None
    occupancy: float | None
    transparency_status: Status
    geometry_status: Status
    visual_status: Status
    occupancy_status: Status
    score: int
    grade: str
    notes: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    supported: bool = True
    error_message: str | None = None
    batch_mean_occupancy: float | None = None
    batch_std_occupancy: float | None = None
    occupancy_outlier: bool = False
    recommended_scale_percent: float | None = None
    recommended_shift_x: float | None = None
    recommended_shift_y: float | None = None


@dataclass(slots=True)
class FixedImage:
    image: Image.Image
    canvas_width: int
    canvas_height: int


@dataclass(slots=True)
class BatchSummary:
    mean_occupancy: float
    std_occupancy: float
    outlier_paths: set[Path]


@dataclass(slots=True)
class SplitComponent:
    index: int
    bbox: BoundingBox
    image: Image.Image
    area: int


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def load_image(path: Path) -> tuple[Image.Image, str]:
    suffix = path.suffix.lower()
    if suffix == '.svg':
        if QSvgRenderer is None:
            raise RuntimeError('SVG support requires PySide6.QtSvg')
        renderer = QSvgRenderer(str(path))
        if not renderer.isValid():
            raise RuntimeError(f'Unable to load SVG: {path}')
        size = renderer.defaultSize()
        if not size.isValid() or size.width() <= 0 or size.height() <= 0:
            view_box = renderer.viewBoxF()
            if view_box.isValid() and view_box.width() > 0 and view_box.height() > 0:
                size = QSize(int(round(view_box.width())), int(round(view_box.height())))
            else:
                size = QSize(1024, 1024)
        qimage = QImage(size, QImage.Format_ARGB32_Premultiplied)
        qimage.fill(0)
        painter = QPainter(qimage)
        try:
            renderer.render(painter)
        finally:
            painter.end()
        buffer = QBuffer()
        buffer.open(QIODevice.WriteOnly)
        qimage.save(buffer, 'PNG')
        data = bytes(buffer.data())
        image = Image.open(BytesIO(data)).convert('RGBA')
        return image, 'SVG'

    with Image.open(path) as image:
        format_name = image.format or 'PNG'
        # Detach pixel data from the file handle to avoid Windows file locking issues.
        detached = image.copy()
    return detached, format_name


def image_to_rgba(image: Image.Image) -> tuple[np.ndarray, bool]:
    has_alpha = 'A' in image.getbands() or image.info.get('transparency') is not None
    rgba = image.convert('RGBA')
    return np.asarray(rgba), has_alpha


def analyze_image(path: Path) -> AnalysisResult:
    image, format_name = load_image(path)
    rgba, has_alpha_channel = image_to_rgba(image)
    height, width = rgba.shape[:2]

    if width == 0 or height == 0:
        raise RuntimeError(f'Invalid image dimensions: {path}')

    alpha = rgba[:, :, 3]
    transparency_percent = float(np.count_nonzero(alpha == 0) / alpha.size * 100.0)
    edge_transparent = bool(
        has_alpha_channel
        and np.all(alpha[0, :] == 0)
        and np.all(alpha[-1, :] == 0)
        and np.all(alpha[:, 0] == 0)
        and np.all(alpha[:, -1] == 0)
    )

    mask = _compute_subject_mask(rgba, has_alpha_channel)
    if not np.any(mask):
        raise RuntimeError(f'No non-transparent subject pixels found: {path}')

    ys, xs = np.nonzero(mask)
    left = int(xs.min())
    right = int(xs.max())
    top = int(ys.min())
    bottom = int(ys.max())
    bbox = BoundingBox(left=left, right=right, top=top, bottom=bottom)

    canvas_cx = (width - 1) / 2.0
    canvas_cy = (height - 1) / 2.0
    geometry_center = CenterPoint(x=(left + right) / 2.0, y=(top + bottom) / 2.0)
    geometry_dx = geometry_center.x - canvas_cx
    geometry_dy = geometry_center.y - canvas_cy

    weights = alpha[mask].astype(np.float64)
    xs_float = xs.astype(np.float64)
    ys_float = ys.astype(np.float64)
    total_weight = float(weights.sum())
    visual_center = CenterPoint(
        x=float(np.average(xs_float, weights=weights)),
        y=float(np.average(ys_float, weights=weights)),
    )
    visual_dx = visual_center.x - canvas_cx
    visual_dy = visual_center.y - canvas_cy

    canvas_dimension = float(max(width, height))
    occupancy = max(bbox.width, bbox.height) / canvas_dimension if canvas_dimension else None

    transparency_status = Status.PASS if has_alpha_channel and edge_transparent else Status.FAIL
    geometry_status = _evaluate_center_status(geometry_dx, geometry_dy, canvas_dimension)
    visual_status = _evaluate_center_status(visual_dx, visual_dy, canvas_dimension)
    occupancy_status = _evaluate_occupancy_status(occupancy)

    score = _calculate_score(transparency_status, geometry_status, visual_status, occupancy_status)
    grade = _score_to_grade(score)

    suggestions = _build_suggestions(
        bbox=bbox,
        canvas_width=width,
        canvas_height=height,
        geometry_dx=geometry_dx,
        geometry_dy=geometry_dy,
        visual_dx=visual_dx,
        visual_dy=visual_dy,
        occupancy=occupancy,
    )

    return AnalysisResult(
        path=path,
        format_name=format_name,
        canvas_width=width,
        canvas_height=height,
        has_alpha_channel=has_alpha_channel,
        transparency_percent=transparency_percent,
        edge_transparent=edge_transparent,
        bbox=bbox,
        geometry_center=geometry_center,
        visual_center=visual_center,
        geometry_dx=geometry_dx,
        geometry_dy=geometry_dy,
        visual_dx=visual_dx,
        visual_dy=visual_dy,
        occupancy=occupancy,
        transparency_status=transparency_status,
        geometry_status=geometry_status,
        visual_status=visual_status,
        occupancy_status=occupancy_status,
        score=score,
        grade=grade,
        notes=_build_notes(transparency_status, geometry_status, visual_status, occupancy_status),
        suggestions=suggestions,
        recommended_scale_percent=_recommended_scale_percent(occupancy),
        recommended_shift_x=_recommended_shift(visual_dx),
        recommended_shift_y=_recommended_shift(visual_dy),
    )


def analyze_batch(paths: Sequence[Path]) -> tuple[list[AnalysisResult], BatchSummary | None]:
    results: list[AnalysisResult] = []
    occupancies: list[float] = []
    for path in paths:
        result = analyze_image(path)
        results.append(result)
        if result.occupancy is not None:
            occupancies.append(result.occupancy)

    if not occupancies:
        return results, None

    values = np.asarray(occupancies, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    outlier_paths: set[Path] = set()

    if std > 0:
        for result in results:
            if result.occupancy is None:
                continue
            z_score = abs((result.occupancy - mean) / std)
            if z_score >= 1.9:
                outlier_paths.add(result.path)
            result.batch_mean_occupancy = mean
            result.batch_std_occupancy = std
            result.occupancy_outlier = result.path in outlier_paths
            if result.occupancy_outlier:
                result.suggestions.append(
                    f'批量异常：占比偏离平均值 {((result.occupancy - mean) * 100):+.1f}%'
                )
                result.suggestions.append(
                    f'建议缩放至约 {mean / result.occupancy * 100:.1f}%'
                )
    else:
        for result in results:
            result.batch_mean_occupancy = mean
            result.batch_std_occupancy = std

    return results, BatchSummary(mean_occupancy=mean, std_occupancy=std, outlier_paths=outlier_paths)


def auto_fix_image(
    path: Path,
    target_occupancy: float = TARGET_OCCUPANCY,
    *,
    center_mode: Literal['geometry', 'visual'] = 'geometry',
    target_canvas_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Remove background, crop to the subject bbox, scale, and place on a canvas."""
    if center_mode not in ('geometry', 'visual'):
        raise ValueError("center_mode must be 'geometry' or 'visual'")

    if target_occupancy > 1.0:
        target_occupancy = target_occupancy / 100.0
    target_occupancy = min(max(target_occupancy, 0.01), 1.0)

    image, _ = load_image(path)
    rgba = image.convert('RGBA')
    array, has_alpha_channel = image_to_rgba(image)
    mask = _compute_subject_mask(array, has_alpha_channel)
    if not np.any(mask):
        raise RuntimeError('Cannot auto-fix an image without visible subject pixels')

    # Ensure inferred background is truly transparent before crop/resize.
    clean_array = np.array(array, copy=True)
    clean_array[:, :, 3] = np.where(mask, clean_array[:, :, 3], 0)
    clean_array[:, :, 3] = np.where(mask & (clean_array[:, :, 3] == 0), 255, clean_array[:, :, 3])
    rgba = Image.fromarray(clean_array, mode='RGBA')

    ys, xs = np.nonzero(mask)
    left = int(xs.min())
    right = int(xs.max())
    top = int(ys.min())
    bottom = int(ys.max())

    crop = rgba.crop((left, top, right + 1, bottom + 1))

    if target_canvas_size is None:
        canvas_width, canvas_height = rgba.size
    else:
        canvas_width, canvas_height = target_canvas_size
        if canvas_width <= 0 or canvas_height <= 0:
            raise ValueError('target_canvas_size dimensions must be positive')

    subject_max_dimension = max(crop.width, crop.height)
    if subject_max_dimension <= 0:
        raise RuntimeError('Invalid subject dimensions')

    desired_subject_dimension = max(1.0, min(canvas_width, canvas_height) * target_occupancy)
    scale_factor = desired_subject_dimension / float(subject_max_dimension)
    scaled_width = max(1, int(round(crop.width * scale_factor)))
    scaled_height = max(1, int(round(crop.height * scale_factor)))
    resized = crop.resize((scaled_width, scaled_height), Image.Resampling.LANCZOS)

    if center_mode == 'visual':
        resized_array = np.asarray(resized)
        resized_alpha = resized_array[:, :, 3]
        resized_mask = resized_alpha > 0
        resized_ys, resized_xs = np.nonzero(resized_mask)
        resized_weights = resized_alpha[resized_mask].astype(np.float64)
        resized_cx = float(np.average(resized_xs.astype(np.float64), weights=resized_weights))
        resized_cy = float(np.average(resized_ys.astype(np.float64), weights=resized_weights))

        canvas_cx = (canvas_width - 1) / 2.0
        canvas_cy = (canvas_height - 1) / 2.0
        paste_left = int(round(canvas_cx - resized_cx))
        paste_top = int(round(canvas_cy - resized_cy))
    else:
        paste_left = int(round((canvas_width - scaled_width) / 2.0))
        paste_top = int(round((canvas_height - scaled_height) / 2.0))

    canvas = Image.new('RGBA', (canvas_width, canvas_height), (0, 0, 0, 0))
    canvas.paste(resized, (paste_left, paste_top), resized)
    return canvas


def auto_fix_batch(
    paths: Iterable[Path],
    output_folder: Path,
    target_occupancy: float = TARGET_OCCUPANCY,
    *,
    center_mode: Literal['geometry', 'visual'] = 'geometry',
    target_canvas_size: tuple[int, int] | None = None,
) -> list[Path]:
    if target_occupancy > 1.0:
        target_occupancy = target_occupancy / 100.0
    target_occupancy = min(max(target_occupancy, 0.01), 1.0)

    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for path in paths:
        fixed = auto_fix_image(
            path,
            target_occupancy=target_occupancy,
            center_mode=center_mode,
            target_canvas_size=target_canvas_size,
        )
        output_path = output_folder / f'{path.stem}.png'
        if output_path.resolve() == path.resolve():
            output_path = output_folder / f'{path.stem}_fixed.png'
        fixed.save(output_path, 'PNG')
        saved_paths.append(output_path)
    return saved_paths


def fit_image_to_canvas(image: Image.Image, target_width: int, target_height: int) -> Image.Image:
    if target_width <= 0 or target_height <= 0:
        return image.convert('RGBA')

    source = image.convert('RGBA')
    if source.width <= 0 or source.height <= 0:
        raise RuntimeError('Invalid source image dimensions')

    scale = min(target_width / source.width, target_height / source.height)
    scale = max(scale, 0.0)
    resized_width = max(1, int(round(source.width * scale)))
    resized_height = max(1, int(round(source.height * scale)))

    if resized_width == source.width and resized_height == source.height:
        resized = source
    else:
        resized = source.resize((resized_width, resized_height), Image.Resampling.LANCZOS)

    canvas = Image.new('RGBA', (target_width, target_height), (0, 0, 0, 0))
    paste_left = (target_width - resized.width) // 2
    paste_top = (target_height - resized.height) // 2
    canvas.paste(resized, (paste_left, paste_top), resized)
    return canvas


def remove_background_image(path: Path) -> Image.Image:
    image, _ = load_image(path)
    rgba, has_alpha_channel = image_to_rgba(image)
    mask = _compute_subject_mask(rgba, has_alpha_channel)
    if not np.any(mask):
        raise RuntimeError('Cannot remove background without visible subject pixels')

    result = np.array(rgba, copy=True)
    alpha = result[:, :, 3]
    if has_alpha_channel and np.any(alpha < 255):
        result[:, :, 3] = np.where(mask, alpha, 0)
    else:
        result[:, :, 3] = np.where(mask, 255, 0)
    return Image.fromarray(result, mode='RGBA')


def remove_background_batch(
    paths: Iterable[Path],
    output_folder: Path,
) -> list[Path]:
    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for path in paths:
        cleaned = remove_background_image(path)
        output_path = output_folder / f'{path.stem}_bg_removed.png'
        cleaned.save(output_path, 'PNG')
        saved_paths.append(output_path)
    return saved_paths


def crop_subject_image(
    path: Path,
    padding: int = 0,
) -> Image.Image:
    image, _ = load_image(path)
    rgba, has_alpha_channel = image_to_rgba(image)
    mask = _compute_subject_mask(rgba, has_alpha_channel)
    if not np.any(mask):
        raise RuntimeError('Cannot crop an image without visible subject pixels')

    ys, xs = np.nonzero(mask)
    left = max(0, int(xs.min()) - padding)
    right = min(image.width - 1, int(xs.max()) + padding)
    top = max(0, int(ys.min()) - padding)
    bottom = min(image.height - 1, int(ys.max()) + padding)
    return image.convert('RGBA').crop((left, top, right + 1, bottom + 1))


def crop_subject_batch(
    paths: Iterable[Path],
    output_folder: Path,
    padding: int = 0,
) -> list[Path]:
    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for path in paths:
        cropped = crop_subject_image(path, padding=padding)
        output_path = output_folder / f'{path.stem}_crop.png'
        cropped.save(output_path, 'PNG')
        saved_paths.append(output_path)
    return saved_paths


def fit_image_batch(
    paths: Iterable[Path],
    output_folder: Path,
    target_canvas_size: tuple[int, int],
) -> list[Path]:
    """Batch fit images to a target canvas size by preserving aspect ratio
    and padding with transparency. This operates on the source image directly
    (no crop/remove background) and saves PNGs into output_folder.
    """
    if target_canvas_size is None:
        raise ValueError('target_canvas_size must be provided')

    output_folder.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    tw, th = target_canvas_size
    for path in paths:
        image, _ = load_image(path)
        fitted = fit_image_to_canvas(image, tw, th)
        output_path = output_folder / f'{path.stem}_fit.png'
        if output_path.resolve() == path.resolve():
            output_path = output_folder / f'{path.stem}_fit_out.png'
        fitted.save(output_path, 'PNG')
        saved_paths.append(output_path)
    return saved_paths


def split_transparent_components(
    path: Path,
    min_area: int = 32,
    padding: int = 0,
    bridge_radius: int = 3,
) -> list[SplitComponent]:
    image, _ = load_image(path)
    rgba = image.convert('RGBA')
    array = np.asarray(rgba)
    alpha = array[:, :, 3]
    mask = alpha > 0
    if not np.any(mask):
        raise RuntimeError('Cannot split an image without visible subject pixels')

    bridged_mask = _bridge_mask(mask, bridge_radius=bridge_radius)
    components = _connected_components(bridged_mask)
    parts: list[SplitComponent] = []
    for index, component_pixels in enumerate(components, start=1):
        if component_pixels.shape[0] < min_area:
            continue
        ys = component_pixels[:, 0]
        xs = component_pixels[:, 1]
        left = max(0, int(xs.min()) - padding)
        right = min(rgba.width - 1, int(xs.max()) + padding)
        top = max(0, int(ys.min()) - padding)
        bottom = min(rgba.height - 1, int(ys.max()) + padding)
        crop = rgba.crop((left, top, right + 1, bottom + 1))
        parts.append(
            SplitComponent(
                index=index,
                bbox=BoundingBox(left=left, right=right, top=top, bottom=bottom),
                image=crop,
                area=int(component_pixels.shape[0]),
            )
        )

    parts.sort(key=lambda component: (component.bbox.top, component.bbox.left, component.area))
    for new_index, component in enumerate(parts, start=1):
        component.index = new_index
    return parts


def export_split_components(
    path: Path,
    output_folder: Path,
    min_area: int = 32,
    padding: int = 0,
    bridge_radius: int = 3,
    target_canvas_size: tuple[int, int] | None = None,
) -> list[Path]:
    output_folder.mkdir(parents=True, exist_ok=True)
    parts = split_transparent_components(path, min_area=min_area, padding=padding, bridge_radius=bridge_radius)
    saved_paths: list[Path] = []
    for component in parts:
        output_path = output_folder / f'{path.stem}_{component.index:02d}.png'
        output_image = component.image
        if target_canvas_size is not None:
            output_image = fit_image_to_canvas(output_image, target_canvas_size[0], target_canvas_size[1])
        output_image.save(output_path, 'PNG')
        saved_paths.append(output_path)
    return saved_paths


def analyze_paths(paths: Iterable[Path]) -> tuple[list[AnalysisResult], BatchSummary | None]:
    filtered = [path for path in paths if path.exists() and is_supported_image(path)]
    return analyze_batch(filtered)


def _evaluate_center_status(dx: float | None, dy: float | None, canvas_dimension: float) -> Status:
    if dx is None or dy is None or canvas_dimension <= 0:
        return Status.FAIL
    ratio_x = abs(dx) / canvas_dimension
    ratio_y = abs(dy) / canvas_dimension
    if ratio_x <= CENTER_PASS_RATIO and ratio_y <= CENTER_PASS_RATIO:
        return Status.PASS
    if ratio_x <= CENTER_WARNING_RATIO and ratio_y <= CENTER_WARNING_RATIO:
        return Status.WARNING
    return Status.FAIL


def _evaluate_occupancy_status(occupancy: float | None) -> Status:
    if occupancy is None:
        return Status.FAIL
    if MIN_PASS_OCCUPANCY <= occupancy <= MAX_PASS_OCCUPANCY:
        return Status.PASS
    if WARNING_LOW_OCCUPANCY <= occupancy < MIN_PASS_OCCUPANCY:
        return Status.WARNING
    if MAX_PASS_OCCUPANCY < occupancy <= WARNING_HIGH_OCCUPANCY:
        return Status.WARNING
    return Status.FAIL


def _calculate_score(transparency: Status, geometry: Status, visual: Status, occupancy: Status) -> int:
    score = 0
    score += 20 if transparency == Status.PASS else 0
    score += 30 if geometry == Status.PASS else 15 if geometry == Status.WARNING else 0
    score += 20 if visual == Status.PASS else 10 if visual == Status.WARNING else 0
    score += 30 if occupancy == Status.PASS else 15 if occupancy == Status.WARNING else 0
    return min(score, 100)


def _score_to_grade(score: int) -> str:
    if score >= 90:
        return 'A'
    if score >= 80:
        return 'B'
    if score >= 70:
        return 'C'
    return 'D'


def _build_notes(transparency: Status, geometry: Status, visual: Status, occupancy: Status) -> list[str]:
    return [
        f'Transparency: {transparency.value}',
        f'Geometry Center: {geometry.value}',
        f'Visual Center: {visual.value}',
        f'Occupancy: {occupancy.value}',
    ]


def _recommended_shift(delta: float | None) -> float | None:
    if delta is None:
        return None
    return round(-delta, 2)


def _recommended_scale_percent(occupancy: float | None) -> float | None:
    if occupancy is None or occupancy <= 0:
        return None
    if MIN_PASS_OCCUPANCY <= occupancy <= MAX_PASS_OCCUPANCY:
        return None
    return round(TARGET_OCCUPANCY / occupancy * 100.0, 1)


def _build_suggestions(
    *,
    bbox: BoundingBox,
    canvas_width: int,
    canvas_height: int,
    geometry_dx: float,
    geometry_dy: float,
    visual_dx: float,
    visual_dy: float,
    occupancy: float | None,
) -> list[str]:
    suggestions: list[str] = []
    canvas_dimension = float(max(canvas_width, canvas_height))
    if _evaluate_center_status(geometry_dx, geometry_dy, canvas_dimension) != Status.PASS:
        suggestions.append(
            f'Effective bbox is not centered: dx {geometry_dx:+.0f}px, dy {geometry_dy:+.0f}px'
        )
    if visual_dx < 0:
        suggestions.append(f'视觉重心左偏 {abs(round(visual_dx))}px，建议向右移动 {abs(round(visual_dx))}px')
    elif visual_dx > 0:
        suggestions.append(f'视觉重心右偏 {abs(round(visual_dx))}px，建议向左移动 {abs(round(visual_dx))}px')
    if visual_dy < 0:
        suggestions.append(f'视觉重心上偏 {abs(round(visual_dy))}px，建议向下移动 {abs(round(visual_dy))}px')
    elif visual_dy > 0:
        suggestions.append(f'视觉重心下偏 {abs(round(visual_dy))}px，建议向上移动 {abs(round(visual_dy))}px')

    if occupancy is not None:
        if occupancy < MIN_PASS_OCCUPANCY:
            scale_percent = TARGET_OCCUPANCY / occupancy * 100.0
            suggestions.append(f'主体占比 {occupancy * 100:.1f}%，建议放大 {scale_percent - 100:.0f}%')
        elif occupancy > MAX_PASS_OCCUPANCY:
            scale_percent = TARGET_OCCUPANCY / occupancy * 100.0
            suggestions.append(f'主体占比 {occupancy * 100:.1f}%，建议缩小 {100 - scale_percent:.0f}%')

    if not suggestions:
        suggestions.append('当前图标满足主要规范，无需明显修正')
    return suggestions


def _compute_subject_mask(rgba: np.ndarray, has_alpha_channel: bool) -> np.ndarray:
    alpha = rgba[:, :, 3]
    alpha_mask = alpha > 0

    ys, xs = np.nonzero(alpha_mask)
    if len(ys) > 0:
        top, bottom = ys.min(), ys.max() + 1
        left, right = xs.min(), xs.max() + 1
        sub_alpha = alpha[top:bottom, left:right]
        if np.mean(sub_alpha > 0) > 0.90:
            sub_rgb = rgba[top:bottom, left:right, :3]
            inferred_sub_mask = _infer_subject_mask_from_border(sub_rgb)
            foreground_ratio = float(np.count_nonzero(inferred_sub_mask)) / float(inferred_sub_mask.size)
            if 0.02 <= foreground_ratio <= 0.98:
                final_mask = np.zeros_like(alpha_mask)
                final_mask[top:bottom, left:right] = inferred_sub_mask & (sub_alpha > 0)
                return final_mask

    if has_alpha_channel and np.any(alpha < 255):
        return alpha_mask

    inferred_mask = _infer_subject_mask_from_border(rgba[:, :, :3])
    if np.any(inferred_mask):
        foreground_ratio = float(np.count_nonzero(inferred_mask)) / float(inferred_mask.size)
        if 0.02 <= foreground_ratio <= 0.98:
            return inferred_mask
    return alpha_mask


def _infer_subject_mask_from_border(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    if height < 3 or width < 3:
        return np.zeros((height, width), dtype=bool)

    border = np.concatenate([
        rgb[0, :, :],
        rgb[-1, :, :],
        rgb[:, 0, :],
        rgb[:, -1, :],
    ], axis=0)

    quantized_border = (border // 8) * 8
    colors, counts = np.unique(quantized_border, axis=0, return_counts=True)
    if colors.size == 0:
        return np.zeros((height, width), dtype=bool)

    order = np.argsort(counts)[::-1]
    
    valid_colors = []
    min_count = int(border.shape[0] * 0.10)
    for idx in order[: min(4, len(order))]:
        if counts[idx] >= min_count:
            valid_colors.append(colors[idx])
            
    if not valid_colors:
        valid_colors.append(colors[order[0]])
        
    top_colors = np.array(valid_colors, dtype=np.int32)
    flat_rgb = rgb.reshape(-1, 3).astype(np.int32)

    diff = flat_rgb[:, None, :] - top_colors[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    min_dist2 = np.min(dist2, axis=1)
    
    # Increase threshold to 40*40 to handle JPEG artifacts and subtle background gradients.
    candidate_background = min_dist2 <= (40 * 40)
    candidate_background = candidate_background.reshape(height, width)

    foreground_mask = ~candidate_background
    if not np.any(foreground_mask):
        return foreground_mask

    components = _connected_components(foreground_mask)
    refined = np.zeros_like(foreground_mask)
    min_component_area = max(16, (height * width) // 10000)
    for component in components:
        if component.shape[0] < min_component_area:
            continue
        ys = component[:, 0]
        xs = component[:, 1]
        refined[ys, xs] = True

    if np.any(refined):
        return refined
    return foreground_mask


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    try:
        import cv2  # type: ignore
    except Exception:
        return _connected_components_fallback(mask)

    mask_u8 = (mask.astype(np.uint8)) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    components: list[np.ndarray] = []
    for label in range(1, num_labels):
        component_mask = labels == label
        ys, xs = np.nonzero(component_mask)
        if xs.size == 0:
            continue
        components.append(np.column_stack((ys, xs)))
    return components


def _connected_components_fallback(mask: np.ndarray) -> list[np.ndarray]:
    height, width = mask.shape
    visited = np.zeros((height, width), dtype=bool)
    components: list[np.ndarray] = []
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for start_y in range(height):
        for start_x in range(width):
            if not mask[start_y, start_x] or visited[start_y, start_x]:
                continue
            queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
            visited[start_y, start_x] = True
            pixels: list[tuple[int, int]] = []

            while queue:
                y, x = queue.popleft()
                pixels.append((y, x))
                for dy, dx in neighbors:
                    next_y = y + dy
                    next_x = x + dx
                    if not (0 <= next_y < height and 0 <= next_x < width):
                        continue
                    if visited[next_y, next_x] or not mask[next_y, next_x]:
                        continue
                    visited[next_y, next_x] = True
                    queue.append((next_y, next_x))

            components.append(np.asarray(pixels, dtype=np.int32))

    return components


def _bridge_mask(mask: np.ndarray, bridge_radius: int) -> np.ndarray:
    if bridge_radius <= 0:
        return mask

    try:
        import cv2  # type: ignore
    except Exception:
        return _bridge_mask_fallback(mask, bridge_radius)

    kernel_size = bridge_radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask_u8 = (mask.astype(np.uint8)) * 255
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    return closed > 0


def _bridge_mask_fallback(mask: np.ndarray, bridge_radius: int) -> np.ndarray:
    height, width = mask.shape
    radius2 = bridge_radius * bridge_radius
    offsets = [
        (dy, dx)
        for dy in range(-bridge_radius, bridge_radius + 1)
        for dx in range(-bridge_radius, bridge_radius + 1)
        if dy * dy + dx * dx <= radius2
    ]

    dilated = np.zeros_like(mask)
    for dy, dx in offsets:
        dilated |= _shift_mask(mask, dy, dx, fill=False)

    closed = np.ones_like(mask)
    for dy, dx in offsets:
        closed &= _shift_mask(dilated, dy, dx, fill=True)
    return closed


def _shift_mask(mask: np.ndarray, dy: int, dx: int, *, fill: bool) -> np.ndarray:
    height, width = mask.shape
    shifted = np.full_like(mask, fill)

    source_y0 = max(0, -dy)
    source_y1 = min(height, height - dy)
    source_x0 = max(0, -dx)
    source_x1 = min(width, width - dx)
    target_y0 = max(0, dy)
    target_y1 = min(height, height + dy)
    target_x0 = max(0, dx)
    target_x1 = min(width, width + dx)

    if source_y0 < source_y1 and source_x0 < source_x1:
        shifted[target_y0:target_y1, target_x0:target_x1] = mask[source_y0:source_y1, source_x0:source_x1]
    return shifted
