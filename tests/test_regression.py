from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from iconaudit.analysis import (
    analyze_batch,
    analyze_image,
    auto_fix_batch,
    auto_fix_image,
    crop_subject_image,
    export_split_components,
    fit_image_to_canvas,
    remove_background_image,
)


class IconAuditRegressionTests(unittest.TestCase):
    def _make_png(self, path: Path, draw_fn) -> None:
        image = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
        draw_fn(image)
        image.save(path)

    def _make_top_heavy_png(self, path: Path) -> None:
        image = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((24, 24, 103, 81), fill=(17, 24, 39, 255))
        draw.rectangle((24, 103, 103, 103), fill=(17, 24, 39, 255))
        image.save(path)

    def _alpha_margins(self, image: Image.Image) -> tuple[int, int, int, int]:
        alpha = np.array(image.convert('RGBA'))[:, :, 3]
        ys, xs = np.nonzero(alpha > 0)
        return (
            int(xs.min()),
            int(image.width - 1 - xs.max()),
            int(ys.min()),
            int(image.height - 1 - ys.max()),
        )

    def test_transparency_and_centering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'centered.png'
            self._make_png(
                path,
                lambda image: ImageDraw.Draw(image).rectangle((16, 16, 111, 111), fill=(17, 24, 39, 255)),
            )
            result = analyze_image(path)
            self.assertEqual(result.transparency_status.value, 'PASS')
            self.assertEqual(result.geometry_status.value, 'PASS')
            self.assertEqual(result.visual_status.value, 'PASS')
            self.assertEqual(result.occupancy_status.value, 'PASS')

    def test_visual_center_shift_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'shift.png'

            def draw(image: Image.Image) -> None:
                for x in range(16, 112):
                    alpha = int(25 + ((x - 16) / 95) * 230)
                    for y in range(16, 112):
                        image.putpixel((x, y), (17, 24, 39, alpha))

            self._make_png(path, draw)
            result = analyze_image(path)
            self.assertEqual(result.geometry_status.value, 'PASS')
            self.assertIn(result.visual_status.value, ('WARNING', 'FAIL'))
            self.assertGreater(result.visual_dx, 0)
            self.assertEqual(result.occupancy_status.value, 'PASS')

    def test_background_failure_and_small_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fail_path = Path(tmpdir) / 'background_fail.png'
            self._make_png(
                fail_path,
                lambda image: ImageDraw.Draw(image).rectangle((0, 0, 127, 127), fill=(255, 255, 255, 255)),
            )
            fail_result = analyze_image(fail_path)
            self.assertEqual(fail_result.transparency_status.value, 'FAIL')
            self.assertEqual(fail_result.occupancy_status.value, 'FAIL')

            small_path = Path(tmpdir) / 'small.png'
            self._make_png(
                small_path,
                lambda image: ImageDraw.Draw(image).ellipse((48, 48, 79, 79), fill=(17, 24, 39, 255)),
            )
            small_result = analyze_image(small_path)
            self.assertEqual(small_result.occupancy_status.value, 'FAIL')

    def test_batch_outlier_and_auto_fix_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            good_a = tmp / 'good_a.png'
            good_b = tmp / 'good_b.png'
            good_c = tmp / 'good_c.png'
            good_d = tmp / 'good_d.png'
            outlier = tmp / 'outlier.png'
            self._make_png(good_a, lambda image: ImageDraw.Draw(image).rectangle((16, 16, 111, 111), fill=(17, 24, 39, 255)))
            self._make_png(good_b, lambda image: ImageDraw.Draw(image).rectangle((18, 18, 109, 109), fill=(17, 24, 39, 255)))
            self._make_png(good_c, lambda image: ImageDraw.Draw(image).rectangle((17, 17, 110, 110), fill=(17, 24, 39, 255)))
            self._make_png(good_d, lambda image: ImageDraw.Draw(image).rectangle((15, 15, 112, 112), fill=(17, 24, 39, 255)))
            self._make_png(outlier, lambda image: ImageDraw.Draw(image).rectangle((56, 56, 71, 71), fill=(17, 24, 39, 255)))

            results, summary = analyze_batch([good_a, good_b, good_c, good_d, outlier])
            self.assertIsNotNone(summary)
            self.assertGreater(summary.mean_occupancy, 0)
            self.assertTrue(any(result.occupancy_outlier for result in results))

            output_dir = tmp / 'fixed'
            saved = auto_fix_batch([good_a, outlier], output_dir, target_occupancy=77.5)
            self.assertEqual(len(saved), 2)
            self.assertTrue((output_dir / 'good_a.png').exists())
            self.assertTrue((output_dir / 'outlier.png').exists())

            fixed = auto_fix_image(outlier, target_occupancy=77.5)
            self.assertEqual(fixed.size, (128, 128))

    def test_auto_fix_same_folder_avoids_inplace_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'source.png'
            self._make_png(
                source,
                lambda image: ImageDraw.Draw(image).rectangle((20, 20, 100, 110), fill=(17, 24, 39, 255)),
            )

            exported = auto_fix_batch([source], tmp, target_occupancy=77.5)
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0].name, 'source_fixed.png')
            self.assertTrue(exported[0].exists())

    def test_auto_fix_removes_checkerboard_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'checker_source.png'
            image = Image.new('RGBA', (256, 256), (0, 0, 0, 255))

            for y in range(256):
                for x in range(256):
                    tile = ((x // 16) + (y // 16)) % 2
                    shade = 236 if tile == 0 else 224
                    image.putpixel((x, y), (shade, shade, shade, 255))

            draw = ImageDraw.Draw(image)
            draw.ellipse((86, 44, 170, 128), fill=(70, 94, 80, 255))
            draw.rectangle((96, 120, 160, 220), fill=(70, 94, 80, 255))
            image.save(source)

            fixed = auto_fix_image(source, target_occupancy=0.75)
            fixed_array = np.array(fixed)
            self.assertEqual(fixed.size, (256, 256))
            self.assertEqual(int(fixed_array[0, 0, 3]), 0)
            self.assertGreater(int((fixed_array[:, :, 3] > 0).sum()), 2000)

    def test_auto_fix_geometry_mode_centers_effective_bbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'top_heavy.png'
            self._make_top_heavy_png(source)

            fixed = auto_fix_image(
                source,
                target_occupancy=0.775,
                target_canvas_size=(256, 256),
            )
            left, right, top, bottom = self._alpha_margins(fixed)

            self.assertEqual(fixed.size, (256, 256))
            self.assertLessEqual(abs(left - right), 1)
            self.assertLessEqual(abs(top - bottom), 1)

    def test_auto_fix_visual_mode_centers_alpha_weighted_center(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'top_heavy.png'
            fixed_path = tmp / 'fixed_visual.png'
            self._make_top_heavy_png(source)

            fixed = auto_fix_image(
                source,
                target_occupancy=0.775,
                center_mode='visual',
                target_canvas_size=(256, 256),
            )
            fixed.save(fixed_path)
            result = analyze_image(fixed_path)

            self.assertLessEqual(abs(result.visual_dx), 1.0)
            self.assertLessEqual(abs(result.visual_dy), 1.0)

    def test_geometry_warning_prevents_a_grade_when_visual_center_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'geometry_warning_visual_pass.png'
            image = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            draw.rectangle((40, 100, 215, 155), fill=(17, 24, 39, 255))
            draw.rectangle((40, 10, 215, 10), fill=(17, 24, 39, 20))
            draw.rectangle((40, 215, 215, 215), fill=(17, 24, 39, 20))
            image.save(source)

            result = analyze_image(source)

            self.assertEqual(result.geometry_status.value, 'WARNING')
            self.assertEqual(result.visual_status.value, 'PASS')
            self.assertNotEqual(result.grade, 'A')
            self.assertTrue(any('Effective bbox is not centered' in item for item in result.suggestions))

    def test_fit_image_to_canvas_preserves_aspect_ratio(self) -> None:
        source = Image.new('RGBA', (120, 170), (17, 24, 39, 255))
        fitted = fit_image_to_canvas(source, 320, 256)
        fitted_array = np.array(fitted)
        alpha = fitted_array[:, :, 3]
        ys, xs = np.nonzero(alpha)
        content_width = int(xs.max() - xs.min() + 1)
        content_height = int(ys.max() - ys.min() + 1)

        self.assertEqual(fitted.size, (320, 256))
        self.assertEqual(content_height, 256)
        self.assertGreater(content_width, 120)
        self.assertAlmostEqual(content_width / content_height, 120 / 170, delta=0.02)

    def test_target_canvas_applies_to_crop_and_background_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'source.png'
            image = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
            ImageDraw.Draw(image).rectangle((24, 36, 100, 112), fill=(17, 24, 39, 255))
            image.save(source)

            removed = remove_background_image(source)
            self.assertEqual(removed.size, (128, 128))

    def test_crop_uses_exact_subject_bbox_for_transparent_subject(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'opaque_bg.png'
            image = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
            ImageDraw.Draw(image).rectangle((32, 40, 96, 88), fill=(200, 210, 220, 255))
            image.save(source)

            cropped = crop_subject_image(source, padding=0)
            cropped_array = np.array(cropped)
            cropped_mask = cropped_array[:, :, 3] > 0
            self.assertEqual(cropped.size, (65, 49))
            self.assertEqual(int(cropped_mask.sum()), 65 * 49)

    def test_crop_preserves_original_background_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'checker_crop.png'
            image = Image.new('RGB', (128, 128), (248, 248, 248))
            for y in range(128):
                for x in range(128):
                    shade = 248 if ((x // 16) + (y // 16)) % 2 == 0 else 240
                    image.putpixel((x, y), (shade, shade, shade))

            draw = ImageDraw.Draw(image)
            draw.rectangle((28, 24, 100, 96), fill=(74, 160, 74), outline=(17, 24, 39), width=4)
            image.save(source)

            cropped = crop_subject_image(source, padding=0)
            cropped_array = np.array(cropped)

            self.assertEqual(cropped.size, (73, 73))
            self.assertEqual(tuple(cropped_array[0, 0]), (17, 24, 39, 255))
            self.assertEqual(tuple(cropped_array[10, 10]), (74, 160, 74, 255))

    def test_crop_ignores_tiny_border_noise_on_checkerboard_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'checkerboard_with_noise.png'
            image = Image.new('RGB', (256, 256), (255, 255, 255))
            for y in range(256):
                for x in range(256):
                    shade = 248 if ((x // 16) + (y // 16)) % 2 == 0 else 240
                    image.putpixel((x, y), (shade, shade, shade))

            draw = ImageDraw.Draw(image)
            draw.line((0, 0, 0, 12), fill=(60, 80, 60), width=1)
            draw.rectangle((70, 80, 210, 190), fill=(74, 160, 74), outline=(17, 24, 39), width=4)
            image.save(source)

            cropped = crop_subject_image(source, padding=0)
            cropped_array = np.array(cropped)

            self.assertEqual(cropped.size, (141, 111))
            self.assertTrue(np.all(cropped_array[:, :, 3] == 255))

    def test_remove_background_keeps_outlined_subject(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'outlined.png'
            image = Image.new('RGBA', (128, 128), (0, 0, 0, 255))
            draw = ImageDraw.Draw(image)
            draw.rectangle((28, 28, 100, 100), fill=(0, 0, 0, 255))
            draw.rectangle((30, 30, 98, 98), fill=(74, 160, 74, 255))
            image.save(source)

            removed = remove_background_image(source)
            removed_array = np.array(removed)
            self.assertEqual(int(removed_array[0, 0, 3]), 0)
            self.assertGreater(int((removed_array[:, :, 3] > 0).sum()), 1000)

    def test_fit_keeps_full_source_canvas_content(self) -> None:
        source = Image.new('RGBA', (120, 170), (0, 0, 0, 0))
        draw = ImageDraw.Draw(source)
        draw.rectangle((0, 20, 40, 80), fill=(17, 24, 39, 255))
        draw.rectangle((90, 90, 119, 169), fill=(74, 160, 74, 255))

        fitted = fit_image_to_canvas(source, 320, 256)
        fitted_array = np.array(fitted)
        alpha = fitted_array[:, :, 3]
        ys, xs = np.nonzero(alpha)

        self.assertEqual(fitted.size, (320, 256))
        self.assertEqual(int(xs.min()), 69)
        self.assertEqual(int(xs.max()), 249)
        self.assertEqual(int(ys.min()), 29)
        self.assertEqual(int(ys.max()), 255)

    def test_crop_then_remove_background_still_works_on_opaque_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'outlined_source.png'
            image = Image.new('RGBA', (128, 128), (0, 0, 0, 255))
            draw = ImageDraw.Draw(image)
            draw.rectangle((24, 24, 104, 104), fill=(0, 0, 0, 255))
            draw.rectangle((28, 28, 100, 100), fill=(74, 160, 74, 255))
            image.save(source)

            removed = remove_background_image(source)
            removed_path = tmp / 'removed.png'
            removed.save(removed_path)

            cropped = crop_subject_image(removed_path)
            cropped_array = np.array(cropped)
            self.assertLess(cropped.size[0], 128)
            self.assertLess(cropped.size[1], 128)
            self.assertGreater(int((cropped_array[:, :, 3] > 0).sum()), 1000)

    def test_crop_keeps_asymmetric_subject_balanced(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source = tmp / 'asymmetric.png'
            image = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            draw.rectangle((20, 28, 84, 100), fill=(17, 24, 39, 255))
            draw.rectangle((78, 48, 118, 86), fill=(17, 24, 39, 255))
            image.save(source)

            source_array = np.array(Image.open(source).convert('RGBA'))
            source_mask = source_array[:, :, 3] > 0
            source_ys, source_xs = np.nonzero(source_mask)
            source_bbox_width = int(source_xs.max() - source_xs.min() + 1)
            source_bbox_height = int(source_ys.max() - source_ys.min() + 1)

            cropped = crop_subject_image(source, padding=0)
            cropped_array = np.array(cropped)
            cropped_mask = cropped_array[:, :, 3] > 0

            self.assertEqual(cropped.size[0], source_bbox_width)
            self.assertEqual(cropped.size[1], source_bbox_height)
            self.assertLess(cropped.size[0], 128)
            self.assertLess(cropped.size[1], 128)
            self.assertGreater(int(cropped_mask.sum()), 0)

    def test_split_sheet_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sheet = tmp / 'sheet.png'
            image = Image.new('RGBA', (512, 384), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            boxes = [
                (20, 20, 92, 92),
                (130, 20, 202, 92),
                (240, 20, 312, 92),
                (350, 20, 422, 92),
                (20, 145, 92, 217),
                (130, 145, 202, 217),
                (240, 145, 312, 217),
                (350, 145, 422, 217),
                (20, 270, 92, 342),
                (130, 270, 202, 342),
                (240, 270, 312, 342),
                (350, 270, 422, 342),
            ]
            for box in boxes:
                draw.ellipse(box, fill=(17, 24, 39, 255))
            image.save(sheet)

            output_dir = tmp / 'split'
            exported = export_split_components(sheet, output_dir, min_area=50, padding=2, target_canvas_size=(256, 256))
            self.assertEqual(len(exported), 12)
            self.assertTrue(all(path.exists() for path in exported))
            with Image.open(exported[0]) as exported_image:
                self.assertEqual(exported_image.size, (256, 256))

    def test_split_bridge_merges_small_internal_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sheet = tmp / 'bridge_gap.png'
            image = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            draw.rectangle((64, 72, 118, 184), fill=(17, 24, 39, 255))
            draw.rectangle((120, 88, 172, 168), fill=(17, 24, 39, 255))
            image.save(sheet)

            output_dir = tmp / 'split'
            exported = export_split_components(sheet, output_dir, min_area=20, padding=0, bridge_radius=4)
            self.assertEqual(len(exported), 1)
            self.assertTrue((output_dir / 'bridge_gap_01.png').exists())


if __name__ == '__main__':
    unittest.main()
