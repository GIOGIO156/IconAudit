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

            cropped = crop_subject_image(source, padding=0, target_canvas_size=(256, 256))
            self.assertEqual(cropped.size, (256, 256))

            removed = remove_background_image(source, target_canvas_size=(300, 180))
            self.assertEqual(removed.size, (300, 180))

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
