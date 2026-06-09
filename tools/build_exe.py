from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'
BUILD = ROOT / 'build'
ICON_PATH = BUILD / 'iconaudit.ico'


def make_icon() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    image = Image.new('RGBA', (256, 256), (15, 23, 42, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((18, 18, 238, 238), radius=56, fill=(15, 23, 42, 255))
    draw.rounded_rectangle((44, 44, 212, 212), radius=36, outline=(255, 255, 255, 255), width=10)
    draw.ellipse((78, 78, 178, 178), fill=(16, 185, 129, 255))
    image.save(ICON_PATH)
    return ICON_PATH


def build() -> None:
    icon = make_icon()
    command = [
        sys.executable,
        '-m',
        'PyInstaller',
        '--noconsole',
        '--onefile',
        '--name',
        'IconAudit',
        '--icon',
        str(icon),
        str(ROOT / 'run.py'),
    ]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the IconAudit executable')
    parser.parse_args()
    build()
