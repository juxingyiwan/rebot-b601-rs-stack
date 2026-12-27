#!/usr/bin/env python3
"""Generate an exact-size A4 SVG ChArUco board; print at 100% scale."""
import argparse
from pathlib import Path
import cv2
from calibration import Calibrator


def generate(output, squares_x=5, squares_y=7, square_mm=30, marker_mm=22, dictionary='DICT_4X4_50', legacy=False):
    cal = Calibrator(squares_x, squares_y, square_mm, marker_mm, dictionary, legacy)
    width, height = squares_x * square_mm, squares_y * square_mm
    if width > 190 or height > 260:
        raise ValueError('此版生成器要求棋盘尺寸适合 A4 页面留边')
    # Use the OpenCV raster only to determine exact binary runs; output vector rectangles.
    w, h = round(width * 10), round(height * 10)
    board = cal.board.generateImage((w, h), marginSize=0, borderBits=1)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
             '<rect width="210" height="297" fill="white"/>',
             f'<g transform="translate({(210-width)/2},{(297-height)/2}) scale({width/w},{height/h})" fill="black">']
    for y, row in enumerate(board):
        start = None
        for x, value in enumerate(list(row) + [255]):
            if value == 0 and start is None:
                start = x
            elif value != 0 and start is not None:
                lines.append(f'<rect x="{start}" y="{y}" width="{x-start}" height="1"/>')
                start = None
    lines.extend(['</g>', '<g font-family="sans-serif" font-size="3.2" text-anchor="middle" fill="black">',
                  f'<text x="105" y="15">ChArUco {squares_x}x{squares_y} | square {square_mm:g} mm | marker {marker_mm:g} mm | {dictionary}</text>',
                  '<text x="105" y="283">Print at 100%. Measure square edges before calibration.</text>', '</g></svg>'])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines))
    cv2.imwrite(str(output.with_suffix('.png')), board)
    print(f'Saved {output}; physical board {width:g} x {height:g} mm')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='assets/charuco_A4_5x7_30mm.svg')
    p.add_argument('--squares-x', type=int, default=5)
    p.add_argument('--squares-y', type=int, default=7)
    p.add_argument('--square-mm', type=float, default=30)
    p.add_argument('--marker-mm', type=float, default=22)
    p.add_argument('--dictionary', default='DICT_4X4_50')
    p.add_argument('--legacy', action='store_true')
    a = p.parse_args()
    generate(a.output, a.squares_x, a.squares_y, a.square_mm, a.marker_mm, a.dictionary, a.legacy)
