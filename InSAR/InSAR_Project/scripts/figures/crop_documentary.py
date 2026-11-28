import sys
from pathlib import Path

import numpy as np
from PIL import Image

THRESH = 8   # RGB level below which a pixel is considered part of the black border
PAD = 4      # pixels of margin kept around the content
MIN_COUNT = 12  # rows/columns with fewer non-black pixels are treated as border (isolated UI specks)


def crop_black(path_in: Path, path_out: Path) -> None:
    im = Image.open(path_in).convert("RGB")
    a = np.asarray(im)
    mask = a.max(axis=2) > THRESH
    rows = np.where(mask.sum(axis=1) >= MIN_COUNT)[0]
    cols = np.where(mask.sum(axis=0) >= MIN_COUNT)[0]
    if rows.size == 0:
        im.save(path_out)
        return
    r0, r1 = max(rows[0] - PAD, 0), min(rows[-1] + PAD + 1, a.shape[0])
    c0, c1 = max(cols[0] - PAD, 0), min(cols[-1] + PAD + 1, a.shape[1])
    im.crop((c0, r0, c1, r1)).save(path_out)


def main() -> None:
    src1, src2, out = map(Path, sys.argv[1:4])
    for src, sub in ((src1, "IW1"), (src2, "IW2")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.png")):
            crop_black(f, out / sub / f.name)
            print(sub, f.name)


if __name__ == "__main__":
    main()
