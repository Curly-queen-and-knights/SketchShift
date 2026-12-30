"""Produce a separate rehearsal set or import three trusted team exports."""
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
from PIL import Image, ImageDraw

LABELS = ('circle', 'square', 'triangle', 'star')


def decode(url):
    raw = base64.b64decode(url.split(',', 1)[1], validate=True)
    with Image.open(io.BytesIO(raw), formats=['PNG']) as im:
        if im.size != (320, 320):
            raise ValueError('Expected a 320x320 pad image')
        return im.convert('L').resize((32, 32), Image.Resampling.LANCZOS)


def synthetic(rng, label):
    im = Image.new('L', (320, 320))
    pen = ImageDraw.Draw(im)
    x, y = (rng.randint(135, 185) for _ in range(2))
    r, w = rng.randint(85, 125), rng.randint(12, 21)
    box = (x-r, y-r, x+r, y+r)
    if label == 'circle':
        pen.ellipse(box, outline=255, width=w)
    elif label == 'square':
        pen.rectangle(box, outline=255, width=w)
    else:
        n = 3 if label == 'triangle' else 10
        points = []
        for i in range(n):
            angle = i * 2 * math.pi / n
            radius = r * (.48 if n == 10 and i % 2 else 1)
            points.append((x+radius*math.sin(angle), y-radius*math.cos(angle)))
        pen.line(points + points[:1], fill=255, width=w, joint='curve')
    return im.resize((32, 32), Image.Resampling.LANCZOS)


def prepare(mode):
    rng = random.Random(42)
    images, seen = {}, set()
    for artist in 'ABC':
        if mode == 'team':
            obj = json.loads(Path(artist+'.json').read_text(encoding='utf8'))
            if obj['artist'] != artist or len(obj['rows']) != 80:
                raise ValueError(f'Check artist and count in {artist}.json')
        for i in range(80):
            label = LABELS[i % 4]
            if mode == 'team':
                tag, url = obj['rows'][i]
                if tag != label:
                    raise ValueError(f'Unexpected label in {artist}, row {i+1}')
                im = decode(url)
            else:
                im = synthetic(rng, label)
            key = hashlib.sha256(im.tobytes()).digest()
            if key in seen or im.getextrema()[1] < 20:
                raise ValueError(f'Duplicate or blank in {artist}, row {i+1}')
            seen.add(key)
            images[Path('data')/mode/artist/label/f'{i//4:02}.png'] = im
    for path, im in images.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
    print(f'{len(images)} images in data/{mode}')


if __name__ == '__main__':
    if sys.argv[1:] not in (['practice'], ['team']):
        sys.exit('Use python prepare.py practice OR python prepare.py team')
    prepare(sys.argv[1])
