"""Dataset helpers for train.ipynb.

These live in a module (not in the notebook) because PyTorch's DataLoader workers on
macOS/Windows start fresh processes that can't see classes defined inside a notebook.
"""
from PIL import Image, ImageOps
from torch.utils.data import Dataset

try:  # lets the own-photo test set include iPhone .HEIC files
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def load_image(path):
    """Open an image as RGB, applying the EXIF rotation phone cameras store."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class ImageDF(Dataset):
    """Images from a DataFrame with `path` and `label` columns."""

    def __init__(self, frame, tf):
        self.paths, self.labels, self.tf = frame.path.tolist(), frame.label.tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(load_image(self.paths[i])), self.labels[i]


# ---------------------------------------------------------------------------
# Synthetic corruptions for the robustness test (section 9 of train.ipynb).
# Each one mimics something that happens to a casual phone photo. They are
# deterministic so every model is tested on exactly the same images, and they
# are plain functions/classes so DataLoader workers can pickle them.

import io
from PIL import ImageDraw, ImageEnhance, ImageFilter


def _blur(img):          # out of focus / camera shake
    return img.filter(ImageFilter.GaussianBlur(radius=max(img.size) / 150))


def _dark(img):          # dusk or underexposed
    return ImageEnhance.Brightness(img).enhance(0.35)


def _bright(img):        # overexposed, washed-out sky
    return ImageEnhance.Brightness(img).enhance(1.8)


def _low_contrast(img):  # haze / fog
    return ImageEnhance.Contrast(img).enhance(0.4)


def _grayscale(img):
    return img.convert("L").convert("RGB")


def _jpeg(img):          # heavy compression (messaging apps)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=10)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _tilt(img):          # phone held at an angle
    return img.rotate(20, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))


def _zoom(img):          # only part of the building in frame
    w, h = img.size
    return img.crop((int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.75)))


def _occlude(img):       # tree / pedestrian / truck blocking part of the view
    # gray box over 45% of the width x 65% of the height = about 29% of the image area
    img = img.copy()
    w, h = img.size
    ImageDraw.Draw(img).rectangle([int(w * 0.1), int(h * 0.35), int(w * 0.55), int(h * 1.0)], fill=(90, 90, 90))
    return img


CORRUPTIONS = {
    "clean": lambda img: img,
    "blur": _blur, "dark": _dark, "overexposed": _bright, "low contrast": _low_contrast,
    "grayscale": _grayscale, "jpeg q=10": _jpeg, "tilt 20deg": _tilt,
    "zoom (center 50%)": _zoom, "occlusion": _occlude,
}


class Corrupt:
    """Transform: apply the named corruption, then `then` (e.g. the eval transform)."""

    def __init__(self, name, then):
        self.name, self.then = name, then

    def __call__(self, img):
        return self.then(img if self.name == "clean" else CORRUPTIONS[self.name](img))
