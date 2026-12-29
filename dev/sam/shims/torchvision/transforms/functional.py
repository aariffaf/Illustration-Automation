"""stand-in for the two calls MobileSAM makes on a numpy picture: to_pil_image + resize((h, w)) (bilinear, as torchvision)."""
from PIL import Image


def to_pil_image(a):
    return Image.fromarray(a)


def resize(img, size):
    h, w = size
    return img.resize((w, h), Image.BILINEAR)
