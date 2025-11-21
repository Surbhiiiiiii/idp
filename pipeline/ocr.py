# pipeline/ocr.py
import pytesseract
from PIL import Image
import layoutparser as lp

def image_to_text(image_path_or_pil):
    if isinstance(image_path_or_pil, str):
        img = Image.open(image_path_or_pil)
    else:
        img = image_path_or_pil
    text = pytesseract.image_to_string(img)
    return text
