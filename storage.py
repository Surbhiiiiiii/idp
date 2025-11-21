# storage.py
import os
from datetime import datetime

BASE_DIR = os.path.join(os.path.dirname(__file__), "storage")
os.makedirs(BASE_DIR, exist_ok=True)

def save_uploaded_file(file_obj, filename, owner_username):
    # file_obj is a file-like object returned by gradio (temp path or file object)
    owner_dir = os.path.join(BASE_DIR, owner_username)
    os.makedirs(owner_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    safe_name = f"{ts}_{filename}"
    path = os.path.join(owner_dir, safe_name)
    # file_obj might be a tempfile path (Gradio) or bytes
    if hasattr(file_obj, "name"):
        # copy file
        with open(file_obj.name, "rb") as fr, open(path, "wb") as fw:
            fw.write(fr.read())
    else:
        with open(path, "wb") as fw:
            fw.write(file_obj.read())
    return path
