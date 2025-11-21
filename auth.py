# auth.py
import bcrypt, jwt, time
from db import get_db, User
from sqlalchemy.exc import IntegrityError

SECRET_KEY = "replace-this-with-long-secret"  # change for submission

def create_user(username, password, role="user"):
    db = get_db()
    ph = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    user = User(username=username, password_hash=ph, role=role)
    try:
        db.add(user); db.commit(); db.refresh(user)
        return user
    except IntegrityError:
        db.rollback()
        return None

def verify_user(username, password):
    db = get_db()
    user = db.query(User).filter(User.username==username).first()
    if not user:
        return None
    if bcrypt.checkpw(password.encode(), user.password_hash.encode()):
        payload = {"user": user.username, "role": user.role, "iat": time.time()}
        token = jwt.encode(payload, SECRET_KEY, algorithm="HS256")
        return token
    return None

def get_user_from_token(token):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        db = get_db()
        return db.query(User).filter(User.username==payload["user"]).first()
    except Exception:
        return None
