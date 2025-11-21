import bcrypt
import jwt
import time

SECRET_KEY = "supersecretkey123"

users = {
    "admin": bcrypt.hashpw("password123".encode(), bcrypt.gensalt())
}

def authenticate(username, password):
    if username in users and bcrypt.checkpw(password.encode(), users[username]):
        token = jwt.encode({"user": username, "exp": time.time()+3600}, SECRET_KEY, algorithm="HS256")
        return token
    return None
