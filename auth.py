
import re

from database import create_user, verify_user


def signup_user(username, email, password, confirm_password):

    username = username.strip()
    email = email.strip().lower()

    if not username or not email or not password:
        return False, "Please fill in all fields."

    if len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter a valid email address."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    if password != confirm_password:
        return False, "Passwords do not match."

    return create_user(username, email, password)


def login_user(login_value, password):

    if not login_value.strip() or not password:
        return None

    return verify_user(login_value.strip(), password)
