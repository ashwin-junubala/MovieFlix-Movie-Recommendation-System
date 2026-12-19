from database import init_db, create_user, verify_user

init_db()

success, message = create_user(
    "testuser",
    "test@example.com",
    "TestPassword123"
)

print(message)

user = verify_user(
    "testuser",
    "TestPassword123"
)

print("Login successful:", user is not None)