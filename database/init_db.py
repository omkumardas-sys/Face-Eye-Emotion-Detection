"""
Technology : Standalone database initializer CLI
File       : database/init_db.py
Purpose    : Initialize database tables independently of the backend and frontend services.

Run: python -m database.init_db
"""

from sqlalchemy.engine import make_url

from database.config import check_db_connection, get_database_url, init_db


def main():
    """Initialize schema and verify connectivity."""
    init_db()
    connected = check_db_connection()
    safe_url = make_url(get_database_url()).render_as_string(hide_password=True)
    print(f"Database URL : {safe_url}")
    print(f"Connected    : {connected}")
    print("Tables ready : detection_logs")


if __name__ == "__main__":
    main()
