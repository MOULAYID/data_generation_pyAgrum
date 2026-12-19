"""PostgreSQL connection settings for the generator."""

import os


def database_settings(storing_option):
    """Return connection arguments without consulting PostgreSQL settings in CSV mode."""
    if storing_option == 0:
        return dict(host=None, user=None, password=None, port=None)
    if storing_option not in (1, 2):
        raise ValueError("storing_option must be 0 (CSV), 1 (PostgreSQL), or 2 (both)")

    user = os.environ.get("PGUSER")
    password = os.environ.get("PGPASSWORD")
    if not user or not password:
        raise ValueError("Set PGUSER and PGPASSWORD before selecting PostgreSQL output")
    try:
        port = int(os.environ.get("PGPORT", "5432"))
    except ValueError:
        raise ValueError("PGPORT must be a number between 1 and 65535") from None
    if not 1 <= port <= 65535:
        raise ValueError("PGPORT must be a number between 1 and 65535")

    return dict(host=os.environ.get("PGHOST") or "localhost", user=user, password=password, port=port)
