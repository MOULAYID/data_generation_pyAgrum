"""Regression tests; no PostgreSQL server or real credentials are used."""
import ast
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from src.database_config import database_settings

ROOT = Path(__file__).resolve().parents[1]


def notebook_config():
    # The published notebook is standalone; load just the settings function, not output cells.
    notebook = json.loads((ROOT / "notebooks/mar_datasets_generation.ipynb").read_text())
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if "def database_settings(" in source:
            fn = next(n for n in ast.parse(source).body
                      if isinstance(n, ast.FunctionDef) and n.name == "database_settings")
            env = {"os": os}
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "<notebook settings>", "exec"), env)
            return env["database_settings"]
    raise AssertionError("Notebook settings function not found")


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.settings = (database_settings, notebook_config())

    def test_csv_ignores_all_postgres_settings(self):
        with patch.dict(os.environ, {"PGPORT": "unused"}, clear=True):
            for settings in self.settings:
                self.assertEqual(settings(0), dict(host=None, user=None, password=None, port=None))

    def test_both_database_modes_require_both_credentials(self):
        for config in ({}, {"PGUSER": "test-role"}, {"PGPASSWORD": "test-only"}):
            with patch.dict(os.environ, config, clear=True):
                for settings in self.settings:
                    for mode in (1, 2):
                        with self.assertRaisesRegex(ValueError, "PGUSER and PGPASSWORD"):
                            settings(mode)

    def test_uses_environment_without_reinterpreting_password(self):
        with patch.dict(os.environ, {"PGUSER": "test-role", "PGPASSWORD": "test@only:/#"}, clear=True):
            for settings in self.settings:
                self.assertEqual(settings(1), dict(host="localhost", user="test-role",
                                                    password="test@only:/#", port=5432))
                with patch.dict(os.environ, {"PGPORT": "5433", "PGHOST": "example.invalid"}):
                    self.assertEqual(settings(2)["port"], 5433)
                    self.assertEqual(settings(2)["host"], "example.invalid")

    def test_invalid_mode_or_port(self):
        for settings in self.settings:
            with self.assertRaisesRegex(ValueError, "storing_option"):
                settings(3)
            for port in ("", "zero", "0", "65536"):
                with patch.dict(os.environ, {"PGUSER": "test", "PGPASSWORD": "test-only", "PGPORT": port}):
                    with self.assertRaisesRegex(ValueError, "PGPORT"):
                        settings(1)


class StorageTests(unittest.TestCase):
    def test_database_creation_uses_bound_lookup_and_quoted_identifier(self):
        from psycopg2 import sql
        from src import data_generation as gen
        with patch.object(gen.psycopg2, "connect") as connect:
            cursor = connect.return_value.cursor.return_value.__enter__.return_value
            cursor.fetchone.return_value = None
            name = "Study-2026"
            gen._ensure_database("localhost", "test", "test-only", 5432, name)
            lookup, create = cursor.execute.call_args_list
            self.assertEqual(lookup.args[1], (name,))
            self.assertEqual(create.args[0], sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
            connect.return_value.close.assert_called_once()

    def test_replace_and_rollback_on_write_error(self):
        import pandas as pd
        from sqlalchemy import create_engine, text
        from src import data_generation as gen
        engine = create_engine("sqlite://")
        args = ("Demo-Set", "test", "test@only:/#", "localhost", 5432, "demo")
        try:
            with patch.object(gen, "create_engine", return_value=engine) as factory, patch.object(engine, "dispose"):
                gen.create_table_from_dataframe(pd.DataFrame({"value": [1]}), *args)
                self.assertEqual(factory.call_args.args[0].password, args[2])
                gen.create_table_from_dataframe(pd.DataFrame({"value": [2]}), *args)
                with engine.connect() as conn:
                    self.assertEqual(conn.execute(text('SELECT value FROM "demo-set"')).scalars().all(), [2])
                with patch.object(pd.DataFrame, "to_sql", side_effect=ValueError("test write error")):
                    with self.assertRaisesRegex(ValueError, "test write error"):
                        gen.create_table_from_dataframe(pd.DataFrame({"value": [3]}), *args)
                with engine.connect() as conn:
                    self.assertEqual(conn.execute(text('SELECT value FROM "demo-set"')).scalars().all(), [2])
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
