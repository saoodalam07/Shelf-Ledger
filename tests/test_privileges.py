"""app_user holds least privilege: working rights on data, none on the schema."""

import pytest
from psycopg import errors


def test_app_user_can_insert_and_update_regular_tables(app_conn):
    sku_id = app_conn.execute(
        "INSERT INTO sku (barcode, name, price) VALUES ('8964000000002', 'Noodles', 30) "
        "RETURNING sku_id"
    ).fetchone()[0]
    app_conn.execute("UPDATE sku SET price = 35 WHERE sku_id = %s", (sku_id,))


def test_app_user_cannot_delete_catalog_rows(app_conn):
    app_conn.execute("INSERT INTO sku (barcode, name, price) VALUES ('8964000000003', 'x', 1)")
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM sku")


def test_app_user_can_delete_retention_tables(app_conn):
    # evidence, person_track and cart_line are deletable by design (retention rules)
    app_conn.execute("DELETE FROM evidence")
    app_conn.execute("DELETE FROM person_track")
    app_conn.execute("DELETE FROM cart_line WHERE false")  # the right is what is tested


def test_app_user_cannot_create_tables(app_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("CREATE TABLE sneaky (id int)")


def test_app_user_cannot_read_migration_history(app_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("SELECT * FROM alembic_version")


def test_app_user_is_not_superuser(app_conn):
    is_super, can_create_role, can_create_db = app_conn.execute(
        "SELECT rolsuper, rolcreaterole, rolcreatedb FROM pg_roles WHERE rolname = current_user"
    ).fetchone()
    assert (is_super, can_create_role, can_create_db) == (False, False, False)
