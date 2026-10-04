#!/usr/bin/env bash
# Creates the two least-privilege database roles. Idempotent.
#   migration_owner: owns the database and every object in it; runs migrations only.
#   app_user:        what services connect as; gets only the grants set by migrations.
#
# Runs automatically on first container start (docker-entrypoint-initdb.d).
# CI and local non-Docker setups run it directly, with PGHOST/PGPASSWORD set.
set -euo pipefail

: "${POSTGRES_USER:?POSTGRES_USER is required}"
: "${POSTGRES_DB:?POSTGRES_DB is required}"
: "${MIGRATION_OWNER_PASSWORD:?MIGRATION_OWNER_PASSWORD is required}"
: "${APP_USER_PASSWORD:?APP_USER_PASSWORD is required}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -v mo_pw="$MIGRATION_OWNER_PASSWORD" -v app_pw="$APP_USER_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE migration_owner LOGIN PASSWORD %L', :'mo_pw')
 WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'migration_owner') \gexec
SELECT format('CREATE ROLE app_user LOGIN PASSWORD %L', :'app_pw')
 WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') \gexec

-- Keep passwords in sync if the script is re-run with new values
SELECT format('ALTER ROLE migration_owner PASSWORD %L', :'mo_pw') \gexec
SELECT format('ALTER ROLE app_user PASSWORD %L', :'app_pw') \gexec

-- Neither role can create roles or databases, or bypass row security
ALTER ROLE migration_owner NOSUPERUSER NOCREATEDB NOCREATEROLE;
ALTER ROLE app_user NOSUPERUSER NOCREATEDB NOCREATEROLE;

SELECT format('ALTER DATABASE %I OWNER TO migration_owner', current_database()) \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', current_database()) \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO app_user', current_database()) \gexec

-- Schema public: owned by migration_owner via database ownership; app_user may only use it
ALTER SCHEMA public OWNER TO migration_owner;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO app_user;
SQL
