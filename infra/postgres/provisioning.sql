-- PostgreSQL Gold sync administrator bootstrap contract.
-- Run only as the schema-owning administrator. Consumer tables are generated from
-- PR-85 bootstrap metadata by scripts/provision_postgres_sync_role.py.

-- Required role identities/attributes:
-- CREATE ROLE "crypto_writer" WITH
--   LOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
-- CREATE ROLE "crypto_reader" WITH
--   LOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;

CREATE SCHEMA IF NOT EXISTS "crypto_loader" AUTHORIZATION CURRENT_USER;
CREATE SCHEMA IF NOT EXISTS "crypto_loader_sync" AUTHORIZATION CURRENT_USER;

REVOKE ALL ON SCHEMA "crypto_loader" FROM "crypto_writer";
REVOKE ALL ON SCHEMA "crypto_loader_sync" FROM "crypto_writer";
REVOKE CREATE ON SCHEMA "crypto_loader" FROM PUBLIC;
REVOKE CREATE ON SCHEMA "crypto_loader_sync" FROM PUBLIC;
GRANT USAGE ON SCHEMA "crypto_loader" TO "crypto_writer";
GRANT USAGE ON SCHEMA "crypto_loader_sync" TO "crypto_writer";
GRANT USAGE ON SCHEMA "crypto_loader" TO "crypto_reader";
REVOKE ALL ON SCHEMA "crypto_loader_sync" FROM "crypto_reader";

-- Exact per-table grants are applied after administrator CREATE TABLE migrations:
-- consumer tables: writer SELECT, INSERT, UPDATE, DELETE; reader SELECT
-- crypto_loader_sync.gold_row_hashes: writer SELECT, INSERT, UPDATE, DELETE
-- crypto_loader_sync.gold_sync_state: writer SELECT, INSERT, UPDATE
