# PostgreSQL Gold Sync Runbook

## Security boundary

`scripts/provision_postgres_sync_role.py` is the only operational entrypoint that
creates or migrates the `crypto_loader` and `crypto_loader_sync` schemas and their
tables. Run it with a PostgreSQL administrator identity. The schemas and tables
remain owned by that administrator.

Normal `gold-sync-postgres` execution connects as `crypto_writer` to database
`crypto_loader`. It synchronizes only the four canonical historical datasets
`gold.history.full.m1`, `.m5`, `.m30`, and `.h1`; extended, live, and other Gold
datasets are intentionally excluded. Their PostgreSQL tables live in schema
`crypto_loader`; sync checkpoints and row digests live separately in
`crypto_loader_sync`. The writer validates the
PR-85 catalog metadata and performs DML; it never creates, alters, or drops a schema
or table. Consumer applications connect as `crypto_reader`, which has `SELECT` only
on tables in schema `crypto_loader` and no access to sync metadata.

The writer role is `LOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE
NOREPLICATION NOBYPASSRLS`. It has:

- `USAGE` on `crypto_loader` and `crypto_loader_sync`, without `CREATE`.
- `SELECT, INSERT, UPDATE, DELETE` on registered consumer tables.
- `SELECT, INSERT, UPDATE, DELETE` on `crypto_loader_sync.gold_row_hashes`.
- `SELECT, INSERT, UPDATE` on `crypto_loader_sync.gold_sync_state`.

The reader role is also a constrained `LOGIN NOINHERIT NOSUPERUSER NOCREATEDB
NOCREATEROLE NOREPLICATION NOBYPASSRLS` role. It receives `USAGE` on
`crypto_loader` and `SELECT` on its registered consumer tables only. It receives no
schema or table privileges in `crypto_loader_sync`.

No runtime role membership or `PUBLIC` table grant is permitted in the two owned
schemas.

## Runtime timeouts

`gold-sync-postgres` requires positive bounded timeout settings. The defaults are
`PGCONNECT_TIMEOUT_S=10`, `PGLOCK_TIMEOUT_MS=5000`, `PGSTATEMENT_TIMEOUT_MS=3600000`,
and `PGIDLE_IN_TRANSACTION_SESSION_TIMEOUT_MS=3600000`. The connection timeout is
applied before connecting; the remaining settings are applied in the UTC session
before catalog reads or DML. Invalid or non-positive values fail configuration.

## Parallelism and memory

Independent Gold lineages are reconciled with at most two workers by default.
Set `PGSYNC_MAX_WORKERS=1` to force serial execution; values above `2` are rejected.
To cap peak memory, a lineage with an estimated source working set above 2 GiB is
always processed alone. The estimate uses Parquet size and row/column counts. Source
Parquet is read in streaming batches, and delta planning uses sorted merge scans
instead of full-size key dictionaries. Each lineage remains its own atomic
transaction; after a failure, rerunning safely resumes from committed checkpoints.

## Administrator bootstrap

Export the protected settings in the administrator's process environment:

```bash
export PGHOST=10.10.1.3
export PGPORT=5432
export PGDATABASE=crypto_loader
export PGADMINUSER=postgres-admin
export PGADMINPASSWORD
export PGPASSWORD
export GOLD_ROOT=/absolute/path/to/lake/gold
python scripts/provision_postgres_sync_role.py
```

`PGADMINPASSWORD` authenticates the administrator connection. `PGPASSWORD` is the
writer-role password to install; the existing `crypto_reader` password is preserved.
Neither administrator nor writer password is accepted as a command argument,
rendered in logs, or stored in migration metadata. `GOLD_ROOT` must contain the
certified current registered Gold artifacts used to generate PR-85 bootstrap
metadata.

Provisioning is transactional and idempotent. It transfers legacy schemas owned by
`crypto_writer` or `crypto-loader` to the connected administrator, applies
deterministic table DDL, replaces writer and reader grants, and reads back exact schema
ownership, role attributes, and table grants before commit. Unexpected ownership, role
membership, or grants fail closed.

Run administrator provisioning after a registered Gold schema change and before
starting runtime synchronization. A runtime catalog mismatch is a migration-required
error; do not grant `CREATE` or move DDL into `gold-sync-postgres` as a workaround.

## Permission verification

The real permission probes require isolated test credentials:

```bash
export TEST_POSTGRES_ADMIN_DSN
export TEST_POSTGRES_RUNTIME_DSN
python -m pytest --no-cov -q tests/test_postgres_runtime_privileges.py
```

The runtime DSN must authenticate exactly as `crypto_writer`. The probes create an
administrator-owned temporary consumer table, verify runtime insert/update/select/
delete, prove runtime create/alter/drop failures, and remove the probe table. They
also read back exact schema ownership, role attributes, and table grants.

## Production Reconstruction Or Certification

Run `postgres-live-conformance` first and retain its sanitized PR-101 report. Then
run the guarded command with the certified current Gold root:

```bash
python main.py postgres-production-reconstruction \
	--current-report artifacts/acceptance/postgres-live-conformance-v2.json \
	--gold-root /absolute/path/to/lake/gold \
	--evidence-file artifacts/acceptance/postgres-production-reconstruction-v2.json
```

A `PASS` report chooses `no-op-certification`; no operator adapter, maintenance
window, backup, bootstrap, replay, or schema mutation is used. The command performs
an independent live conformance check and writes only sanitized PR-102 evidence.

For a report that fails only `owned-catalog` or `lineage:*` checks in the `catalog`
or `data` categories, provide an operator-reviewed adapter factory in
`module:callable` form. It must implement the `ReconstructionAdapter` protocol in
`application.services.postgres_reconstruction` and may reconstruct only
`crypto_loader` and `crypto_loader_sync`.

```bash
python main.py postgres-production-reconstruction \
	--current-report artifacts/acceptance/postgres-live-conformance-v2.json \
	--gold-root /absolute/path/to/lake/gold \
	--adapter-factory operations.postgres_reconstruction:create_adapter
```

The adapter disables scheduling; obtains host and PostgreSQL exclusion; validates
the configured endpoint/database; creates and verifies a timestamped backup of the
two owned schemas; reconstructs schemas and DML-only runtime access; bootstraps
certified Gold; and runs a zero-mutation replay. The scheduler is restored only
after the independent verifier passes and replay completes. Permission, timeout,
configuration, endpoint, source, temporal, or unrelated-object failures hard-stop.
