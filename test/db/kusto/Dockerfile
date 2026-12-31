# Local Azure Data Explorer (Kusto) emulator for end-to-end tests of graphistry/plugins/kusto.py.
# Pinned by tag and digest so every run uses the same emulator build.
FROM mcr.microsoft.com/azuredataexplorer/kustainer-linux:2026.12.30.1414-2652-090b638-master@sha256:3d33fd3085d2916c189d644b38c3bc26c04e5d9bdde1eec61436c05acbcc17a7

# Query and management endpoint: http://localhost:8080, default database NetDefaultDB.
# The emulator starts only when the container runs with ACCEPT_EULA=Y (see README.md).
EXPOSE 8080

HEALTHCHECK --interval=5s --timeout=5s --start-period=30s --retries=24 \
    CMD curl -sf -X POST http://localhost:8080/v1/rest/mgmt \
        -H 'Content-Type: application/json' -d '{"csl":".show version"}' > /dev/null || exit 1
