# Local TigerGraph Community Edition server for end-to-end tests of graphistry/tigeristry.py.
# Pinned by tag and digest so every run uses the same server build.
FROM tigergraph/community:4.3.1@sha256:6fc837aa7232c04da1f081a9b7a2d7c2e9776919c1394d49a1dd4cf2e1fce640

# 9000: RESTPP (installed queries, g.gsql_endpoint). 14240: GSQL server and GraphStudio (g.gsql).
EXPOSE 9000 14240

# The image's entrypoint starts every service with `gadmin start all`; this waits until both ports answer.
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=30 \
    CMD curl -fsS http://localhost:9000/echo > /dev/null \
        && curl -fsS http://localhost:14240/api/ping > /dev/null || exit 1
