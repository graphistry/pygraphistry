# Local Gremlin Server (Apache TinkerPop) for end-to-end tests of graphistry/gremlin.py.
# Pinned by tag and digest so every run uses the same server build.
FROM tinkerpop/gremlin-server:3.8.3@sha256:da9c630bd8c524d8e97c974b3701072ed19a98676d6c70d00b0486d1737e2df1

# Default config: in-memory TinkerGraph bound to the traversal source `g`,
# WebSocket endpoint at ws://localhost:8182/gremlin.
EXPOSE 8182

# The image's entrypoint binds the server to the container's own IP, not localhost.
HEALTHCHECK --interval=5s --timeout=3s --start-period=20s --retries=12 \
    CMD nc -z "$(hostname -i)" 8182 || exit 1

CMD ["conf/gremlin-server.yaml"]
