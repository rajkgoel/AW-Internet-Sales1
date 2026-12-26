"""PharmaLens: multi-modal RAG over FDA drug labels."""

# Trust the operating system's certificate store (needed behind HTTPS-inspecting
# corporate proxies, whose root certificate Python's bundled list doesn't include).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass
