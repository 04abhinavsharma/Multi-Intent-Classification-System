"""Techathon multi-agent system."""

import os
from pathlib import Path

# Corporate-network friendliness:
# Behind a TLS-intercepting proxy, the default `certifi` bundle doesn't trust the
# corporate root CA -- HuggingFace, OpenAI, and most external calls fail with
# CERTIFICATE_VERIFY_FAILED. `truststore` routes Python's SSL through the OS
# certificate store (Windows / macOS / Linux), which DOES have the corporate root.
# Safe to enable everywhere; set TECHATHON_SKIP_TRUSTSTORE=1 to opt out.
if not os.environ.get("TECHATHON_SKIP_TRUSTSTORE"):
    try:
        import truststore  # type: ignore[import-not-found]

        truststore.inject_into_ssl()
    except ImportError:
        pass

# Auto-load .env if present so the user doesn't have to source it manually
# before every run. Walks up from CWD looking for `.env`. Existing env vars
# always win, so production deployments that inject vars another way are safe.
try:
    from dotenv import load_dotenv  # type: ignore[import-not-found]

    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)
except ImportError:
    pass

__version__ = "0.1.0"
