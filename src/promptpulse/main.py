"""Entry point: `promptpulse` or `python -m promptpulse.main`."""

from __future__ import annotations

import uvicorn

from promptpulse.app import create_app
from promptpulse.config import get_settings
from promptpulse.logging_setup import configure_logging


def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    # One worker per container: OTel metrics live in process memory. Scale with replicas.
    uvicorn.run(
        create_app(settings), host=settings.host, port=settings.port, log_config=None,
        proxy_headers=True, timeout_graceful_shutdown=15,
    )  # fmt: skip


if __name__ == "__main__":
    run()
