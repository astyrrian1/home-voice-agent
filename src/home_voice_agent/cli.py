from __future__ import annotations

import uvicorn

from .settings import Settings


def main() -> None:
    """Start the local FastAPI / WebSocket / WebRTC concierge server."""
    cfg = Settings()
    uvicorn.run(
        "home_voice_agent.main:app",
        host=cfg.listen_host,
        port=cfg.listen_port,
    )


if __name__ == "__main__":
    main()
