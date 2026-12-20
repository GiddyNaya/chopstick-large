"""A local web demo: talk to Chopstick v1 Large in the browser.

    pip install "chopstick-large[web] @ git+https://github.com/GiddyNaya/chopstick-large"
    chopstick-large-web        # then open http://127.0.0.1:8010

The page, the protocol and the settings (CHOPSTICK_HOST, CHOPSTICK_PORT, CHOPSTICK_VOICE,
CHOPSTICK_PROMPT, ...) are those of the Chopstick v1 demo; only the model behind them differs.
"""

from __future__ import annotations

import os

import chopstick.web.server as base
import uvicorn
from fastapi.responses import HTMLResponse

from .. import ChopstickLarge

base.Chopstick = ChopstickLarge
PORT = int(os.environ.get("CHOPSTICK_PORT", "8010"))
app = base.app

# The same page under this model's name.
app.router.routes[:] = [route for route in app.router.routes if getattr(route, "path", None) != "/"]


@app.get("/")
async def index() -> HTMLResponse:
    page = (base.STATIC / "index.html").read_text().replace("Chopstick v1", "Chopstick v1 Large")
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})


def main() -> None:
    host = "127.0.0.1" if base.HOST == "0.0.0.0" else base.HOST
    print(f"Chopstick v1 Large web demo: http://{host}:{PORT}", flush=True)
    uvicorn.run(app, host=base.HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
