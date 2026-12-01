"""Gunicorn / flask entrypoint.

Run locally:
    python -m app.wsgi
or:
    gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 8 'app.wsgi:app'

One worker is deliberate: the single-conversion guarantee is enforced by
in-process state.  Threads let saves and status polling continue while a
conversion runs in the background.
"""

from __future__ import annotations

import os

from .web import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
