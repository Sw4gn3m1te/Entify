import mimetypes
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .certificates import get_self_signed_certificate

STATIC_DIR = Path(__file__).parent.joinpath("static")

# Windows can map .js to text/plain in the registry, which browsers refuse for module scripts.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def page_app(title, page):
    """A FastAPI app that serves static/<page>/index.html at / and the files of static/<page> and static/common."""
    app = FastAPI(title=title)

    @app.middleware("http")
    async def no_store(request, call_next):
        # The pages share one address and port, so a cached page may belong to another one.
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR.joinpath(page, "index.html"))

    app.mount(f"/{page}", StaticFiles(directory=STATIC_DIR.joinpath(page)), name=page)
    app.mount("/common", StaticFiles(directory=STATIC_DIR.joinpath("common")), name="common")
    return app


async def read_body(request: Request, limit):
    """The request body; raises a 400 HTTPException if it is missing or larger than limit."""
    length = request.headers.get("content-length", "")
    if not length.isdigit() or not 0 < int(length) <= limit:
        raise HTTPException(400, "missing or too large request body")
    return await request.body()


def serve(app, host, port, cert_file=None, key_file=None):
    uvicorn.run(app, host=host, port=port, log_level="warning", ssl_certfile=cert_file, ssl_keyfile=key_file)


def serve_phone_page(app, name, host, port, cert_file=None, key_file=None):
    """Serves a page for a phone over HTTPS, which phone browsers need for the camera; without a certificate it
    uses a self-signed one for host."""
    if not cert_file:
        cert_file, key_file = get_self_signed_certificate(host)
    print(f"Open https://{host}:{port}/ on the phone (stop with Ctrl+C)")
    print("The phone warns about the self-signed certificate once: open the advanced options and continue.")
    print("If the phone cannot connect, allow the port once in an admin shell:\n"
          f'  netsh advfirewall firewall add rule name="entify {name}" dir=in action=allow protocol=TCP '
          f"localport={port}")
    serve(app, host, port, str(cert_file), str(key_file))
