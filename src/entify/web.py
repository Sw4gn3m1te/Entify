import ipaddress
import mimetypes
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from entify.storage import DATA_DIR

STATIC_DIR = Path(__file__).parent / "static"
CERT_DIR = DATA_DIR / "classify" / "collect-cert"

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
        return FileResponse(STATIC_DIR / page / "index.html")

    app.mount(f"/{page}", StaticFiles(directory=STATIC_DIR / page), name=page)
    app.mount("/common", StaticFiles(directory=STATIC_DIR / "common"), name="common")
    return app


async def read_body(request: Request, limit):
    """The request body; raises a 400 HTTPException if it is missing or larger than limit."""
    length = int(request.headers.get("content-length") or 0)
    if not 0 < length <= limit:
        raise HTTPException(400, "missing or too large request body")
    return await request.body()


def serve(app, host, port, cert_file=None, key_file=None):
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning", ssl_certfile=cert_file, ssl_keyfile=key_file)


def serve_phone_page(app, name, host, port, cert_file=None, key_file=None):
    """Serves a page for a phone over HTTPS, which phone browsers need for the camera; without a certificate it
    uses a self-signed one for host."""
    if not cert_file:
        cert_file, key_file = self_signed_certificate(host)
    print(f"Open https://{host}:{port}/ on the phone (stop with Ctrl+C)")
    print("The phone warns about the self-signed certificate once: open the advanced options and continue.")
    print("If the phone cannot connect, allow the port once in an admin shell:\n"
          f'  netsh advfirewall firewall add rule name="entify {name}" dir=in action=allow protocol=TCP '
          f"localport={port}")
    serve(app, host, port, str(cert_file), str(key_file))


def certificate_hosts(cert_file):
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(Path(cert_file).read_bytes())
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return {str(name.value) for name in names}


def self_signed_certificate(host):
    cert_file, key_file = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
    if cert_file.is_file() and key_file.is_file() and host in certificate_hosts(cert_file):
        return cert_file, key_file
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    names = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    try:
        address = ipaddress.ip_address(host)
        if str(address) != "127.0.0.1":
            names.append(x509.IPAddress(address))
    except ValueError:
        if host != "localhost":
            names.append(x509.DNSName(host))
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "entify")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject).issuer_name(subject).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .sign(key, hashes.SHA256())
    )
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    key_file.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"Created a self-signed certificate for {host} in {CERT_DIR}")
    return cert_file, key_file
