import io
import ipaddress
import json
import ssl
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image

from entify.classify.paths import CLASSIFY_DIR
from entify.images import open_upright

STATIC_DIR = Path(__file__).parent / "static"
CERT_DIR = CLASSIFY_DIR / "collect-cert"
MAX_FRAME_BYTES = 10 * 1024 * 1024
MAX_FRAME_SIDE = 1920


def read_frame(data):
    """A camera frame sent by a page, at most MAX_FRAME_SIDE pixels wide and high; raises OSError if it is no image."""
    image = open_upright(io.BytesIO(data))
    image.thumbnail((MAX_FRAME_SIDE, MAX_FRAME_SIDE), Image.Resampling.BILINEAR)
    return image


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


class PageHandler(SimpleHTTPRequestHandler):
    """Serves the page named by `page` at / with the shared static files and session() at /api/session; subclasses
    answer the other /api/ routes."""

    page = ""
    # Windows can map .js to text/plain in the registry, which browsers refuse for module scripts.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".css": "text/css"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        # collect and test serve different pages at the same address, so a cached page may belong to the other one.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self, limit):
        """The request body, or None after answering with an error if it is missing or larger than limit."""
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= limit:
            self.send_json({"error": "missing or too large request body"}, HTTPStatus.BAD_REQUEST)
            return None
        return self.rfile.read(length)

    def read_frame_body(self):
        """The camera frame in the request body, or None after answering with an error."""
        data = self.read_body(MAX_FRAME_BYTES)
        if data is None:
            return None
        try:
            return read_frame(data)
        except OSError:
            self.send_json({"error": "not an image"}, HTTPStatus.BAD_REQUEST)
            return None

    def do_GET(self):
        path = urlparse(self.path).path
        if path.startswith("/api/"):
            return self.api_get(path)
        if path == "/":
            self.path = f"/{self.page}/index.html"
        super().do_GET()

    def api_get(self, path):
        if path != "/api/session":
            return self.send_error(HTTPStatus.NOT_FOUND)
        self.send_json(self.session())

    def session(self):
        return {}


def serve(handler, host, port, cert_file=None, key_file=None):
    if not cert_file:
        cert_file, key_file = self_signed_certificate(host)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_file, key_file)
    server = ThreadingHTTPServer((host, port), handler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print(f"Open https://{host}:{port}/ on the phone (stop with Ctrl+C)")
    print("The phone warns about the self-signed certificate once: open the advanced options and continue.")
    print("If the phone cannot connect, allow the port once in an admin shell:\n"
          f'  netsh advfirewall firewall add rule name="entify {handler.page}" dir=in action=allow protocol=TCP '
          f"localport={port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
