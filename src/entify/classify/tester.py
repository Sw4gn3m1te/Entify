from fastapi import Request
from fastapi.concurrency import run_in_threadpool

from entify.classify.frames import frame_from
from entify.classify.identify import Identifier
from entify.classify.labels import read_labels
from entify.classify.mask import page_mask
from entify.classify.recognize import Recognizer
from entify.web import page_app, serve_phone_page

TOP = 3


def create_app(recognizer, session):
    app = page_app("Entify test", "test")

    @app.get("/api/session")
    def summary():
        return session

    @app.post("/api/predict")
    async def predict(request: Request):
        image = await frame_from(request)
        return {"models": await run_in_threadpool(recognizer.recognize, image, TOP)}

    return app


def run_test(model_dirs, labels_file=None, fp32=False, host="127.0.0.1", port=1616, cert_file=None, key_file=None):
    """Serves the live test page for one or more models; the page shows the first model's mask. Raises IdentifyError
    for an unusable model and OSError or ValueError for an unreadable labels file."""
    identifiers = [Identifier(model_dir, int8=not fp32) for model_dir in model_dirs]
    first = identifiers[0]
    suggestions = read_labels(labels_file) if labels_file else sorted(
        {label for identifier in identifiers for label in identifier.labels})
    for identifier in identifiers:
        print(f"Model {identifier.model_dir} ({'fp32' if fp32 else 'int8'}), {len(identifier.labels)} labels, "
              f"mask {identifier.mask.name}")
    if any(identifier.mask.name != first.mask.name for identifier in identifiers):
        print(f"The page shows the mask {first.mask.name} of the first model; each model crops with its own mask")
    session = {
        "labels": sorted(suggestions, key=str.casefold), "models": [identifier.name for identifier in identifiers],
        "mask": page_mask(first.mask),
    }
    serve_phone_page(create_app(Recognizer(identifiers), session), "test", host, port, cert_file, key_file)
