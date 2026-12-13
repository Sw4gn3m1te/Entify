from http import HTTPStatus
from urllib.parse import urlparse

from entify.classify.identify import Identifier
from entify.classify.labels import read_labels
from entify.classify.mask import page_mask
from entify.classify.recognize import Recognizer
from entify.classify.server import PageHandler, serve

TOP = 3


def handler_class(recognizer, session):
    class TestHandler(PageHandler):
        page = "test"

        def session(self):
            return session

        def do_POST(self):
            if urlparse(self.path).path != "/api/predict":
                return self.send_error(HTTPStatus.NOT_FOUND)
            image = self.read_frame_body()
            if image is not None:
                self.send_json({"models": recognizer.recognize(image, TOP)})

    return TestHandler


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
    serve(handler_class(Recognizer(identifiers), session), host, port, cert_file, key_file)
