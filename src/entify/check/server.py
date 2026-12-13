import io
import threading
import time
import webbrowser
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from entify.images import load_image, open_upright, orientation, upright_size
from entify.check.snap import BoxSnapper, Cancelled
from entify.check.store import CheckStore

STATIC_DIR = Path(__file__).parent / "static"


class CheckObject(BaseModel):
    box: list[float]
    category: str
    source: str = "manual"
    score: float | None = None


class CheckUpdate(BaseModel):
    objects: list[CheckObject]
    complete: bool = False


class SnapRequest(BaseModel):
    box: list[float]


class Preparer:
    """Runs slow preparations (SAM model, image encoding, detections) in one background thread.

    want() replaces the waiting tasks, so after a switch to another image its preparations come first. Tasks start
    only after `delay` seconds without a new wish, so paging quickly through images does not start work for each one.
    """

    def __init__(self, delay=0.5):
        self.delay = delay
        self.tasks = []
        self.wished = 0.0
        self.condition = threading.Condition()
        threading.Thread(target=self.work, daemon=True).start()

    def want(self, tasks):
        with self.condition:
            self.tasks = list(tasks)
            self.wished = time.monotonic()
            self.condition.notify()

    def work(self):
        while True:
            with self.condition:
                while not self.tasks or time.monotonic() < self.wished + self.delay:
                    self.condition.wait(None if not self.tasks else self.wished + self.delay - time.monotonic())
                task = self.tasks.pop(0)
            try:
                task()
            except Cancelled:
                pass
            except Exception as error:  # a failed preparation is retried by the request that needs it
                print(f"Preparing in the background failed: {error}")


class CheckSession:
    """The images of one check, the model's proposals for them and the saved corrections.

    scope: categories this check covers (entify check -s), None for all categories.
    """

    def __init__(self, paths, model, find, store, snapper, scope=None):
        self.paths, self.model, self.find, self.store, self.snapper, self.scope = paths, model, find, store, snapper, scope
        self.model_lock = threading.Lock()
        self.proposals = {}
        self.sizes = [upright_size(path) for path in paths]
        self.preparer = Preparer()
        if paths:
            # The detector's first call takes several seconds longer than the others, so it runs on the first image
            # that has nothing saved yet, then SAM is loaded, before the browser asks for anything.
            unsaved = next((index for index, path in enumerate(paths) if store.get(path) is None), None)
            self.preparer.want(([lambda: self.detect(unsaved)] if unsaved is not None else []) + [snapper.load])

    def path(self, image_id):
        if not 0 <= image_id < len(self.paths):
            raise HTTPException(404, "no such image")
        return self.paths[image_id]

    def checked(self, saved):
        # The checkbox of the page: every object checked, or with a scope, every object of the scope's categories.
        if saved is None:
            return False
        return saved["complete"] or (self.scope is not None and set(self.scope) <= set(saved["checked"]))

    def status(self, image_id):
        path = self.paths[image_id]
        saved = self.store.get(path)
        width, height = self.sizes[image_id]
        return {
            "id": image_id, "name": path.name, "width": width, "height": height,
            "saved": saved is not None, "complete": self.checked(saved),
        }

    def summary(self):
        return {
            "model": self.model.name,
            "categories": list(self.model.selectable_categories),
            "scope": self.scope,
            "output": str(self.store.path),
            "images": [self.status(index) for index in range(len(self.paths))],
        }

    def detect(self, image_id):
        with self.model_lock:
            if image_id not in self.proposals:
                detections = self.find(load_image(self.paths[image_id]))
                self.proposals[image_id] = [
                    {"box": [float(v) for v in box], "category": self.model.categories[label], "source": "model",
                     "score": float(score)}
                    for box, score, label in zip(detections.boxes, detections.scores, detections.labels)
                ]
        return self.proposals[image_id]

    def encode(self, image_id):
        path = self.paths[image_id]
        self.snapper.embedding(str(path), lambda: load_image(path))

    def prepare_around(self, image_id):
        # While an image is open, encode it for snapping and detect the next one. The next image is not encoded in
        # advance: two encodings at once would slow down the snaps on the open image several times over.
        self.snapper.focus(str(self.paths[image_id]))
        tasks = [lambda: self.encode(image_id)]
        following = image_id + 1
        if following < len(self.paths) and self.store.get(self.paths[following]) is None:
            tasks.append(lambda: self.detect(following))
        self.preparer.want(tasks)

    def annotations(self, image_id):
        saved = self.store.get(self.path(image_id))
        if saved is not None:
            result = {"objects": saved["objects"], "complete": self.checked(saved), "saved": True}
        else:
            result = {"objects": self.detect(image_id), "complete": False, "saved": False}
        self.prepare_around(image_id)
        return result

    def save(self, image_id, objects, complete):
        """Saves an image's objects; with a scope, complete ticks or unticks only the scope's categories."""
        path = self.path(image_id)
        saved = self.store.get(path)
        stored_complete, categories = (saved["complete"], set(saved["checked"])) if saved else (False, set())
        if self.scope is None:
            stored_complete = complete
        elif complete:
            categories |= set(self.scope)
        else:
            stored_complete, categories = False, categories - set(self.scope)
        self.store.put(path, self.sizes[image_id], objects, stored_complete, categories)
        return self.status(image_id)

    def snap(self, image_id, box):
        path = self.path(image_id)
        return self.snapper.snap(str(path), lambda: load_image(path), box)


def image_response(path):
    """The image file as it is if browsers show it upright, else re-encoded upright as JPEG."""
    with Image.open(path) as image:
        if orientation(image) == 1 and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            return FileResponse(path)
    buffer = io.BytesIO()
    open_upright(path).save(buffer, format="JPEG", quality=92)
    return Response(buffer.getvalue(), media_type="image/jpeg")


def create_app(session):
    app = FastAPI(title="Entify check")

    @app.get("/api/session")
    def summary():
        return session.summary()

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: int):
        return image_response(session.path(image_id))

    @app.get("/api/images/{image_id}/annotations")
    def annotations(image_id: int):
        return session.annotations(image_id)

    @app.put("/api/images/{image_id}/annotations")
    def save(image_id: int, update: CheckUpdate):
        return session.save(image_id, [item.model_dump() for item in update.objects], update.complete)

    @app.post("/api/images/{image_id}/snap")
    def snap(image_id: int, request: SnapRequest):
        try:
            return {"box": session.snap(image_id, request.box)}
        except Cancelled:
            raise HTTPException(409, "another image was opened while this one was being prepared")

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


def run_check(paths, model, find, out_dir, port=8123, open_browser=True, verbose=False, scope=None):
    """Serves the check app; find(image) gives the model's detections."""
    import uvicorn

    store = CheckStore(out_dir, model.selectable_categories, model.name)
    app = create_app(CheckSession(paths, model, find, store, BoxSnapper(verbose), scope))
    url = f"http://127.0.0.1:{port}/"
    print(f"Check {len(paths)} images at {url}  (corrections are saved to {store.path}, stop with Ctrl+C)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
