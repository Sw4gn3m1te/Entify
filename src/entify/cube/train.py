import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from entify.cube.augment import CardRenderer
from entify.cube.model import CardClassifier, check_size, load_base
from entify.cube.paths import BASE_CHECKPOINT, DATA_DIR, IMAGE_DIR, POOL_FILE

VALIDATION_VIEWS = 2
VALIDATION_SEED = 999
EVAL_BATCH = 64
WARMUP_SHARE = 0.05


@dataclass
class CardSet:
    pool: dict
    manifest: dict
    image_paths: list
    face_classes: list
    skipped: list

    @property
    def classes(self):
        return len(self.pool["cards"])


def pick_device(requested=""):
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_cards(pool_file=POOL_FILE, image_dir=IMAGE_DIR):
    """Cards without an image are skipped; the remaining cards are numbered again, so classes have no gaps."""
    pool = json.loads(Path(pool_file).read_text(encoding="utf-8"))
    manifest = json.loads((Path(image_dir) / "manifest.json").read_text(encoding="utf-8"))
    cards, entries, image_paths, face_classes, skipped = [], {}, [], [], []
    for card in pool["cards"]:
        entry = manifest.get(str(card["class_index"]))
        if not entry or entry["scryfall_id"] != card["scryfall_id"] or not entry["images"]:
            skipped.append(card["name"])
            print(f"skipped, no image: {card['name']} ({card['scryfall_id']})")
            continue
        class_index = len(cards)
        cards.append({**card, "class_index": class_index})
        entries[str(class_index)] = entry
        for image in entry["images"]:
            image_paths.append(DATA_DIR.parent / image)
            face_classes.append(class_index)
    if not cards:
        raise ValueError("no card of the pool has an image: fetch the images again (run without --no-fetch)")
    if skipped:
        print(f"{len(skipped)} of {len(pool['cards'])} cards skipped because their image is missing")
    return CardSet({**pool, "cards": cards}, entries, image_paths, face_classes, skipped)


class FaceSampler:
    """Draws classes uniformly and one of their faces (double-faced cards have two)."""

    def __init__(self, face_classes, device):
        classes = max(face_classes) + 1
        faces = [[] for _ in range(classes)]
        for face, class_index in enumerate(face_classes):
            faces[class_index].append(face)
        width = max(len(entry) for entry in faces)
        self.faces = torch.tensor([entry + entry[:1] * (width - len(entry)) for entry in faces], device=device)
        self.counts = torch.tensor([len(entry) for entry in faces], device=device)
        self.classes = classes

    def all_views(self, views):
        labels = torch.arange(self.classes, device=self.faces.device).repeat_interleave(views)
        choice = torch.arange(len(labels), device=self.faces.device) % self.counts[labels]
        return self.faces[labels, choice], labels

    def sample(self, count, generator):
        labels = torch.randint(self.classes, (count,), generator=generator, device=generator.device)
        choice = (torch.rand(count, generator=generator, device=generator.device) * self.counts[labels]).long()
        return self.faces[labels, choice], labels


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def predict(model, images, device):
    with torch.no_grad(), autocast(device):
        return model(images.to(device).float() / 255).float()


def autocast(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def top_k(logits, labels, k=5):
    ranked = logits.topk(k, dim=1).indices
    return (ranked[:, 0] == labels).float().sum().item(), (ranked == labels[:, None]).any(1).float().sum().item()


def set_prototypes(model, renderer, sampler, device):
    model.eval()
    sums = torch.zeros(sampler.classes, model.head.shape[1], device=device)
    faces, labels = sampler.all_views(int(sampler.counts.max()))
    for face_batch, label_batch in zip(batches(faces, EVAL_BATCH), batches(labels, EVAL_BATCH)):
        with torch.no_grad(), autocast(device):
            sums.index_add_(0, label_batch, model.embed(renderer.clean(face_batch)).float())
    model.set_prototypes(sums)


def set_trainable(model, stage, from_stage):
    """Stage "head" trains the embedding neck and the class head, stage "tune" also the upper backbone."""
    model.train()
    model.backbone.eval()
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    if stage == "tune":
        for parameter in model.backbone_parameters(from_stage):
            parameter.requires_grad = True
        for module in [*model.backbone.blocks[from_stage:], model.backbone.conv_head, model.backbone.bn2]:
            module.train()


def schedule(optimizer, total):
    warmup = max(1, int(total * WARMUP_SHARE))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_stage(model, renderer, sampler, settings, stage, epochs, validation, generator, device, history):
    if epochs == 0:
        return
    set_trainable(model, stage, settings.tune_from_stage)
    groups = [{"params": model.head_parameters(), "lr": settings.head_lr if stage == "head" else settings.backbone_lr}]
    if stage == "tune":
        groups.append({"params": model.backbone_parameters(settings.tune_from_stage), "lr": settings.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=settings.weight_decay)
    scheduler = schedule(optimizer, epochs * settings.steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    for epoch in range(1, epochs + 1):
        losses, correct = [], 0
        bar = tqdm(range(settings.steps), desc=f"{stage} {epoch}/{epochs}", unit="step", leave=False, disable=None)
        for _ in bar:
            faces, labels = sampler.sample(settings.batch, generator)
            images = renderer.render(faces, generator)
            with autocast(device):
                logits = model(images)
                loss = F.cross_entropy(logits.float(), labels, label_smoothing=settings.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            correct += (logits.argmax(1) == labels).sum().item()
            bar.set_postfix(loss=f"{np.mean(losses[-20:]):.3f}")
        accuracy = evaluate_tensors(model, validation, device)
        set_trainable(model, stage, settings.tune_from_stage)
        history.append({
            "stage": stage, "epoch": epoch, "loss": float(np.mean(losses)),
            "train_top1": correct / (settings.steps * settings.batch), "val_top1": accuracy["top1"],
        })
        print(f"{stage} epoch {epoch}/{epochs}: loss {np.mean(losses):.3f}, "
              f"train top-1 {history[-1]['train_top1']:.3f}, validation top-1 {accuracy['top1']:.3f}", flush=True)


def evaluate_tensors(model, validation, device):
    model.eval()
    images, labels = validation
    top1 = top5 = 0.0
    for image_batch, label_batch in zip(batches(images, EVAL_BATCH), batches(labels, EVAL_BATCH)):
        one, five = top_k(predict(model, image_batch, device), label_batch.to(device))
        top1, top5 = top1 + one, top5 + five
    return {"top1": top1 / len(labels), "top5": top5 / len(labels)}


def validation_set(renderer, sampler, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(VALIDATION_SEED)
    faces, labels = sampler.all_views(VALIDATION_VIEWS)
    images = torch.cat([(renderer.render(batch, generator) * 255).round().byte().cpu()
                        for batch in batches(faces, EVAL_BATCH)])
    return images, labels.cpu()


def train(cards, settings, base=BASE_CHECKPOINT):
    check_size(settings.height, settings.width)
    device = pick_device(settings.device)
    torch.manual_seed(settings.seed)
    print(f"Training on {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}), "
          f"{cards.classes} classes, {len(cards.image_paths)} images, input {settings.height}x{settings.width}")
    model = load_base(CardClassifier(cards.classes), base).to(device)
    renderer = CardRenderer(cards.image_paths, settings.height, settings.width, device)
    sampler = FaceSampler(cards.face_classes, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(settings.seed)
    validation = validation_set(renderer, sampler, device)

    started = time.time()
    set_prototypes(model, renderer, sampler, device)
    accuracy = evaluate_tensors(model, validation, device)
    history = [{"stage": "prototypes", "epoch": 0, "val_top1": accuracy["top1"]}]
    print(f"prototype head: validation top-1 {accuracy['top1']:.3f}")
    run_stage(model, renderer, sampler, settings, "head", settings.head_epochs, validation, generator, device, history)
    run_stage(model, renderer, sampler, settings, "tune", settings.tune_epochs, validation, generator, device, history)
    model.eval()
    return model, {"settings": asdict(settings), "device": str(device), "history": history,
                   "minutes": (time.time() - started) / 60}
