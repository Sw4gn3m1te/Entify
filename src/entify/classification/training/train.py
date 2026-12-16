import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from entify.classification.labels import fit_to_input, load_crop

from .model import Classifier, load_base_weights

EVAL_BATCH = 64
WARMUP_SHARE = 0.05
TOP = 5
STAGES = ("head", "tune")


def read_training_state(path):
    """The training state saved by Checkpoint in a file, or None if the file holds something else, such as a base
    model."""
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state if isinstance(state, dict) and "identity" in state and "model" in state else None


class Checkpoint:
    """Saves the training state after every finished epoch, tagged with what the run was started from."""

    def __init__(self, folder, identity, file_name="checkpoint.pt"):
        self.path = Path(folder).joinpath(file_name)
        self.identity = identity

    def save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        torch.save({"identity": self.identity, **state}, temporary)
        os.replace(temporary, self.path)

    def remove(self):
        self.path.unlink(missing_ok=True)


def random_state(generator, device):
    return {"generator": generator.get_state(), "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_random(generator, state, device):
    generator.set_state(state["generator"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def pick_device(requested=""):
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def image_tensors(paths, height, width, mask):
    """The images as the model sees them (the mask's crop scaled to the input), uint8 N x 3 x H x W."""
    arrays = [np.asarray(fit_to_input(load_crop(path, mask), height, width))
              for path in tqdm(paths, desc="loading images", unit="img", leave=False, disable=None)]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


class ClassSampler:
    """Draws classes uniformly, then one of the images of each drawn class."""

    def __init__(self, image_classes, classes, device):
        members = [[] for _ in range(classes)]
        for image, class_index in enumerate(image_classes):
            members[class_index].append(image)
        width = max(len(entry) for entry in members)
        self.members = torch.tensor([entry + entry[:1] * (width - len(entry)) for entry in members], device=device)
        self.counts = torch.tensor([len(entry) for entry in members], device=device)
        self.classes = classes
        self.image_classes = list(image_classes)

    def sample(self, count, generator):
        labels = torch.randint(self.classes, (count,), generator=generator, device=generator.device)
        choice = (torch.rand(count, generator=generator, device=generator.device) * self.counts[labels]).long()
        return self.members[labels, choice], labels


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def autocast(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def predict(model, images, device):
    with torch.no_grad(), autocast(device):
        return model(images.to(device).float() / 255).float()


def set_prototypes(model, augmenter, image_classes, device):
    """Starts each class of the head at the mean embedding of its images without effects."""
    model.eval()
    labels = torch.tensor(image_classes, device=device)
    indices = torch.arange(len(labels), device=device)
    sums = torch.zeros_like(model.head)
    for index_batch, label_batch in zip(batches(indices, EVAL_BATCH), batches(labels, EVAL_BATCH)):
        with torch.no_grad(), autocast(device):
            sums.index_add_(0, label_batch, model.embed(augmenter.get_float_base_images(index_batch)).float())
    model.set_prototypes(sums)


def set_trainable(model, stage, from_stage):
    """Stage "head" trains the embedding neck and the class head, stage "tune" also the upper backbone."""
    model.train()
    model.backbone.eval()
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    if stage == "tune":
        for parameter in model.get_backbone_parameters(from_stage):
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


def rank(model, test, device):
    """The top classes of every test image (N x min(5, classes)), most likely first."""
    model.eval()
    images, _ = test
    top = min(TOP, model.head.shape[0])
    return torch.cat([predict(model, batch, device).topk(top, dim=1).indices.cpu()
                      for batch in batches(images, EVAL_BATCH)])


def accuracy(ranking, labels):
    return {"top1": (ranking[:, 0] == labels).float().mean().item(),
            "top5": (ranking == labels[:, None]).any(dim=1).float().mean().item()}


def per_class(ranking, labels, classes):
    results = [{"images": 0, "top1": 0, "top5": 0} for _ in range(classes)]
    for ranked, label in zip(ranking.tolist(), labels.tolist()):
        results[label]["images"] += 1
        results[label]["top1"] += ranked[0] == label
        results[label]["top5"] += label in ranked
    return results


def evaluate(model, test, device):
    return accuracy(rank(model, test, device), test[1]) if test else None


def describe(scores):
    return f", test top-1 {scores['top1']:.3f}, top-5 {scores['top5']:.3f}" if scores else ""


def run_stage(model, augmenter, sampler, settings, stage, epochs, steps, test, generator, device, history,
              save_epoch, resume=None):
    """Trains one stage; resume is the checkpoint of an earlier run that stopped within this stage."""
    first = resume["epoch"] + 1 if resume else 1
    if first > epochs:
        return
    set_trainable(model, stage, settings.tune_from_stage)
    head_lr = settings.head_lr if stage == "head" else settings.backbone_lr
    groups = [{"params": model.get_head_parameters(), "lr": head_lr}]
    if stage == "tune":
        groups.append({"params": model.get_backbone_parameters(settings.tune_from_stage), "lr": settings.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=settings.weight_decay)
    scheduler = schedule(optimizer, epochs * steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
    for epoch in range(first, epochs + 1):
        losses, correct = [], 0
        bar = tqdm(range(steps), desc=f"{stage} {epoch}/{epochs}", unit="step", leave=False, disable=None)
        for _ in bar:
            indices, labels = sampler.sample(settings.batch, generator)
            images = augmenter.get_augmented_images(indices, generator)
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
        scores = evaluate(model, test, device)
        set_trainable(model, stage, settings.tune_from_stage)
        history.append({"stage": stage, "epoch": epoch, "loss": float(np.mean(losses)),
                        "train_top1": correct / (steps * settings.batch), "test": scores})
        print(f"{stage} epoch {epoch}/{epochs}: loss {history[-1]['loss']:.3f}, "
              f"train top-1 {history[-1]['train_top1']:.3f}{describe(scores)}", flush=True)
        save_epoch(stage, epoch, optimizer, scheduler, scaler)


def train(augmenter, sampler, test, settings, base, device, checkpoint, resume=None):
    """Trains a classifier for the sampler's classes from the base model; test is (images, labels) or None.
    Saves the state after every epoch to checkpoint; resume is the state of a run to continue, from
    read_training_state."""
    torch.manual_seed(settings.seed)
    steps = max(1, math.ceil(len(augmenter.base_images) * settings.views / settings.batch))
    print(f"Training on {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}), "
          f"{sampler.classes} classes, {len(augmenter.base_images)} images, input {settings.height}x{settings.width}, "
          f"{steps} steps per epoch")
    model = Classifier(sampler.classes)
    generator = torch.Generator(device=device)
    generator.manual_seed(settings.seed)

    started = time.time()
    if resume:
        model.load_state_dict(resume["model"])
        model.to(device)
        restore_random(generator, resume["random"], device)
        history, earlier_seconds = resume["history"], resume["seconds"]
        print(f"Continuing after {resume['stage']} epoch {resume['epoch']}")
    else:
        if not load_base_weights(model, base):
            print("The base model has no embedding neck, it starts fresh")
        model.to(device)
        set_prototypes(model, augmenter, sampler.image_classes, device)
        scores = evaluate(model, test, device)
        history, earlier_seconds = [{"stage": "prototypes", "epoch": 0, "test": scores}], 0.0
        print(f"prototype head{describe(scores) or ': no test images'}")

    def save_epoch(stage, epoch, optimizer, scheduler, scaler):
        checkpoint.save({"stage": stage, "epoch": epoch, "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "scaler": scaler.state_dict(), "random": random_state(generator, device),
                         "history": history, "seconds": earlier_seconds + time.time() - started})

    done = STAGES.index(resume["stage"]) if resume else -1
    for index, (stage, epochs) in enumerate(zip(STAGES, (settings.head_epochs, settings.tune_epochs))):
        if index >= done:
            run_stage(model, augmenter, sampler, settings, stage, epochs, steps, test, generator, device, history,
                      save_epoch, resume if index == done else None)
    model.eval()
    results = per_class(rank(model, test, device), test[1], sampler.classes) if test else None
    return model, {"settings": asdict(settings), "device": str(device), "steps_per_epoch": steps,
                   "history": history, "test_per_class": results,
                   "minutes": (earlier_seconds + time.time() - started) / 60}
