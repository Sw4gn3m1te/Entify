import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CARD_RATIO = 63 / 88
CORNER_RADIUS_MM = 2.5
CARD_WIDTH_MM = 63
# The app crops the card-shaped guide box plus a margin of 10% of its size on each side.
GUIDE_SHARE = 1 / 1.2
TEXTURE_SCALE = 0.95
# Blur sizes are given in pixels at this input height and scaled to the actual one.
REFERENCE_HEIGHT = 448
JPEG_THREADS = 8
SKIN_TONES = ((0.95, 0.76, 0.65), (0.87, 0.64, 0.50), (0.70, 0.48, 0.35), (0.45, 0.30, 0.22))


@dataclass(frozen=True)
class Profile:
    scale_jitter: float
    offset_jitter: float
    max_rotation_degrees: float
    max_tilt: float
    sleeve_chance: float
    max_haze: float
    max_sheen: float
    glare_chance: float
    brightness: tuple
    max_shading: float
    no_blur_share: float
    max_gaussian_sigma: float
    max_motion_length: float
    max_defocus_radius: float
    low_resolution_chance: float
    low_resolution_factor: tuple
    max_noise: float
    jpeg_chance: float
    min_jpeg_quality: int
    occlusion_chance: float


TRAINING = Profile(
    scale_jitter=0.06, offset_jitter=0.05, max_rotation_degrees=4, max_tilt=0.07,
    sleeve_chance=0.5, max_haze=0.12, max_sheen=0.35, glare_chance=0.3,
    brightness=(0.6, 1.35), max_shading=0.35,
    no_blur_share=0.35, max_gaussian_sigma=1.8, max_motion_length=8, max_defocus_radius=3.5,
    low_resolution_chance=0.2, low_resolution_factor=(0.3, 0.7),
    max_noise=0.04, jpeg_chance=0.4, min_jpeg_quality=30, occlusion_chance=0.15,
)

def uniform(generator, size, low, high):
    return low + (high - low) * torch.rand(size, generator=generator, device=generator.device)


def chance(generator, size, probability):
    return torch.rand(size, generator=generator, device=generator.device) < probability


def load_texture(path, height, width):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(height, width, 3).permute(2, 0, 1)


def jpeg_roundtrip(image, quality):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"))


def rounded_corner_alpha(height, width):
    v = torch.linspace(-1, 1, height).view(-1, 1)
    u = torch.linspace(-1, 1, width).view(1, -1)
    radius_u = 2 * CORNER_RADIUS_MM / CARD_WIDTH_MM
    radius_v = radius_u * CARD_RATIO
    du = ((u.abs() - (1 - radius_u)).clamp(min=0) / radius_u)
    dv = ((v.abs() - (1 - radius_v)).clamp(min=0) / radius_v)
    return ((du**2 + dv**2) <= 1).float().view(1, 1, height, width)


def homographies(source, target):
    """Per batch item, the homography mapping the 4 target points onto the 4 source points (B x 3 x 3)."""
    x, y = target[..., 0], target[..., 1]
    u, v = source[..., 0], source[..., 1]
    zeros, ones = torch.zeros_like(x), torch.ones_like(x)
    rows_u = torch.stack([x, y, ones, zeros, zeros, zeros, -x * u, -y * u], dim=-1)
    rows_v = torch.stack([zeros, zeros, zeros, x, y, ones, -x * v, -y * v], dim=-1)
    matrix = torch.cat([rows_u, rows_v], dim=1)
    values = torch.cat([u, v], dim=1)
    solution = torch.linalg.solve(matrix, values)
    return torch.cat([solution, torch.ones_like(solution[:, :1])], dim=1).view(-1, 3, 3)


class CardRenderer:
    """Renders reference card images as phone-camera crops of the app's guide box, on the GPU if available."""

    def __init__(self, image_paths, height, width, device, profile=TRAINING):
        self.height, self.width, self.device, self.profile = height, width, torch.device(device), profile
        self.pixel_scale = height / REFERENCE_HEIGHT
        texture_height = round(height * TEXTURE_SCALE)
        texture_width = round(texture_height * CARD_RATIO)
        textures = torch.stack([load_texture(path, texture_height, texture_width) for path in image_paths])
        self.textures = textures.to(self.device)
        self.alpha = rounded_corner_alpha(texture_height, texture_width).to(self.device)
        ys = (torch.arange(height, dtype=torch.float32) + 0.5) / height * 2 - 1
        xs = (torch.arange(width, dtype=torch.float32) + 0.5) / width * 2 - 1
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.pixels = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).view(-1, 3).to(self.device)
        self.texture_corners = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], device=self.device)
        self.skin_tones = torch.tensor(SKIN_TONES, device=self.device)
        self.jpeg_pool = ThreadPoolExecutor(JPEG_THREADS)

    def card_corners(self, count, generator=None, scale=None):
        scale = torch.ones(count, device=self.device) if scale is None else scale
        half_height = GUIDE_SHARE * scale
        half_width = half_height * CARD_RATIO * self.height / self.width
        base = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], device=self.device)
        half_sizes = torch.stack([half_width, half_height], dim=-1).view(-1, 1, 2)
        corners = base.expand(count, 4, 2) * half_sizes
        if generator is None:
            return corners
        rotation = math.radians(self.profile.max_rotation_degrees)
        angle = uniform(generator, (count, 1), -rotation, rotation)
        aspect = self.height / self.width
        x, y = corners[..., 0] / aspect, corners[..., 1]
        rotated = torch.stack([(x * angle.cos() - y * angle.sin()) * aspect, x * angle.sin() + y * angle.cos()], -1)
        tilt = uniform(generator, (count, 4, 2), -self.profile.max_tilt, self.profile.max_tilt) * half_sizes
        offset = 2 * self.profile.offset_jitter
        return rotated + tilt + uniform(generator, (count, 1, 2), -offset, offset)

    def warp(self, faces, corners):
        matrices = homographies(self.texture_corners.expand(len(faces), 4, 2), corners)
        mapped = torch.einsum("pk,bjk->bpj", self.pixels, matrices)
        grid = (mapped[..., :2] / mapped[..., 2:].clamp(min=1e-6)).view(len(faces), self.height, self.width, 2)
        textures = torch.cat([self.textures[faces].float() / 255, self.alpha.expand(len(faces), -1, -1, -1)], 1)
        warped = F.grid_sample(textures, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return warped[:, :3], warped[:, 3:]

    def clean(self, faces):
        card, alpha = self.warp(faces, self.card_corners(len(faces)))
        return card * alpha + 0.5 * (1 - alpha)

    def render(self, faces, generator):
        count = len(faces)
        jitter = self.profile.scale_jitter
        scale = uniform(generator, (count,), 1 - jitter, 1 + jitter)
        card, alpha = self.warp(faces, self.card_corners(count, generator, scale))
        images = card * alpha + self.background(count, generator) * (1 - alpha)
        images = self.sleeve(images, alpha, generator)
        images = self.finger(images, generator)
        images = self.lighting(images, generator)
        images = self.glare(images, alpha, generator)
        images = self.blur(images, generator)
        images = self.low_resolution(images, generator)
        images = self.noise(images, generator)
        return self.jpeg(images.clamp(0, 1), generator)

    def coordinates(self):
        grid = self.pixels[:, :2].view(1, self.height, self.width, 2)
        return grid[..., 0], grid[..., 1]

    def background(self, count, generator):
        base = uniform(generator, (count, 3, 1, 1), 0.05, 0.9)
        base = base + (base.mean(dim=1, keepdim=True) - base) * uniform(generator, (count, 1, 1, 1), 0, 0.8)
        colors = base + F.interpolate(
            uniform(generator, (count, 3, 4, 3), -0.15, 0.15), size=(self.height, self.width), mode="bicubic",
            align_corners=False,
        )
        grain = F.interpolate(
            uniform(generator, (count, 1, self.height // 8, self.width // 8), -0.08, 0.08),
            size=(self.height, self.width), mode="bilinear", align_corners=False,
        )
        background = colors + grain
        x, y = self.coordinates()
        angle = uniform(generator, (count, 1, 1), 0, math.pi)
        frequency = uniform(generator, (count, 1, 1), 5, 60)
        stripes = torch.sin(frequency * (x * angle.cos() + y * angle.sin()) + 3 * grain[:, 0] * frequency / 10)
        striped = chance(generator, (count, 1, 1, 1), 0.3)
        background = torch.where(striped, background * (0.85 + 0.15 * stripes.unsqueeze(1)), background)

        neighbors = chance(generator, (count,), 0.35)
        if neighbors.any():
            other = torch.randint(len(self.textures), (int(neighbors.sum()),), generator=generator,
                                  device=self.device)
            corners = self.card_corners(len(other), scale=uniform(generator, (len(other),), 0.9, 1.3))
            corners = corners + uniform(generator, (len(other), 1, 2), -1.6, 1.6)
            card, alpha = self.warp(other, corners)
            background[neighbors] = card * alpha + background[neighbors] * (1 - alpha)
        return background.clamp(0, 1)

    def sleeve(self, images, alpha, generator):
        count = len(images)
        sleeved = chance(generator, (count, 1, 1, 1), self.profile.sleeve_chance).float()
        haze = uniform(generator, (count, 1, 1, 1), 0.0, self.profile.max_haze) * sleeved
        x, y = self.coordinates()
        angle = uniform(generator, (count, 1, 1), 0, math.pi)
        position = uniform(generator, (count, 1, 1), -1, 1)
        width = uniform(generator, (count, 1, 1), 0.05, 0.4)
        distance = x * angle.cos() + y * angle.sin() - position
        sheen = uniform(generator, (count, 1, 1), 0.0, self.profile.max_sheen) * torch.exp(-(distance / width) ** 2)
        cover = alpha * sleeved
        images = images * (1 - haze * cover) + 0.9 * haze * cover
        return images + sheen.unsqueeze(1) * cover

    def finger(self, images, generator):
        """A fingertip reaching in from a random edge of the crop, as when the card is held in the hand."""
        count = len(images)
        x, y = self.coordinates()
        aspect = self.height / self.width
        edge = torch.randint(4, (count,), generator=generator, device=self.device)
        along = uniform(generator, (count,), -0.8, 0.8)
        reach = uniform(generator, (count,), 0.15, 0.45)
        inward = torch.stack([
            torch.where(edge == 0, 1.0, torch.where(edge == 1, -1.0, 0.0)),
            torch.where(edge == 2, 1.0, torch.where(edge == 3, -1.0, 0.0)),
        ], dim=-1)
        start = torch.where(edge.view(-1, 1) < 2, torch.stack([-inward[:, 0] * 1.2, along], -1),
                            torch.stack([along, -inward[:, 1] * 1.2], -1))
        swing = uniform(generator, (count, 2), -0.25, 0.25) * (1 - inward.abs())
        tip = start + (inward + swing) * (0.2 + reach).view(-1, 1)
        radius = uniform(generator, (count, 1, 1), 0.13, 0.22)

        def scaled(points):
            return points[:, 0].view(-1, 1, 1), points[:, 1].view(-1, 1, 1) * aspect

        start_x, start_y = scaled(start)
        tip_x, tip_y = scaled(tip)
        px, py = x, y * aspect
        dx, dy = tip_x - start_x, tip_y - start_y
        t = (((px - start_x) * dx + (py - start_y) * dy) / (dx**2 + dy**2)).clamp(0, 1)
        distance = ((px - start_x - t * dx) ** 2 + (py - start_y - t * dy) ** 2).sqrt()
        cover = torch.sigmoid((radius - distance) / 0.01)
        cover = cover * chance(generator, (count, 1, 1), self.profile.occlusion_chance)
        tone = self.skin_tones[torch.randint(len(SKIN_TONES), (count,), generator=generator, device=self.device)]
        tone = tone.view(-1, 3, 1, 1) * uniform(generator, (count, 1, 1, 1), 0.85, 1.1)
        shading = (0.7 + 0.3 * (1 - (distance / radius).clamp(0, 1) ** 2)).unsqueeze(1)
        cover = cover.unsqueeze(1)
        return images * (1 - cover) + tone * shading * cover

    def lighting(self, images, generator):
        count = len(images)
        x, y = self.coordinates()
        angle = uniform(generator, (count, 1, 1), 0, 2 * math.pi)
        slope = uniform(generator, (count, 1, 1), 0, self.profile.max_shading)
        shading = (1 + slope * (x * angle.cos() + y * angle.sin())).clamp(min=0.05)
        images = images * shading.unsqueeze(1)
        images = images * uniform(generator, (count, 3, 1, 1), 0.85, 1.15)
        images = images * uniform(generator, (count, 1, 1, 1), *self.profile.brightness)
        mean = images.mean(dim=(1, 2, 3), keepdim=True)
        images = (images - mean) * uniform(generator, (count, 1, 1, 1), 0.7, 1.25) + mean
        gray = images.mean(dim=1, keepdim=True)
        images = (images - gray) * uniform(generator, (count, 1, 1, 1), 0.6, 1.25) + gray
        return images.clamp(0, 1) ** uniform(generator, (count, 1, 1, 1), 0.75, 1.35)

    def glare(self, images, alpha, generator):
        count = len(images)
        x, y = self.coordinates()
        light = torch.zeros(count, 1, self.height, self.width, device=self.device)
        for _ in range(2):
            center = uniform(generator, (count, 2, 1), -0.8, 0.8)
            size = uniform(generator, (count, 2, 1), 0.03, 0.25)
            glaring = chance(generator, (count, 1, 1), self.profile.glare_chance)
            strength = uniform(generator, (count, 1, 1), 0.3, 1.0) * glaring
            spot = torch.exp(-(((x - center[:, :1]) / size[:, :1]) ** 2 + ((y - center[:, 1:]) / size[:, 1:]) ** 2) / 2)
            light = light + (strength * spot).unsqueeze(1)
        light = (light * (0.3 + 0.7 * alpha)).clamp(0, 1)
        return 1 - (1 - images.clamp(0, 1)) * (1 - light)

    def blur(self, images, generator):
        count = len(images)
        profile, scale = self.profile, self.pixel_scale
        radius = math.ceil(max(profile.max_motion_length / 2, profile.max_defocus_radius + 0.5,
                               2 * profile.max_gaussian_sigma) * scale)
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
        ky, kx = torch.meshgrid(offsets, offsets, indexing="ij")
        distance = (kx**2 + ky**2).sqrt()
        kind = torch.rand(count, generator=generator, device=self.device).view(-1, 1, 1)
        sigma = uniform(generator, (count, 1, 1), 0.3, profile.max_gaussian_sigma) * scale
        gaussian = torch.exp(-(distance**2) / (2 * sigma**2))
        angle = uniform(generator, (count, 1, 1), 0, math.pi)
        length = uniform(generator, (count, 1, 1), 2, profile.max_motion_length) * scale
        along = kx * angle.cos() + ky * angle.sin()
        across = -kx * angle.sin() + ky * angle.cos()
        motion = (1 - across.abs()).clamp(min=0) * (along.abs() <= length / 2)
        disc_radius = uniform(generator, (count, 1, 1), 1, profile.max_defocus_radius) * scale
        defocus = (disc_radius + 0.5 - distance).clamp(0, 1)
        identity = (distance == 0).float().expand(count, -1, -1)
        blurred_share = (1 - profile.no_blur_share) / 3
        kernels = torch.where(kind < profile.no_blur_share, identity,
                  torch.where(kind < profile.no_blur_share + blurred_share, gaussian,
                  torch.where(kind < profile.no_blur_share + 2 * blurred_share, motion, defocus)))
        kernels = kernels / kernels.sum(dim=(1, 2), keepdim=True)
        weights = kernels.repeat_interleave(3, dim=0).unsqueeze(1)
        padded = F.pad(images.reshape(1, count * 3, self.height, self.width), (radius,) * 4, mode="reflect")
        return F.conv2d(padded, weights, groups=count * 3).view(count, 3, self.height, self.width)

    def low_resolution(self, images, generator):
        chosen = chance(generator, (len(images),), self.profile.low_resolution_chance)
        if not chosen.any():
            return images
        factor = float(uniform(generator, (1,), *self.profile.low_resolution_factor))
        small = F.interpolate(images[chosen], scale_factor=factor, mode="bilinear", antialias=True,
                              align_corners=False)
        images = images.clone()
        images[chosen] = F.interpolate(small, size=(self.height, self.width), mode="bilinear", align_corners=False)
        return images

    def noise(self, images, generator):
        count = len(images)
        sigma = uniform(generator, (count, 1, 1, 1), 0.0, self.profile.max_noise)
        sigma = sigma * chance(generator, (count, 1, 1, 1), 0.8)
        shot = uniform(generator, (count, 1, 1, 1), 0.0, 0.03)
        gaussian = torch.randn(images.shape, generator=generator, device=self.device)
        return images + gaussian * (sigma + shot * images.clamp(min=0).sqrt())

    def jpeg(self, images, generator):
        chosen = chance(generator, (len(images),), self.profile.jpeg_chance)
        qualities = torch.randint(self.profile.min_jpeg_quality, 91, (len(images),), generator=generator,
                                  device=self.device)
        indices = chosen.nonzero().flatten().tolist()
        if not indices:
            return images
        qualities = qualities.cpu().tolist()
        originals = (images[indices] * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        decoded = np.stack(list(self.jpeg_pool.map(jpeg_roundtrip, originals, [qualities[i] for i in indices])))
        images = images.clone()
        images[indices] = torch.from_numpy(decoded).to(self.device).permute(0, 3, 1, 2).float() / 255
        return images
