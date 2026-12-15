import io
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

JPEG_THREADS = 8
CORNERS = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))


class ImageAugmenter:
    """Makes random, photo-like variations of the training images for each batch, on the given device.
    images are the base images (uint8, N x 3 x H x W, already resized and masked) -> stored in self.base_images.
    effects sets the strength of each variation, 0 turns it off. render returns a varied batch, clean the base
    images, both as floats in 0 to 1. All randomness comes from the generator passed in, so a seed repeats.
    """

    def __init__(self, images, effects, device):
        self.device = torch.device(device)
        self.base_images = images.to(self.device)
        self.effects = effects
        _, _, self.height, self.width = images.shape
        ys = (torch.arange(self.height, dtype=torch.float32) + 0.5) / self.height * 2 - 1
        xs = (torch.arange(self.width, dtype=torch.float32) + 0.5) / self.width * 2 - 1
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.pixels = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).view(-1, 3).to(self.device)
        self.corners = torch.tensor(CORNERS, device=self.device)
        self.jpeg_pool = ThreadPoolExecutor(JPEG_THREADS)

    # generator is created in train.py per run -> same results for same seed
    @staticmethod
    def get_uniform_random_tensor(generator, size, low, high):
        return ((high - low) * torch.rand(size, generator=generator, device=generator.device)) + low

    @staticmethod
    def apply_jpeg_compression_artifacts(image, quality):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
        with Image.open(buffer) as decoded:
            return np.asarray(decoded)

    # affine transformations are not enough for perspective changing (parallel lines may not be parallel anymore)
    # B = Batch size, returns B matrices of 3 x 3 -> B x 3 x 3
    @staticmethod
    def compute_homographies(source, target):
        x, y = target.unbind(-1)
        u, v = source.unbind(-1)
        zeros, ones = torch.zeros_like(x), torch.ones_like(x)
        rows_u = torch.stack([x, y, ones, zeros, zeros, zeros, -x * u, -y * u], dim=-1)
        rows_v = torch.stack([zeros, zeros, zeros, x, y, ones, -x * v, -y * v], dim=-1)
        matrix = torch.cat([rows_u, rows_v], dim=1)
        values = torch.cat([u, v], dim=1)
        solution = torch.linalg.solve(matrix, values)
        return F.pad(solution, (0, 1), value=1).view(-1, 3, 3)

    # models and effects expect [0,1] but we have [0,255] -> /255 for proper rescaling 
    def get_float_base_images(self, indices):
        return self.base_images[indices].float() / 255

    def get_augmented_images(self, indices, generator):
        images = self.apply_random_warp(self.get_float_base_images(indices), generator)
        images = self.apply_random_recoloring(images, generator)
        images = self.apply_gaussian_blur(images, generator)
        images = self.apply_white_noise(images, generator)
        return self.apply_random_jpeg_compression(images.clamp(0, 1), generator)

    def apply_random_warp(self, images, generator):
        effects, count = self.effects, len(images)
        if not (effects.rotate or effects.shift or effects.scale or effects.perspective or effects.flip):
            return images
        
        base_corners = self.corners.expand(count, 4, 2)
        scale = self.get_uniform_random_tensor(generator, (count, 1, 1), 1 - effects.scale, 1 + effects.scale)
        corners = base_corners * scale

        if effects.flip:
            # Mirrors half of the images: their corners swap left and right.
            corners[..., 0] *= torch.where(self.get_uniform_random_tensor(generator, (count, 1), 0, 1) < 0.5, -1.0, 1.0)
        angle = self.get_uniform_random_tensor(generator, (count, 1), -1, 1) * math.radians(effects.rotate)
        
        # Rotate in pixels: x is converted to the units of y first, since normalized x and y differ in pixel size.
        aspect = self.height / self.width
        x, y = corners[..., 0] / aspect, corners[..., 1]
        corners = torch.stack([(x * angle.cos() - y * angle.sin()) * aspect, x * angle.sin() + y * angle.cos()], -1)
        perspective = self.get_uniform_random_tensor(generator, (count, 4, 2), -2 * effects.perspective,
                                                2 * effects.perspective)
        shift = self.get_uniform_random_tensor(generator, (count, 1, 2), -2 * effects.shift, 2 * effects.shift)
        matrices = self.compute_homographies(base_corners, corners + perspective + shift)
        mapped = self.pixels @ matrices.transpose(1, 2)
        grid = (mapped[..., :2] / mapped[..., 2:].clamp(min=1e-6)).view(count, self.height, self.width, 2)
        return F.grid_sample(images, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def apply_random_recoloring(self, images, generator):
        effects, count = self.effects, len(images)
        if effects.brightness:
            brightness = self.get_uniform_random_tensor(generator, (count, 1, 1, 1), 1 - effects.brightness,
                                                   1 + effects.brightness)
            images = images * brightness
        if effects.contrast:
            mean = images.mean(dim=(1, 2, 3), keepdim=True)
            contrast = self.get_uniform_random_tensor(generator, (count, 1, 1, 1), 1 - effects.contrast,
                                                 1 + effects.contrast)
            images = (images - mean) * contrast + mean
        if effects.warmth:
            warmth = self.get_uniform_random_tensor(generator, (count, 1, 1, 1), -effects.warmth, effects.warmth)
            images = images * torch.cat([1 + warmth, torch.ones_like(warmth), 1 - warmth], dim=1)
        return images

    def apply_gaussian_blur(self, images, generator):
        """Gaussian blur with a random sigma of up to effects.blur pixels, as two 1D passes."""
        if not self.effects.blur:
            return images
        count = len(images)
        radius = math.ceil(3 * self.effects.blur)
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
        sigma = self.get_uniform_random_tensor(generator, (count, 1), 0, self.effects.blur).clamp(min=1e-3)
        kernels = torch.exp(-offsets**2 / (2 * sigma**2))
        kernels = (kernels / kernels.sum(dim=1, keepdim=True)).repeat_interleave(3, dim=0)
        size = 2 * radius + 1
        flat = images.reshape(1, count * 3, self.height, self.width)
        flat = F.conv2d(F.pad(flat, (radius, radius, 0, 0), mode="reflect"), kernels.view(-1, 1, 1, size),
                        groups=count * 3)
        flat = F.conv2d(F.pad(flat, (0, 0, radius, radius), mode="reflect"), kernels.view(-1, 1, size, 1),
                        groups=count * 3)
        return flat.view(count, 3, self.height, self.width)

    def apply_white_noise(self, images, generator):
        if not self.effects.noise:
            return images
        sigma = self.get_uniform_random_tensor(generator, (len(images), 1, 1, 1), 0, self.effects.noise)
        return images + torch.randn(images.shape, generator=generator, device=self.device) * sigma

    def apply_random_jpeg_compression(self, images, generator):
        """JPEG artifacts at a random quality between effects.jpeg_compress and 100."""
        if not self.effects.jpeg_compress:
            return images
        qualities = torch.randint(self.effects.jpeg_compress, 101, (len(images),), generator=generator,
                                  device=self.device).tolist()
        originals = (images * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        decoded = np.stack(list(self.jpeg_pool.map(self.apply_jpeg_compression_artifacts, originals, qualities)))
        return torch.from_numpy(decoded).to(self.device).permute(0, 3, 1, 2).float() / 255
