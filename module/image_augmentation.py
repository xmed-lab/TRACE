import numpy as np
from PIL import Image

import cv2
from PIL import Image
import random
import numpy as np
from torch import nn as nn
from scipy.optimize import fsolve
from torchvision import transforms
from skimage.feature import local_binary_pattern
from skimage.segmentation import slic
from skimage.color import label2rgb
from skimage.feature import hog

class DirectT:
    def __init__(self):
        pass
    def __call__(self,x):
        return x
    
    
class ColorJitter:
    def __init__(self, s=0.5, p=0.8):
        self.transform = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
        self.p = p

    def __call__(self, img:Image)-> Image:
        transform = transforms.RandomApply([self.transform], p=self.p)
        img = transform(img)
        return img


class RandomCrop:
    def __init__(self, size=(224, 224)):
        self.size = size
        self.transform = transforms.RandomCrop(size=self.size)

    def __call__(self, img:Image)-> Image:
        img = img.resize((336, 336), Image.BILINEAR)
        img = self.transform(img)
        return img


class HorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
        self.transform = transforms.RandomHorizontalFlip(p=self.p)
    def __call__(self, img:Image)-> Image:
        img = self.transform(img)
        return img


# Reduce resolution without changing the size
class LowResolution:
    def __init__(self, scale=0.5):
        """
        scale: The factor by which to reduce the resolution. For example, 0.5 means reducing the resolution to half of the original.
        """
        self.scale = scale

    def __call__(self, img:Image) -> Image:
        w, h = img.size
        new_size = (int(w * self.scale), int(h * self.scale))
        img = img.resize(new_size, Image.BILINEAR)
        img = img.resize((w, h), Image.BILINEAR)
        return img


class Mosaic:
    def __init__(self, mosaic_level=16):
        """
        mosaic_level: Controls the level of mosaic (block size). The larger the value, the coarser the mosaic.
        Typical values: 8, 16, 32, 64...
        """
        self.mosaic_level = mosaic_level

    def __call__(self, img:Image) -> Image:
        img = np.array(img)
        h, w, _ = img.shape

        # Resize the image to a smaller size and then back to the original size
        small = cv2.resize(img, (w // self.mosaic_level, h // self.mosaic_level), interpolation=cv2.INTER_LINEAR)
        mosaic_img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

        return Image.fromarray(mosaic_img)


class GrayScale:
    def __init__(self, p=0.5):
        self.p = p
        self.transform = transforms.RandomGrayscale(p=self.p)

    def __call__(self, img)-> Image:
        img = self.transform(img)
        return img


class GaussianBlur:
    def __init__(self, blur_kernel_size, fluctuation_range=0):
        self.blur_kernel_size = blur_kernel_size
        self.fluctuation_range = fluctuation_range

    def __call__(self, img):
        img_np = np.array(img)
        if img_np.shape[2] == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        if self.fluctuation_range > 0:
            # Randomly fluctuate the blur kernel size
            blur_kernel_size = random.randint(max(1, self.blur_kernel_size - self.fluctuation_range), 
                                              self.blur_kernel_size + self.fluctuation_range)
            # Ensure the kernel size is within a valid range
            if blur_kernel_size % 2 == 0:
                blur_kernel_size += 1
        else:
            blur_kernel_size = self.blur_kernel_size
        
        img_blur = cv2.GaussianBlur(img_np, (blur_kernel_size, blur_kernel_size), 0)
        img_blur = cv2.cvtColor(img_blur, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_blur)
    
    
class GaussianNoise:
    def __init__(self, mean=0.0, std=10.0, fluctuation_range=0):
        """
        Adds a Gaussian noise augmentation class.

        Args:
            mean (float): The mean of the noise.
            std (float): The standard deviation (magnitude) of the noise.
        """
        self.mean = mean
        self.std = std
        self.fluctuation_range = fluctuation_range

    def __call__(self, img):
        img_np = np.array(img).astype(np.float32)
        
        if self.fluctuation_range > 0:
            # Randomly fluctuate the standard deviation
            # Ensure the standard deviation is within a valid range
            std = random.randint(max(1, self.std - self.fluctuation_range), self.std + self.fluctuation_range)
        else:
            std = self.std

        # Generate Gaussian noise with the same shape as the image
        noise = np.random.normal(self.mean, std, img_np.shape).astype(np.float32)

        # Add the noise to the image and clip the values to ensure they remain valid pixel values
        img_noisy = img_np + noise
        img_noisy = np.clip(img_noisy, 0, 255).astype(np.uint8)

        return Image.fromarray(img_noisy)


class FoveaBlur:
    def __init__(self, h, w, blur_kernel_size, curve_type='exp', *args, **kwargs):
        self.blur_kernel_size = blur_kernel_size
        self.mask = np.zeros((h,w), np.float32)
        
        center = (w // 2, h // 2)
        max_distance = np.sqrt((h - center[1] - 1) ** 2 + (w - center[0] - 1) ** 2)
        c = 0.5
        center_resolution = 1-c
        edge_resolution = 0

        initial_guess = [1.0, 1.0]
        def equations(vars):
            t, r = vars
            eq1 = r * (t - np.sin(t)) - 1  # x = 1
            eq2 = -r * (1 - np.cos(t)) + 1.0  # y = 0
            return [eq1, eq2]
        solution = fsolve(equations, initial_guess)
        t_max, r_solution = solution
        self.r = r_solution

        fun_degrade = getattr(self, curve_type, None)
        for i in range(h):
            for j in range(w):
                distance = np.sqrt((i - center[1]) ** 2 + (j - center[0]) ** 2)
                x0 = min(1,distance/max_distance)
                y0 = fun_degrade(x0,**kwargs)
                self.mask[i, j] = edge_resolution + (center_resolution - edge_resolution) * y0

    def alphaBlend(self, img1, img2, mask):
        alpha = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        blended = cv2.convertScaleAbs(img1*(1-alpha) + img2*alpha)
        return blended
    
    def __call__(self, img, blur_kernel_size=None): 
        if blur_kernel_size ==None:
            blur_kernel_size = self.blur_kernel_size
        img = np.array(img)
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        blured = cv2.GaussianBlur(img, (blur_kernel_size,blur_kernel_size), 0)
        blended = self.alphaBlend(img, blured, 1- self.mask)
        blended = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
        return Image.fromarray(blended)
    
    def linear(self,x,**kwargs):
        return 1-x
    
    def exp(self,x,**kwargs):
        system_g = kwargs.get('system_g', 4)
        return  np.exp(-system_g * x)
    
    def quadratic(self,x,**kwargs):
        return  1 - x**2
    
    def log(self,x,**kwargs):
        b = 1/(np.e-1)
        a = np.log(b) + 1
        return  a - np.log(x + b)
    
    def brachistochrone(self, x, **kwargs):
        def equation(t):
            return t - np.sin(t) - (x / self.r)

        t0 = fsolve(equation, [1.0, 1.0])[0]
        y0 = -self.r * (1 - np.cos(t0)) + 1.0
        return y0


# Augmentations previously in extract_feature.py
class FourierPhaseOnly:
    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_gray = cv2.cvtColor(np.array(img.resize((512, 512), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        f = np.fft.fft2(img_gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = np.abs(fshift)
        phase_spectrum = np.angle(fshift)
        const_magnitude = np.mean(magnitude_spectrum)
        fshift_reconstructed = const_magnitude * np.exp(1j * phase_spectrum)
        f_ishift = np.fft.ifftshift(fshift_reconstructed)
        img_phase_only = np.abs(np.fft.ifft2(f_ishift))
        img_phase_only = cv2.normalize(img_phase_only, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return Image.fromarray(img_phase_only).convert("RGB").resize(original_size, Image.BILINEAR)


class GaborMaxResponse:
    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_gray = cv2.cvtColor(np.array(img.resize((512, 512), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        gabor_responses = []
        ksize = 31
        for theta in np.arange(0, np.pi, np.pi / 4):
            kern = cv2.getGaborKernel((ksize, ksize), 4.0, theta, 10.0, 0.5, 0, ktype = cv2.CV_32F)
            fimg = cv2.filter2D(img_gray, cv2.CV_32F, kern)
            gabor_responses.append(np.abs(fimg))
        img_gabor = np.max(gabor_responses, axis = 0)
        img_gabor = cv2.normalize(img_gabor, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return Image.fromarray(img_gabor).convert("RGB").resize(original_size, Image.BILINEAR)


class GradientX:
    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_gray = cv2.cvtColor(np.array(img.resize((512, 512), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize = 3)
        img_grad_x = cv2.convertScaleAbs(sobel_x)
        return Image.fromarray(img_grad_x).convert("RGB").resize(original_size, Image.BILINEAR)


class LBPTexture:
    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_gray = cv2.cvtColor(np.array(img.resize((512, 512), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        radius = 1
        n_points = 8 * radius
        img_lbp = local_binary_pattern(img_gray, n_points, radius, method = "uniform")
        img_lbp = cv2.normalize(img_lbp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return Image.fromarray(img_lbp).convert("RGB").resize(original_size, Image.BILINEAR)


class PatchShuffling:
    def __init__(self, patch_size = 32):
        self.patch_size = patch_size

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_rgb = np.array(img.resize((512, 512), Image.BILINEAR))
        h, w, c = img_rgb.shape
        patch_size = self.patch_size
        h_crop = h - h % patch_size
        w_crop = w - w % patch_size
        img_cropped = img_rgb[:h_crop, :w_crop, :]
        num_y, num_x = h_crop // patch_size, w_crop // patch_size
        patches = img_cropped.reshape(num_y, patch_size, num_x, patch_size, c).swapaxes(1, 2)
        flat_patches = patches.reshape(-1, patch_size, patch_size, c)
        np.random.shuffle(flat_patches)
        shuffled_img = flat_patches.reshape(num_y, num_x, patch_size, patch_size, c)
        img_shuffled = shuffled_img.swapaxes(1, 2).reshape(h_crop, w_crop, c)
        return Image.fromarray(img_shuffled).resize(original_size, Image.BILINEAR)


class HighPassLaplacian:
    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_gray = cv2.cvtColor(np.array(img.resize((512, 512), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(img_gray, cv2.CV_64F)
        img_highpass = cv2.convertScaleAbs(laplacian)
        return Image.fromarray(img_highpass).convert("RGB").resize(original_size, Image.BILINEAR)


class ColorSegmentSLIC:
    def __init__(self, n_segments = 800, compactness = 15, sigma = 1):
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_rgb = np.array(img.resize((512, 512), Image.BILINEAR))
        segments_slic = slic(
            img_rgb,
            n_segments = self.n_segments,
            compactness = self.compactness,
            sigma = self.sigma,
            start_label = 1,
        )
        img_segmentation = label2rgb(segments_slic, img_rgb, kind = "avg")
        img_segmentation = (img_segmentation * 255).astype(np.uint8)
        return Image.fromarray(img_segmentation).resize(original_size, Image.BILINEAR)


# New LOW-level feature augmentations
class CannyEdgeMap:
    def __init__(self, threshold1 = 50, threshold2 = 150):
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_gray = cv2.cvtColor(np.array(img.resize((512, 512), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(img_gray, self.threshold1, self.threshold2)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations = 1)
        return Image.fromarray(edges).convert("RGB").resize(original_size, Image.BILINEAR)


class HOGVisualization:
    def __init__(self, orientations = 9, pixels_per_cell = 16, cells_per_block = 2):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_resized = np.array(img.resize((512, 512), Image.BILINEAR))
        img_gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY) if len(img_resized.shape) == 3 else img_resized

        hog_features = hog(
            img_gray,
            orientations = self.orientations,
            pixels_per_cell = (self.pixels_per_cell, self.pixels_per_cell),
            cells_per_block = (self.cells_per_block, self.cells_per_block),
            visualize = True,
            channel_axis = None
        )
        _, hog_image = hog_features if isinstance(hog_features, tuple) else (hog_features, None)

        if hog_image is None:
            hog_image = hog_features

        hog_image = cv2.normalize(hog_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        hog_image = cv2.cvtColor(hog_image, cv2.COLOR_GRAY2RGB) if len(hog_image.shape) == 2 else hog_image

        return Image.fromarray(hog_image).resize(original_size, Image.BILINEAR)


class BilateralFilter:
    def __init__(self, diameter = 9, sigma_color = 75, sigma_space = 75):
        self.diameter = diameter
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_np = np.array(img.resize((512, 512), Image.BILINEAR))
        if img_np.shape[2] == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        bilateral = cv2.bilateralFilter(img_np, self.diameter, self.sigma_color, self.sigma_space)
        bilateral = cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB)

        return Image.fromarray(bilateral).resize(original_size, Image.BILINEAR)


class ColorBlockSLIC:
    def __init__(self, n_segments = 2000, compactness = 15, sigma = 1):
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_rgb = np.array(img.resize((512, 512), Image.BILINEAR))
        segments_slic = slic(
            img_rgb,
            n_segments = self.n_segments,
            compactness = self.compactness,
            sigma = self.sigma,
            start_label = 1,
        )
        img_segmentation = label2rgb(segments_slic, img_rgb, kind = "avg")
        img_segmentation = (img_segmentation * 255).astype(np.uint8)
        return Image.fromarray(img_segmentation).resize(original_size, Image.BILINEAR)


# New HIGH-level feature augmentations
class CoarseAveragePooling:
    def __init__(self, pool_factor = 16):
        self.pool_factor = pool_factor

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_np = np.array(img.resize((512, 512), Image.BILINEAR))

        h, w = img_np.shape[:2]
        new_h = h // self.pool_factor
        new_w = w // self.pool_factor

        img_reshaped = img_np[:new_h * self.pool_factor, :new_w * self.pool_factor]
        if len(img_reshaped.shape) == 3:
            img_coarse = img_reshaped.reshape(
                new_h, self.pool_factor, new_w, self.pool_factor, img_reshaped.shape[2]
            ).mean(axis = (1, 3)).astype(np.uint8)
        else:
            img_coarse = img_reshaped.reshape(
                new_h, self.pool_factor, new_w, self.pool_factor
            ).mean(axis = (1, 3)).astype(np.uint8)

        img_upsampled = cv2.resize(img_coarse, (w, h), interpolation = cv2.INTER_NEAREST)

        return Image.fromarray(img_upsampled).resize(original_size, Image.BILINEAR)


class CoarseMaxPooling:
    def __init__(self, pool_factor = 16):
        self.pool_factor = pool_factor

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_np = np.array(img.resize((512, 512), Image.BILINEAR))

        h, w = img_np.shape[:2]
        new_h = h // self.pool_factor
        new_w = w // self.pool_factor

        img_reshaped = img_np[:new_h * self.pool_factor, :new_w * self.pool_factor]
        if len(img_reshaped.shape) == 3:
            img_coarse = img_reshaped.reshape(
                new_h, self.pool_factor, new_w, self.pool_factor, img_reshaped.shape[2]
            ).max(axis = (1, 3)).astype(np.uint8)
        else:
            img_coarse = img_reshaped.reshape(
                new_h, self.pool_factor, new_w, self.pool_factor
            ).max(axis = (1, 3)).astype(np.uint8)

        img_upsampled = cv2.resize(img_coarse, (w, h), interpolation = cv2.INTER_NEAREST)

        return Image.fromarray(img_upsampled).resize(original_size, Image.BILINEAR)


class CoarseSLIC:
    def __init__(self, n_segments = 50, compactness = 15, sigma = 1):
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma

    def __call__(self, img: Image.Image) -> Image.Image:
        original_size = img.size
        img_rgb = np.array(img.resize((512, 512), Image.BILINEAR))
        segments_slic = slic(
            img_rgb,
            n_segments = self.n_segments,
            compactness = self.compactness,
            sigma = self.sigma,
            start_label = 1,
        )
        img_segmentation = label2rgb(segments_slic, img_rgb, kind = "avg")
        img_segmentation = (img_segmentation * 255).astype(np.uint8)
        return Image.fromarray(img_segmentation).resize(original_size, Image.BILINEAR)


# Testing Entry
# Hint: run with 'python -m module.image_augmentation'
#       to generate all possible augmentation grid.
if __name__ == "__main__":
    
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    # Create or load a test image
    try:
        test_img_path = "./data/things_eeg/image_set/test_images/00001_aircraft_carrier/aircraft_carrier_06s.jpg"
        test_img = Image.open(test_img_path).convert('RGB').resize((224, 224))
    except:
        # Fallback: create a synthetic test image
        test_img = Image.new('RGB', (224, 224), color = 'white')
        from PIL import ImageDraw
        draw = ImageDraw.Draw(test_img)
        draw.rectangle([50, 50, 150, 150], fill = 'red')
        draw.ellipse([100, 100, 180, 180], fill = 'blue')

    # Define all augmentations
    augmentations = [
        ("Original", DirectT()),
        ("GaussianBlur", GaussianBlur(blur_kernel_size = 15, fluctuation_range = 0)),
        ("GaussianNoise", GaussianNoise(mean = 0.0, std = 25.0, fluctuation_range = 0)),
        ("LowResolution", LowResolution(scale = 0.1)),
        ("Mosaic", Mosaic(mosaic_level = 5)),
        ("GaborMaxResponse", GaborMaxResponse()),
        ("GradientX", GradientX()),
        ("LBPTexture", LBPTexture()),
        ("PatchShuffling", PatchShuffling(patch_size = 32)),
        ("FourierPhaseOnly", FourierPhaseOnly()),
        ("HighPassLaplacian", HighPassLaplacian()),
        ("ColorSegmentSLIC", ColorSegmentSLIC(n_segments = 800, compactness = 15, sigma = 1)),
        ("CannyEdgeMap", CannyEdgeMap(threshold1 = 50, threshold2 = 150)),
        ("HOGVisualization", HOGVisualization(orientations = 9, pixels_per_cell = 16, cells_per_block = 2)),
        ("BilateralFilter", BilateralFilter(diameter = 9, sigma_color = 75, sigma_space = 75)),
        ("ColorBlockSLIC", ColorBlockSLIC(n_segments = 2000, compactness = 15, sigma = 1)),
        ("CoarseAveragePooling", CoarseAveragePooling(pool_factor = 16)),
        ("CoarseMaxPooling", CoarseMaxPooling(pool_factor = 16)),
        ("CoarseSLIC", CoarseSLIC(n_segments = 50, compactness = 15, sigma = 1)),
    ]

    # Apply all augmentations
    aug_images = []
    for name, aug in augmentations:
        try:
            aug_img = aug(test_img)
            aug_images.append((name, aug_img))
            print(f"[OK] {name}")
        except Exception as e:
            print(f"[ERROR] {name}: {e}")

    # Create grid visualization
    n_augs = len(aug_images)
    n_cols = 5
    n_rows = (n_augs + n_cols - 1) // n_cols

    fig = plt.figure(figsize = (20, 4 * n_rows))
    gs = GridSpec(n_rows, n_cols, figure = fig, hspace = 0.3, wspace = 0.3)

    for idx, (name, aug_img) in enumerate(aug_images):
        ax = fig.add_subplot(gs[idx // n_cols, idx % n_cols])
        ax.imshow(aug_img)
        ax.set_title(name, fontsize = 10, fontweight = 'bold')
        ax.axis('off')

    # Save the figure
    output_path = "./augmentation_test_grid.png"
    plt.savefig(output_path, dpi = 100, bbox_inches = 'tight')
    print(f"\n[OK] Augmentation grid saved to: {output_path}")
    plt.close()
