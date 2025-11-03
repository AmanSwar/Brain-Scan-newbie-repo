import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image

class WindowingTransform:
    """Apply Hounsfield windowing for CT images to enhance contrast"""
    def __init__(self, window_center=40, window_width=80):
        self.window_center = window_center
        self.window_width = window_width
    
    def __call__(self, img):
        # Convert to numpy if needed
        if isinstance(img, torch.Tensor):
            img = img.numpy()
        elif isinstance(img, Image.Image):
            img = np.array(img, dtype=np.float32)
        else:
            img = np.array(img, dtype=np.float32)
        
        # Apply windowing
        window_min = self.window_center - self.window_width / 2
        window_max = self.window_center + self.window_width / 2
        img = np.clip(img, window_min, window_max)
        img = (img - window_min) / (window_max - window_min)
        
        return torch.FloatTensor(img)


class RandomRotationCT:
    """Random rotation for CT images (small angles for medical images)"""
    def __init__(self, max_angle=15):
        self.max_angle = max_angle
    
    def __call__(self, img):
        angle = np.random.uniform(-self.max_angle, self.max_angle)
        return F.rotate(img, angle, fill=0)


class RandomElasticDeform:
    """Apply elastic deformation to augment CT images"""
    def __init__(self, alpha=30, sigma=5, probability=0.5):
        self.alpha = alpha
        self.sigma = sigma
        self.probability = probability
    
    def __call__(self, img):
        if np.random.rand() > self.probability:
            return img
        
        if isinstance(img, torch.Tensor):
            img_np = img.numpy()
        else:
            img_np = np.array(img)
        
        shape = img_np.shape
        dx = np.random.randn(*shape) * self.sigma
        dy = np.random.randn(*shape) * self.sigma
        
        x, y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
        x = (x + dx * self.alpha).astype(np.float32)
        y = (y + dy * self.alpha).astype(np.float32)
        
        # Clip to valid range
        x = np.clip(x, 0, shape[0] - 1)
        y = np.clip(y, 0, shape[1] - 1)
        
        # Bilinear interpolation
        from scipy import ndimage
        deformed = ndimage.map_coordinates(img_np, [x, y], order=1, mode='constant', cval=0)
        
        return torch.FloatTensor(deformed)


# Training Transformations (with augmentation)
train_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    WindowingTransform(window_center=40, window_width=80),  # Brain window
    transforms.RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    RandomRotationCT(max_angle=15),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.Normalize(
        mean=[0.5],
        std=[0.2]
    ),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    transforms.Resize((224, 224))
])

# Validation/Test Transformations (minimal augmentation)
val_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    WindowingTransform(window_center=40, window_width=80),  # Brain window
    transforms.Normalize(
        mean=[0.5],
        std=[0.2]
    ),
    transforms.Resize((256, 256))
])

# Alternative: Simple transformations (if you prefer)
simple_train_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    WindowingTransform(window_center=40, window_width=80),
    transforms.RandomRotation(degrees=10),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.Normalize(mean=[0.5], std=[0.2])
])

simple_val_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    WindowingTransform(window_center=40, window_width=80),
    transforms.Normalize(mean=[0.5], std=[0.2])
])


# Example usage:
if __name__ == "__main__":
    # Load your CT image
    img = Image.open("path_to_your_ct_image.jpg")
    
    # Apply training transforms
    augmented_img = train_transforms(img)
    print(f"Augmented image shape: {augmented_img.shape}")
    print(f"Augmented image range: [{augmented_img.min():.4f}, {augmented_img.max():.4f}]")
    
    # Apply validation transforms
    val_img = val_transforms(img)
    print(f"Validation image shape: {val_img.shape}")