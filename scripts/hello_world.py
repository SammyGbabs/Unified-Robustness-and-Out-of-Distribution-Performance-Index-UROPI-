import torch
import torchvision
import torchvision.transforms as transforms

# Load CIFAR-10 test set
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=32,
    shuffle=False
)

# Print one batch shape
images, labels = next(iter(loader))
print(f"Batch image shape: {images.shape}")
print(f"Batch label shape: {labels.shape}")
print(f"PyTorch version: {torch.__version__}")
print("Hello UROPI! Environment is working correctly.")