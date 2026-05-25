import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from robustbench.utils import load_model

# Load pretrained Standard ResNet-18 from RobustBench
model = load_model(model_name='Standard', dataset='cifar10', threat_model='Linf')
model.eval()

# CIFAR-10 test set
transform = transforms.Compose([transforms.ToTensor()])
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)

# Evaluate clean accuracy
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

clean_acc = 100. * correct / total
print(f"Clean accuracy on CIFAR-10 test set: {clean_acc:.2f}%")
print(f"Expected (leaderboard): ~94.78%")
print(f"Within 0.1%: {abs(clean_acc - 94.78) <= 0.1}")