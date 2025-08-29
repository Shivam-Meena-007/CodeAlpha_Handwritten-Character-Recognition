import torch
from torchvision import datasets, transforms

def get_dataloaders(dataset="MNIST", batch_size=64, emnist_split="letters"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    if dataset == "MNIST":
        train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        num_classes = 10
    else:
        train_dataset = datasets.EMNIST(root="./data", split=emnist_split, train=True, download=True, transform=transform)
        test_dataset = datasets.EMNIST(root="./data", split=emnist_split, train=False, download=True, transform=transform)
        num_classes = len(train_dataset.classes)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, num_classes
