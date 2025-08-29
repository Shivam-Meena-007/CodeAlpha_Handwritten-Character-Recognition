import torch
import torch.nn as nn
import torch.optim as optim
from src.model import CNNModel
from src.data import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train_model(dataset="MNIST", epochs=10, batch_size=64, lr=0.001):
    train_loader, test_loader, num_classes = get_dataloaders(dataset, batch_size)
    model = CNNModel(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Evaluate model
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}, Test Acc: {correct/total:.4f}")

    torch.save(model.state_dict(), f"saved_models/{dataset}_model.pth")
    print(f"Model saved at saved_models/{dataset}_model.pth")

if __name__ == "__main__":
    train_model(dataset="MNIST", epochs=10)
