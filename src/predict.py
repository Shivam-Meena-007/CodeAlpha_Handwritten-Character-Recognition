import torch
from torchvision import transforms
from PIL import Image
from src.model import CNNModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def predict(image_path, dataset="MNIST"):
    num_classes = 10 if dataset=="MNIST" else 26
    model = CNNModel(num_classes).to(DEVICE)
    model.load_state_dict(torch.load(f"saved_models/{dataset}_model.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    img = Image.open(image_path)
    img = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img)
        _, pred = torch.max(output, 1)
    print(f"Predicted Label: {pred.item()}")

if __name__ == "__main__":
    predict("samples/sample1.png", dataset="MNIST")
