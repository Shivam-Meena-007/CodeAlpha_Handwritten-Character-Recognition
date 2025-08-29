import matplotlib.pyplot as plt

def accuracy(preds, labels):
    return (preds == labels).sum().item() / len(labels)

def plot_sample_images(images, labels, preds=None):
    images = images[:8]
    labels = labels[:8]
    plt.figure(figsize=(10, 4))
    for i in range(8):
        plt.subplot(2, 4, i+1)
        plt.imshow(images[i].squeeze(), cmap="gray")
        title = f"True: {labels[i]}"
        if preds is not None:
            title += f"\nPred: {preds[i]}"
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.show()
