import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim as optim

# Choose device: MPS on Mac if available, else CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Dataset & DataLoader (only needed if you retrain)
train = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor(),
)

dataset = DataLoader(train, batch_size=32, shuffle=True)


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, (3, 3)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (3, 3)),
            nn.ReLU(),
            nn.Conv2d(64, 128, (3, 3)),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 22 * 22, 10),
        )

    def forward(self, x):
        return self.model(x)


clf = ImageClassifier().to(device)
opt = optim.Adam(clf.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

if __name__ == "__main__":
    state_dict = torch.load("model_state.pt", map_location=device)
    clf.load_state_dict(state_dict)
    clf.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])

    img = Image.open("img_1.jpg")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = clf(img_tensor)
        pred = torch.argmax(logits, dim=1).item()

    print("Predicted digit:", pred)

    X, y = next(iter(dataset))
    X = X.to(device)
    y = y.to(device)

    with torch.no_grad():
        logits_batch = clf(X)
        preds_batch = torch.argmax(logits_batch, dim=1)

    print("True labels:    ", y[:10].tolist())
    print("Predicted labels:", preds_batch[:10].tolist())

    # ---- TRAINING BLOCK (optional, uncomment if you want to retrain) ----
    '''
    for epoch in range(10):
        for X, y in dataset:
            X, y = X.to(device), y.to(device)
            yhat = clf(X)
            loss = loss_fn(yhat, y)

            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"Epoch {epoch} Loss: {loss.item()}")

    torch.save(clf.state_dict(), "model_state.pt")
    '''
