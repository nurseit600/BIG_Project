from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import io
import streamlit as st

router = APIRouter()


class FashionMNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = FashionMNISTNet().to(device)


state_dict = torch.load("models/fashion_cnn.pth", map_location=device)
new_state_dict = {k.replace("conv_block", "conv"): v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict, strict=False)
model.eval()


transform = transforms.Compose([
    transforms.Resize((28,28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


classes = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


def fashion_mnist_predict():
    st.title('Fashion MNIST 👗')
    st.text('Загрузите фотографию с одеждой, и модель попытается ее распознать')

    file = st.file_uploader('Выберите изображение', type=['svg', 'png', 'jpg', 'jpeg'])
    if not file:
        st.warning('Загрузи изображение')
        return

    st.image(file, caption='Загрузи изображение')

    if st.button('Определить изображение'):
        try:
            image_data = file.read()
            img = Image.open(io.BytesIO(image_data)).convert("L")  # Grayscale

            # Preprocessing
            transform = transforms.Compose([
                transforms.Resize((28, 28)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            img_tensor = transform(img).unsqueeze(0).to(device)

            # Предсказание
            with torch.no_grad():
                y_pred = model(img_tensor)
                predicted_idx = y_pred.argmax(dim=1).item()

            class_names = [str(i) for i in range(10)]
            predicted_class_name = class_names[predicted_idx]

            st.success(f"Answer class: {predicted_class_name}")

        except Exception as e:
            st.error(f"Ката: {str(e)}")
