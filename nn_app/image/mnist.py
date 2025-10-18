from fastapi import APIRouter, UploadFile, File, HTTPException
import io
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import streamlit as st

router = APIRouter()


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16*14*14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


model = CheckImage().to(device)
model.load_state_dict(torch.load('models/model (1).pth', map_location=device))
model.eval()


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28,28)),
    transforms.ToTensor()
])


def mnist_predict():
    st.title('MNIST Classifier 🔢')
    st.text('Загрузите изображение с цифрой, и модель попробует её распознать')

    file = st.file_uploader('Выберите изображение', type=['svg', 'png', 'jpg', 'jpeg'])
    if not file:
        st.warning('Загрузи изображение')
        return

    st.image(file, caption='Загрузи изображение')

    if st.button('Определить изображение'):
        try:
            image_data = file.read()
            if not image_data:
                st.error('Файл не загружен!')
                return

            img = Image.open(io.BytesIO(image_data)).convert("L")  # Grayscale
            img_tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                y_pred = model(img_tensor)
                pred = y_pred.argmax(dim=1).item()

            st.success(f'Answer: {pred}')

        except Exception as e:
            st.error(f'Ката: {str(e)}')

