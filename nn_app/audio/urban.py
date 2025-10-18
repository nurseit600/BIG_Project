from fastapi import APIRouter, UploadFile, File, HTTPException
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import soundfile as sf
import io
import streamlit as st


router = APIRouter()


class CheckAudio(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*8*8, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

classes = torch.load("models/classes.pth")
index_to_labels = {i: c for i, c in enumerate(classes)}

model = CheckAudio(n_classes=len(classes))
state_dict = torch.load("models/urban_model.pth", map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()


transform = transforms.MelSpectrogram(sample_rate=22050, n_mels=64)
segment_len = 8000
max_len = 128


def preprocess_audio_segment(waveform, sr):
    waveform = torch.tensor(waveform, dtype=torch.float32)

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if sr != 22050:
        resample = transforms.Resample(orig_freq=sr, new_freq=22050)
        waveform = resample(waveform.unsqueeze(0)).squeeze(0)

    if waveform.shape[0] < segment_len:
        waveform = F.pad(waveform, (0, segment_len - waveform.shape[0]))
    elif waveform.shape[0] > segment_len:
        waveform = waveform[:segment_len]

    spec = transform(waveform)

    if spec.shape[1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[1]))
    elif spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    return spec


def urban_predict():
    st.title('UrbanSound 🎵')
    st.text('Загрузите аудиофайл (.wav) для распознавания звуков')

    file = st.file_uploader('Выберите аудиофайл', type=['wav'])

    if not file:
        st.warning('Загрузите аудиофайл')
        return

    st.audio(file)

    if st.button('Распознать'):
        try:
            data = file.read()
            if not data:
                st.error("Файл пустой!")
                return

            # Аудио окуу
            wf, sr = sf.read(io.BytesIO(data), dtype='float32')

            # Preprocessing
            spec = preprocess_audio_segment(wf, sr).unsqueeze(0).to(device)

            # Предсказание
            with torch.no_grad():
                y_pred = model(spec)
                pred_ind = torch.argmax(y_pred, dim=1).item()
                pred_class = index_to_labels.get(pred_ind, "Unknown")

            # Натыйжаны көрсөтүү
            st.success(f"Индекс: {pred_ind}")
            st.success(f"Класс: {pred_class}")

        except Exception as e:
            st.error(f"Ката: {str(e)}")
