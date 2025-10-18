from fastapi import APIRouter, UploadFile, File, HTTPException
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
from torchaudio.transforms import Resample
import soundfile as sf
import io
import os
import streamlit as st

router = APIRouter()


class CheckAudio(nn.Module):
    def __init__(self, n_classes=35):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.fc(x)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------
# Абсолюттук жол менен models папкасын табуу
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(BASE_DIR, "models", "label.pth")
MODEL_PATH = os.path.join(BASE_DIR, "models", "speechcommands.pth")
# ------------------------------------------------

# Labels
labels = torch.load(LABELS_PATH, map_location=device)
index_to_labels = {ind: lab for ind, lab in enumerate(labels)}

# Model load
model = CheckAudio()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64
)
max_len = 100


def change_audio(waveform, sample_rate):
    waveform = torch.tensor(waveform)

    if sample_rate != 16000:
        resample = Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = resample(waveform.unsqueeze(0)).squeeze(0)

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    elif spec.shape[1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[1]))

    return spec


def speech_predict():
    st.title('Speech Commands Classifier 🎤')
    st.text('Загрузите аудиофайл (.wav) для распознавания команд')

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

            wf, sr = sf.read(io.BytesIO(data), dtype="float32")

            if wf.ndim > 1:
                wf = wf.mean(axis=1)

            spec = change_audio(wf, sr).unsqueeze(0).to(device)


            with torch.no_grad():
                y_pred = model(spec)
                pred_ind = torch.argmax(y_pred, dim=1).item()
                pred_class = index_to_labels.get(pred_ind, "Unknown")

            st.success(f'Индекс: {pred_ind}')
            st.success(f'Класс: {pred_class}')

        except Exception as e:
            st.exception(f'Ката: {str(e)}')
