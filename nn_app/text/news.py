import streamlit as st
import torch
import torch.nn as nn
from torchtext.data.utils import get_tokenizer
from googletrans import Translator


class CheckNews(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.lin = nn.Linear(128, 4)

    def forward(self, text):
        x = self.emb(text)
        _, (hidden, _) = self.lstm(x)
        hidden = hidden.squeeze(0)
        out = self.lin(hidden)
        return out


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = get_tokenizer("basic_english")
label_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}


vocab = torch.load("models/vocab.pth", map_location=device)
vocab.set_default_index(vocab["<unk>"])

model = CheckNews(len(vocab))
model.load_state_dict(torch.load("models/checknews_model.pth", map_location=device))
model.to(device)
model.eval()

translator = Translator()



def change_text(text: str):
    return [vocab[token] for token in tokenizer(text) if token in vocab]


def predict(text: str) -> int:
    tensor = torch.tensor(change_text(text), dtype=torch.int64).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        pred = torch.argmax(output, dim=1).item()
    return pred + 1


def news_predict():
    st.title("AG_NEWS Text Classifier 📰")
    st.text("Введите текст на любом языке — модель предскажет категорию новости")

    text_input = st.text_area("Введите текст:")

    if st.button("Классифицировать"):
        if not text_input.strip():
            st.warning("Пожалуйста, введите текст!")
            return

        try:
            translated = translator.translate(text_input, dest="en")

            pred_label = predict(translated.text)
            class_name = label_map.get(pred_label, "Unknown")

            st.success(f"Translated text: {translated.text}")
            st.success(f"Class index: {pred_label}, Class name: {class_name}")

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")


