from fastapi import FastAPI
import uvicorn
import streamlit as st

# images
from image.mnist import mnist_predict
from image.fashion_mnist import fashion_mnist_predict
from image.cifar100 import cifar100_image_predict

# audio
from audio.urban import urban_predict
from audio.gtzan import gtzan_predict
from audio.speech import speech_predict

# text
from text.news import news_predict

ai_app = FastAPI(title='AI models')

st.title('AI MODELS')

with st.sidebar:
    st.header('AI Models')
    v = st.radio('Choose', ['MNIST', 'Fashion MNIST', 'CIFAR-100',
                            'Urban', 'GTZAN', 'Speech Commands',
                            'News'])

# images
if v == 'MNIST':
    mnist_predict()

elif v == 'Fashion MNIST':
    fashion_mnist_predict()

elif v == 'CIFAR-100':
    cifar100_image_predict()

# audio
elif v == 'Urban':
    urban_predict()

elif v == 'GTZAN':
    gtzan_predict()

elif v == 'Speech Commands':
    speech_predict()

# text
elif v == 'News':
    news_predict()

































# from fastapi import FastAPI
# import uvicorn
#
#
# from audio import speech, gtzan, urban
# from image import mnist, fashion_mnist, cifar100
# from text import news
#
#
# app = FastAPI(title="NN App", description="Multi-modal ML API", version="1.0")
#
#
# app.include_router(speech.router, prefix="/audio", tags=["Speech"])
# app.include_router(gtzan.router, prefix="/audio", tags=["GTZAN"])
# app.include_router(urban.router, prefix="/audio", tags=["UrbanSound"])
#
#
# app.include_router(mnist.router, prefix="/image", tags=["MNIST"])
# app.include_router(fashion_mnist.router, prefix="/image", tags=["FashionMNIST"])
# app.include_router(cifar100.router, prefix="/image", tags=["CIFAR100"])
#
#
# app.include_router(news.router, prefix="/text", tags=["News"])


# if __name__ == "__main__":
#     uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
