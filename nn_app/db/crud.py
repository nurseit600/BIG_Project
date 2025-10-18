from sqlalchemy.orm import Session
from . import models, schema


def create_prediction(db: Session, prediction: schema.PredictionCreate):
    db_prediction = models.Prediction(
        filename=prediction.filename,
        predicted_class=prediction.predicted_class,
        confidence=prediction.confidence
    )
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    return db_prediction
