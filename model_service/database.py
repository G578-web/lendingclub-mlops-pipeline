import os
from datetime import datetime

from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://dsp_admin:change_me@db:5432/dsp_predictions")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    loan_amnt = Column(Float, nullable=False)
    term = Column(Float, nullable=False)
    int_rate = Column(Float, nullable=False)
    annual_inc = Column(Float, nullable=False)
    dti = Column(Float, nullable=False)
    prediction = Column(Integer, nullable=False)
    model_version = Column(String, default="1.0")
    source = Column(String, default="webapp")
    created_at = Column(DateTime, default=datetime.utcnow)


class TrainingStats(Base):
    """Per-feature training distribution, the drift baseline for the dashboard.

    One row per (model_version, feature). Numerical features fill mean/std/
    min/max; categorical features add one row per category with its frequency.
    Only the promoted (champion) model's stats should be used as the baseline.
    """
    __tablename__ = "training_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_version = Column(String, nullable=False)
    feature_name = Column(String, nullable=False)
    feature_type = Column(String, nullable=False)   # "numerical" or "categorical"
    category = Column(String, nullable=True)        # set for categorical rows
    mean = Column(Float, nullable=True)
    std = Column(Float, nullable=True)
    min = Column(Float, nullable=True)
    max = Column(Float, nullable=True)
    frequency = Column(Float, nullable=True)         # categorical proportion (0-1)
    created_at = Column(DateTime, default=datetime.utcnow)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
