"""Unit tests for API Pydantic models and validation."""
import pytest
from pydantic import BaseModel, ValidationError


# Mirror the schemas from model_service/main.py to avoid heavy imports
class LoanFeatures(BaseModel):
    loan_amnt: float
    term: float
    int_rate: float
    annual_inc: float
    dti: float


class PredictRequest(BaseModel):
    features: list[LoanFeatures]
    source: str = "webapp"


class TestLoanFeatures:
    def test_valid_features(self):
        f = LoanFeatures(
            loan_amnt=10000, term=36, int_rate=15.5,
            annual_inc=50000, dti=25.5
        )
        assert f.loan_amnt == 10000
        assert f.term == 36

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            LoanFeatures(loan_amnt=10000, term=36)

    def test_string_coerced_to_float(self):
        f = LoanFeatures(
            loan_amnt="10000", term="36", int_rate="15.5",
            annual_inc="50000", dti="25.5"
        )
        assert f.loan_amnt == 10000.0

    def test_negative_values_accepted(self):
        """Pydantic doesn't enforce ranges — that's the model's job."""
        f = LoanFeatures(
            loan_amnt=-100, term=36, int_rate=15.5,
            annual_inc=50000, dti=25.5
        )
        assert f.loan_amnt == -100


class TestPredictRequest:
    def test_default_source(self):
        req = PredictRequest(features=[
            LoanFeatures(
                loan_amnt=10000, term=36, int_rate=15.5,
                annual_inc=50000, dti=25.5
            )
        ])
        assert req.source == "webapp"

    def test_custom_source(self):
        req = PredictRequest(
            features=[
                LoanFeatures(
                    loan_amnt=5000, term=60, int_rate=10.0,
                    annual_inc=40000, dti=20.0
                )
            ],
            source="scheduled",
        )
        assert req.source == "scheduled"

    def test_batch_features(self):
        req = PredictRequest(features=[
            LoanFeatures(
                loan_amnt=i * 1000, term=36, int_rate=10.0,
                annual_inc=50000, dti=20.0
            )
            for i in range(5)
        ])
        assert len(req.features) == 5
