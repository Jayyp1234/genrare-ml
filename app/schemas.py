from pydantic import BaseModel
from typing import Optional


class PredictRequest(BaseModel):
    symptoms: list[str]          # HPO codes, e.g. ["HP:0001903", "HP:0001876"]
    patient_sex: Optional[str] = None   # "M" | "F" | "Other"
    age_group: Optional[str] = None     # "pediatric" | "adult"


class DiseaseScore(BaseModel):
    disease: str
    confidence: float           # 0.0 – 100.0
    african_relevance: bool
    hpo_codes: list[str]        # matching HPO codes from training data


class PredictResponse(BaseModel):
    predictions: list[DiseaseScore]
    model_version: str
