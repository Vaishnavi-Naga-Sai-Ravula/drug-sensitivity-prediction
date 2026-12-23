"""Optional local inference API. Deploy behind TLS, authentication and request limits."""
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from pathdsp.inference import candidate_model_resource, inference_model_version, model_resource, dataset_resource, predict_pairs

@asynccontextmanager
async def lifespan(app):
    from pathdsp.operations import validate_deployment_config
    validate_deployment_config()
    model_resource()
    candidate_model_resource()
    for name in ('GDSC', 'CCLE'):
        dataset_resource(name)
    yield

app = FastAPI(title='PathDSP Research Inference', version='1.0.0', lifespan=lifespan)

from pathdsp.operations import ApiControls
controls = ApiControls()
app.middleware('http')(controls.middleware)

@app.get('/health/live')
def live():
    return {'status':'alive'}

@app.get('/v1/intended-use')
def intended_use():
    from pathdsp.readiness import intended_use_status
    return intended_use_status()

@app.get('/v1/model-card')
def model_card():
    from pathdsp.evidence import prediction_evidence
    bundle = dataset_resource('GDSC')
    return prediction_evidence('GDSC', bundle.drug_ids[0], bundle.cell_ids[0])

class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drug: str = Field(min_length=1, max_length=128)
    cell: str = Field(min_length=1, max_length=128)

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Literal['GDSC', 'CCLE'] = 'GDSC'
    pairs: list[Pair] = Field(min_length=1, max_length=256)

@app.get('/health/ready')
def ready():
    try:
        versions = {name: inference_model_version(name) for name in ('GDSC', 'CCLE')}
        for name in ('GDSC', 'CCLE'):
            bundle = dataset_resource(name)
            predict_pairs(name, [(bundle.drug_ids[0], bundle.cell_ids[0])])
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(503, 'Model or bundled data failed readiness validation.') from exc
    return {'status': 'ready', 'model_versions': versions, 'purpose': 'research only',
            'clinical_use_validated':False,'meaning':'Inference health only; not clinical or production certification.'}

@app.post('/v1/predict')
def predict(request: PredictionRequest):
    try:
        return predict_pairs(request.dataset, [(pair.drug, pair.cell) for pair in request.pairs])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, 'Inference unavailable; retry shortly.') from exc
