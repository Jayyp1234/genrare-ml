# GenRARE ML Service

FastAPI service serving a Random Forest classifier for rare genetic disease prediction in African populations.

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally (trains model from CSV on first start, ~5 seconds)
uvicorn app.main:app --reload --port 8000
```

## Endpoints

- `GET /health` — Model status check
- `POST /predict` — Disease prediction from HPO codes

## Example Request

```json
POST /predict
{
  "symptoms": ["HP:0001903", "HP:0002932", "HP:0001977"],
  "patient_sex": "M",
  "age_group": "pediatric"
}
```
