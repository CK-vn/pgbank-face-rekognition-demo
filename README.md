# Cloud Kinetics - Facial Recognition POC

Streamlit application for KYC validation using:

- Face Match (1:1): `CompareFaces`
- Face Search (1:N): `IndexFaces` + `SearchFacesByImage`
- Optional Bedrock parallel assessment for spoof/gender consistency hints

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure AWS credentials (profile, env vars, or role):

```bash
export AWS_REGION=ap-northeast-1
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
```

## 2) Run

```bash
streamlit run streamlit_app.py
```

Then use the left navigation menu to switch pages:
- `Face Match (1:1)` (default)
- `Face Indexing` (create collection + bulk upload up to 100 images)
- `Face Search (1:N)`

## 3) IAM permissions

Minimum permissions for this POC:

- `rekognition:CompareFaces`
- `rekognition:DetectFaces`
- `rekognition:CreateCollection`
- `rekognition:IndexFaces`
- `rekognition:SearchFacesByImage`
- `bedrock:InvokeModel` (if Bedrock mode is enabled)

## 4) Notes

- Face Search POC scope should stay around 100 indexed images to control cost.
- Bedrock output is a secondary risk signal and should not be the sole identity decision source.
