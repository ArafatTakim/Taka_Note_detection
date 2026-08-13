# Bangladeshi Taka Note Detection — REST API & Docker

Deployment of a Phase-1 trained YOLOv11 model as a REST API, containerized with Docker.

## Folder structure

```
taka-detector/
├── app.py              # Model loading + inference pipeline + FastAPI app + CLI demo (single file)
├── requirements.txt    # Python dependencies
├── Dockerfile           # Container build definition
├── weights/
│   └── best.pt          # Trained YOLOv11 weights from Phase-1 (add this yourself, see below)
├── test_images/         # Put your 5+ test images here
├── test_api.sh          # curl-based smoke test script
└── README.md
```

> **Add your model weights**: place your Phase-1 trained file at `weights/best.pt`
> (or point `MODEL_WEIGHTS_PATH` at a different location).

---

## 1. Run locally (no Docker)

```bash
pip install -r requirements.txt

# CLI single-image inference demo (Task 1 deliverable)
python app.py --image test_images/sample1.jpg

# Start the API
python app.py --serve
# equivalent: uvicorn app:app --host 0.0.0.0 --port 8000
```

API will be available at: `http://localhost:8000`
Interactive docs (Swagger UI): `http://localhost:8000/docs`

---

## 2. API usage

### `GET /health`
Returns model load status.

```bash
curl http://localhost:8000/health
```

### `POST /predict`
Accepts a single JPEG/PNG image, returns detected denominations, confidence scores and bounding boxes.

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_images/sample1.jpg"
```

**Example response:**
```json
{
  "filename": "sample1.jpg",
  "detections": [
    {
      "class_name": "100_taka",
      "confidence": 0.9421,
      "bbox": { "x1": 34.2, "y1": 55.7, "x2": 410.9, "y2": 260.3 }
    }
  ],
  "count": 1
}
```

**Error handling** (examples of status codes returned):
| Case                                | Status |
|--------------------------------------|--------|
| No file / empty file                 | 400    |
| Wrong file type (not JPEG/PNG)        | 400    |
| File too large (>10MB)                | 413    |
| Model weights missing                 | 503    |
| Unexpected inference error            | 500    |
| Success                               | 200    |

---

## 3. Testing the API

Use `test_api.sh` (edit the list of images first) or Postman:

```bash
bash test_api.sh
```

For Postman: create a `POST` request to `http://localhost:8000/predict`,
set body type to `form-data`, key `file` (type: File), and attach an image.

> **To submit:** run this against at least 5 different test images, save the
> request/response screenshots, and write a short note on prediction accuracy
> per image (correct denomination? confidence reasonable? any false positives?).
> Placeholders for this are in the Google Doc — see bottom of this file.

---

## 4. Docker

### Build
```bash
docker build -t taka-detector:latest .
```

### Run
```bash
docker run -d -p 8000:8000 --name taka-api taka-detector:latest
```

### Verify it's running
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@test_images/sample1.jpg"
```

### Stop / remove
```bash
docker stop taka-api && docker rm taka-api
```

---

## 5. Cloud deployment (bonus, optional)

Any of these work with the image built above — pick one:

- **Render**: New → Web Service → connect this repo → Runtime: Docker → deploy.
- **Railway**: New Project → Deploy from GitHub repo → Railway auto-detects the Dockerfile.
- **AWS (ECS/Fargate or EC2)**: push image to ECR, then run as a Fargate service or on an EC2 instance with the same `docker run` command.
- **GCP Cloud Run**: `gcloud run deploy taka-detector --source .` (Cloud Run builds from the Dockerfile automatically).

After deploying, record the public URL and test it the same way as local:
```bash
curl -X POST https://<your-public-url>/predict -F "file=@test_images/sample1.jpg"
```

---

## Submission checklist

- [ ] `weights/best.pt` added (not committed if too large — see note below)
- [ ] 5+ test images added to `test_images/`
- [ ] Screenshots of Postman/curl requests & responses
- [ ] Brief accuracy discussion written up
- [ ] Docker build/run screenshots or logs
- [ ] (Bonus) Public URL + deployment screenshots

**Note on large weight files:** GitHub blocks files >100MB via normal git push.
If `best.pt` is large, use [Git LFS](https://git-lfs.com/):
```bash
git lfs install
git lfs track "*.pt"
git add .gitattributes weights/best.pt
```

---

## Links (fill in after you push/deploy)

- **GitHub repository:** `<add link here>`
- **Google Doc (screenshots, discussion, links):** `<add link here>`
- **Public API URL (bonus):** `<add link here>`
