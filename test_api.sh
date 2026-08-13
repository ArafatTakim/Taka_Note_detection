#!/usr/bin/env bash
# Simple smoke test: sends each image in test_images/ to the running API
# Usage: bash test_api.sh [base_url]

BASE_URL="${1:-http://localhost:8000}"
IMG_DIR="test_images"

echo "== Health check =="
curl -s "${BASE_URL}/health" | python3 -m json.tool
echo

if [ ! -d "$IMG_DIR" ] || [ -z "$(ls -A "$IMG_DIR" 2>/dev/null)" ]; then
  echo "No images found in ${IMG_DIR}/. Add at least 5 test images there."
  exit 1
fi

for img in "$IMG_DIR"/*; do
  echo "== Testing: $img =="
  curl -s -X POST "${BASE_URL}/predict" -F "file=@${img}" | python3 -m json.tool
  echo
done
