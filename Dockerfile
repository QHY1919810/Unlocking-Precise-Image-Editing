# Reference Linux/amd64 recipe. Supply weights as a read-only mount at runtime.
FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /piece
COPY inference/runtime/requirements.txt inference/runtime/
RUN python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.0 torchvision==0.22.0 \
    && python -m pip install -r inference/runtime/requirements.txt \
    && python -m pip check
COPY inference/setup_assets.py inference/
COPY inference/runtime/ inference/runtime/
RUN python inference/setup_assets.py --backend
COPY inference/ inference/
COPY docs/assets/ docs/assets/
COPY analysis/ analysis/
COPY piece.py verify.py SHA256SUMS LICENSE ./
RUN python verify.py && python inference/run.py check
CMD ["python", "inference/doctor.py", "--case", "hangar"]
