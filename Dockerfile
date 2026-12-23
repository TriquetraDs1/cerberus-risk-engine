# Build targets from one image:
#   docker build --target pipeline           -t cerberus-pipeline .
#   docker build --target serving            -t cerberus-serving .
#   docker build --target serving-standalone -t cerberus-serving-standalone .   (also the default — last stage)
#
# `pipeline` reproduces every number in the README without setting up Python
# locally: data generation -> ring detection -> training -> decision layer ->
# adversarial hardening. `serving` runs the Day 7 /score API against model
# artifacts present in the mounted ./models and ./reports (run the pipeline
# target first, or mount pre-generated artifacts) — this is what docker-compose
# uses. `serving-standalone` is for a volume-less container host: it bundles the
# LLM extra and self-bootstraps the pipeline on first start. See DEPLOYMENT.md.

FROM python:3.11-slim AS base

WORKDIR /app

# libgomp1: the OpenMP runtime LightGBM links against — not present in -slim.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY tests/ tests/
RUN pip install --no-cache-dir -e .


FROM base AS pipeline

CMD ["sh", "-c", "python scripts/generate_data.py && python scripts/detect_rings.py && python scripts/train_baseline.py && python scripts/build_decision_layer.py && python scripts/run_adversarial_harness.py"]


FROM base AS serving

EXPOSE 8000
CMD ["uvicorn", "cerberus.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]


# `serving-standalone` — for a container host with NO mounted volumes (Render, Railway,
# Fly, a bare `docker run`). Adds the optional LLM extra and a self-bootstrapping
# entrypoint that runs the pipeline once if no model is baked in. See DEPLOYMENT.md.
#   docker build --target serving-standalone -t cerberus-serving-standalone .
FROM base AS serving-standalone

# This image is for public hosts. With no CERBERUS_*_KEYS set, it refuses to call a paid model.
ENV CERBERUS_PUBLIC=1
RUN pip install --no-cache-dir -e ".[llm]"
# What the assistant reads: the documentation, and the offline studies this image does not regenerate.
COPY README.md MODEL_CARD.md PROJECT_REPORT.md ./
COPY docs/*.md docs/
COPY reports/hardening_audit.json reports/gnn_ring_metrics.json reports/sequence_metrics.json \
     reports/real_data_point_risk.json reports/
COPY dashboard/public/data/queue.json dashboard/public/data/
# Bake the model artifacts at build time: training runs on the (larger) build machine,
# so the running container only loads a ~1 MB booster + calibrator and stays well under
# a 512 MB free-tier RAM limit. The harness trains the hardened model, which the API prefers.
# The two neural networks are trained offline with PyTorch and copied in as NumPy arrays.
# serve.sh then sees the artifacts already present and goes straight to uvicorn.
COPY models/*.npz models/
RUN python scripts/generate_data.py \
 && python scripts/detect_rings.py \
 && python scripts/train_baseline.py \
 && python scripts/build_decision_layer.py \
 && python scripts/run_adversarial_harness.py --min-recovery -1.0
EXPOSE 8000
CMD ["sh", "scripts/serve.sh"]
