FROM python:3.10.9-slim
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY env/requirements.lock.txt env/requirements.lock.txt
RUN pip install "setuptools<70" && \
    pip install --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cpu -r env/requirements.lock.txt
COPY . .
ENV ISDP_THREADS=4
CMD ["bash", "run_all.sh"]
