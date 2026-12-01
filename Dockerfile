# The agent, its tests and every deterministic benchmark in one image.
#   docker build -t tool-grounded-llm-operations-agent .
#   docker run --rm tool-grounded-llm-operations-agent                     # tests
#   docker run --rm -v "$PWD/repro_out:/src/repro_out" tool-grounded-llm-operations-agent \
#       bash -c "NO_DENSE=1 scripts/reproduce.sh"                          # regenerate and compare
# Dense retrieval adds torch (CPU) and two small embedding models:
#   docker build --build-arg EMBED=1 -t tool-grounded-llm-operations-agent:embed .
FROM python:3.12-slim
ARG EMBED=0
WORKDIR /src
COPY requirements.txt requirements-embed.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$EMBED" = "1" ]; then \
      pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
      && pip install --no-cache-dir -r requirements-embed.txt; \
    fi
COPY ontology_agent ontology_agent
COPY scripts scripts
COPY tests tests
COPY data/clinical_sample.jsonl.gz data/
COPY docs docs
ENV PYTHONPATH=/src
RUN useradd --system --uid 10001 app && chown -R app /src
USER 10001
CMD ["python", "-m", "pytest", "tests", "-q"]
