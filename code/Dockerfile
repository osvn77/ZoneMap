FROM python:3.14.0-slim
WORKDIR research
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY moving_zone moving_zone
COPY visit.yaml .
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python","-m","moving_zone"]
CMD ["--help"]
