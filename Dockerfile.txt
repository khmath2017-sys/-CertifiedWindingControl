FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY nonlinear_lyapunov/ ./nonlinear_lyapunov/
COPY tests/ ./tests/
COPY artifacts/ ./artifacts/

RUN pytest --cov=nonlinear_lyapunov.verifier --cov-report=term-missing
CMD ["python", "-m", "nonlinear_lyapunov.verify_certificate", "artifacts/reference_certificate.json"]
