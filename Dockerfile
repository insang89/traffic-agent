FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY step3_dashboard.py safety_manual.md ./

EXPOSE 8501

CMD ["streamlit", "run", "step3_dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
