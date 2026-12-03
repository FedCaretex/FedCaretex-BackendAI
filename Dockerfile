FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PORT=8000
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Jalan sebagai user non-root (kompatibel dengan Hugging Face Spaces UID 1000 & Docker produksi)
RUN useradd --create-home --uid 1000 fedcaretex && chown -R fedcaretex:fedcaretex /app
USER fedcaretex

EXPOSE 8000 7860

# Bootstrap FL di atas 100k baris butuh waktu -> start-period panjang.
HEALTHCHECK --interval=15s --timeout=5s --start-period=240s --retries=5 \
  CMD python -c "import os,urllib.request,sys; p=os.getenv('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=4).status==200 else 1)"

# PENTING: --workers 1. Koordinator FL hidup di memori satu proses.
# Untuk Hugging Face Spaces, set env PORT=7860 (atau app_port: 7860 di README.md Space).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
