FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Jalan sebagai user non-root
RUN useradd --create-home --uid 10001 fedcaretex && chown -R fedcaretex /app
USER fedcaretex

EXPOSE 8000

# Bootstrap FL di atas 100k baris butuh waktu -> start-period panjang.
HEALTHCHECK --interval=15s --timeout=5s --start-period=240s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4).status==200 else 1)"

# PENTING: --workers 1. Koordinator FL (ronde, registry klien, update tertunda) hidup
# di memori satu proses; beberapa worker = beberapa koordinator yang tidak sinkron.
# Produksi: set APP_ENV=prod dan ADMIN_TOKEN (>= 16 karakter) lewat environment.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
