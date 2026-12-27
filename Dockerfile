FROM python:3.12-slim
WORKDIR /app
COPY serve.py ./
COPY docs/model.json ./docs/model.json
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=3s --retries=3 \
  CMD ["python", "-ISB", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-ISBu", "serve.py", "--host", "0.0.0.0"]
