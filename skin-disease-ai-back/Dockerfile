# 1. 기본 Python 이미지 사용
FROM python:3.10-slim

# 2. 작업 디렉토리 설정
WORKDIR /app

# 3. requirements.txt 복사 및 라이브러리 설치
COPY requirements.txt .
# --no-cache-dir 옵션은 컨테이너 크기를 줄여줍니다.
RUN pip install --no-cache-dir -r requirements.txt

# 4. 나머지 모든 파일 복사 (main.py, my_model.h5 등)
COPY . .

# 5. Cloud Run이 사용할 포트(기본 8080) 설정
ENV PORT 8080

# 6. 앱 시작 명령어 (Uvicorn으로 FastAPI 앱 실행)
# CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
# 주의: 모델 파일이 클 경우, Gunicorn과 worker를 사용하는 것이 더 안정적일 수 있습니다.
CMD ["gunicorn", "main:app", "--workers", "4", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8080"]