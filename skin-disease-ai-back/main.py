import os
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO
from openai import OpenAI

CLASS_NAMES = [
    "건선", "아토피", "여드름", "주사", "지루",
    "정상", "표피낭종", "비립종", "사마귀", "피지샘증식증"
]

# --- 1. 모델 로드 및 초기화 ---
app = FastAPI()

# 학습된 AI 모델 로드 (파일: skin_disease_densenet.keras)
try:
    MODEL_PATH = "skin_disease_densenet.keras"
    MODEL = tf.keras.models.load_model(MODEL_PATH)
    print("AI Model loaded successfully.")
except Exception as e:
    print(f"모델 로드 오류: {e}. 모델을 찾거나 로드할 수 없습니다.")
    MODEL = None

# OpenAI 클라이언트 초기화 (API 키는 환경 변수에서 로드)
client = OpenAI(api_key=os.environ.get("GPT_API_KEY"))


# --- 2. 유틸리티 함수 ---
def load_image_from_bytes(contents, target_size=(256, 256)):
    """
    바이트 형태의 이미지 데이터를 읽고 모델 입력에 맞게 전처리합니다.
    """
    try:
        image = Image.open(BytesIO(contents)).convert('RGB')
        # ⚠️ 모델 학습 시 사용한 크기인 (256, 256)으로 조정
        image = image.resize(target_size)
        input_array = tf.keras.utils.img_to_array(image)
        input_array = tf.expand_dims(input_array, 0) / 255.0  # 배치 차원 추가 및 정규화
        return input_array
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image processing error: {e}")


# --- 3. CORS 설정 ---
# ⚠️ 실제 프론트엔드 URL로 바꿔주세요. 현재는 모든 접근 허용 (테스트용)
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 4. API 엔드포인트 정의 ---
@app.get("/")
def read_root():
    """서버 상태 확인용 기본 엔드포인트"""
    return {"message": "AI Prediction Server is running! Ready for /predict endpoint."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    이미지 파일을 받아 AI 모델 예측 및 GPT 응답을 반환합니다.
    """
    if not MODEL:
        raise HTTPException(status_code=500, detail="AI model not loaded. Check server logs.")

    file_info = {"filename": file.filename, "content_type": file.content_type}

    # 1. 파일 메모리에 로드 및 전처리
    contents = await file.read()
    image_tensor = load_image_from_bytes(contents)

    # 2. 모델 예측
    prediction = MODEL.predict(image_tensor)[0]  # 배치 차원 제거

    # 3. Top 3 결과 추출 (확률이 높은 순서)
    # np.argsort로 인덱스 정렬 후, 뒤집어서 Top 3 인덱스만 추출
    top_3_indices = np.argsort(prediction)[-3:][::-1]

    top_3_results = []
    diagnosis_prompt_list = []

    for i in top_3_indices:
        class_name = CLASS_NAMES[i]
        probability = float(prediction[i]) * 100  # 확률을 %로 변환

        top_3_results.append({
            "name": class_name,
            "probability": f"{probability:.2f}%"
        })
        # GPT 프롬프트를 위한 정보 조합
        diagnosis_prompt_list.append(f"{class_name} (확률: {probability:.2f}%)")

    # 4. GPT API 호출을 위한 프롬프트 구성 (요구사항 반영)
    diagnosis_list_str = ", ".join(diagnosis_prompt_list)

    prompt = (
        f"AI 모델이 예측한 피부 질환 Top 3 결과는 다음과 같습니다: {diagnosis_list_str}. "
        "사용자에게 이 예측 결과를 바탕으로 가장 가능성이 높은 질환에 대해 다음 정보를 자세히 제공해주세요: "
        "1. 해당 질환의 원인, 2. 악화시키는 요인, 3. 관리/예방 팁. "
        "전체 응답은 친절하고 전문적인 말투로 작성하며, 모든 정보를 포함하여 500자 이내로 간결하게 정리해주세요."
    )

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # 또는 "gpt-4" 사용 가능
            messages=[
                {"role": "system", "content": "당신은 AI 모델의 진단 결과를 바탕으로 사용자에게 전문적인 피부 건강 정보를 제공하는 전문가입니다."},
                {"role": "user", "content": prompt}
            ]
        )
        gpt_response = response.choices[0].message.content
    except Exception as e:
        gpt_response = f"GPT API 호출에 실패했습니다: {e}"

    # 5. 최종 응답 반환
    return JSONResponse(
        content={
            "diagnosis": "Top 3 진단 및 GPT 설명 완료",
            "top_3_prediction": top_3_results,
            "file_info": file_info,
            "gpt_response": gpt_response
        }
    )


# 로컬 테스트용
if __name__ == "__main__":
    import uvicorn

    # 로컬에서 실행할 때만 uvicorn 사용
    uvicorn.run(app, host="0.0.0.0", port=8000)