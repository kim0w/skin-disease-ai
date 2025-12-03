const API_BASE_URL = "https://ai-final-service-84512324800.asia-northeast3.run.app";
const API_PREDICT_URL = `${API_BASE_URL}/predict`;

export const predictAPI = async (file) => {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await fetch(API_PREDICT_URL, {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      throw new Error('API 호출 실패');
    }

    const data = await response.json();

    // 백엔드 응답을 프론트엔드 형식으로 변환
    const transformedData = {
      predictions: data.top_3_prediction?.map(item => ({
        disease: item.name,
        confidence: parseFloat(item.probability) / 100  // "41.21%" -> 0.4121
      })) || [],
      gpt_explanation: data.gpt_response || ''
    };

    return transformedData;
  } catch (error) {
    console.error('API Error:', error);
    throw error;
  }
};
