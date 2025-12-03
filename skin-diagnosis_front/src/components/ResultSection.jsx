import React from 'react';
import PredictionTable from './PredictionTable';
import GptExplanation from './GptExplanation';

function ResultSection({ predictions, gptText, onRetry }) {
  return (
    <div className="result-section">
      <div className="status-message">
        ✓ 서버 응답 성공!
      </div>

      <div className="section-title">
        ✨ AI 예측 Top 3 결과
      </div>

      <PredictionTable predictions={predictions} />

      <GptExplanation text={gptText} />

      <button className="retry-btn" onClick={onRetry}>
        새로운 진단 시작
      </button>
    </div>
  );
}

export default ResultSection;
