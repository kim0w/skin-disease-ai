import React from 'react';

function GptExplanation({ text }) {
  return (
    <div className="gpt-section">
      <div className="section-title">
        💬 GPT 상세 설명
      </div>
      <div className="gpt-explanation">
        {text}
      </div>
    </div>
  );
}

export default GptExplanation;
