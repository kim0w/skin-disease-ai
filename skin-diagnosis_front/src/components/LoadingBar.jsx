import React from 'react';

function LoadingBar({ progress }) {
  return (
    <div className="loading-section">
      <div className="progress-bar-container">
        <div
          className="progress-bar"
          style={{ width: `${progress}%` }}
        />
      </div>
      <div className="loading-text">
        AI가 이미지를 분석하고 있습니다...
      </div>
      <div className="progress-text">{progress}%</div>
    </div>
  );
}

export default LoadingBar;
