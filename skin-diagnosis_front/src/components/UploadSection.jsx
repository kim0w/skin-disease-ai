import React from 'react';

function UploadSection({ onFileSelect, onSubmit, fileName, disabled }) {
  const handleChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      onFileSelect(file);
    }
  };

  return (
    <div className="upload-section">
      <div className="file-input-wrapper">
        <label htmlFor="fileInput" className={fileName ? 'has-file' : ''}>
          <div className="icon">📁</div>
          <div className="text">이미지를 선택하세요</div>
          {fileName && <div className="file-name">{fileName}</div>}
        </label>
        <input
          type="file"
          id="fileInput"
          accept="image/jpeg,image/png"
          onChange={handleChange}
        />
      </div>
      <button
        className="submit-btn"
        onClick={onSubmit}
        disabled={disabled}
      >
        진단 요청
      </button>
    </div>
  );
}

export default UploadSection;
