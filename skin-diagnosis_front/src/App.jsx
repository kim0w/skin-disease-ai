import React, { useState } from 'react';
import Header from './components/Header';
import UploadSection from './components/UploadSection';
import LoadingBar from './components/LoadingBar';
import ResultSection from './components/ResultSection';
import { predictAPI } from './services/api';
import './App.css';

function App() {
  // 상태
  const [selectedFile, setSelectedFile] = useState(null);
  const [fileName, setFileName] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [predictions, setPredictions] = useState(null);
  const [gptText, setGptText] = useState('');
  const [currentView, setCurrentView] = useState('upload');

  // 파일 선택 핸들러
  const handleFileSelect = (file) => {
    setSelectedFile(file);
    setFileName(file.name);
  };

  // 진단 요청 핸들러
  const handleSubmit = async () => {
    setCurrentView('loading');
    setIsLoading(true);

    // 진행률 애니메이션
    animateProgress();

    try {
      const data = await predictAPI(selectedFile);

      // API 응답 구조 확인을 위한 로그
      console.log('API Response:', data);

      // 안전하게 데이터 처리
      if (data && data.predictions && Array.isArray(data.predictions)) {
        setPredictions(data.predictions.slice(0, 3)); // Top 3만
        setGptText(data.gpt_explanation || '설명이 없습니다.');
        setCurrentView('result');
      } else {
        throw new Error('응답 데이터 형식이 올바르지 않습니다.');
      }
    } catch (error) {
      console.error('Error:', error);
      alert('오류가 발생했습니다: ' + error.message);
      setCurrentView('upload');
      setProgress(0);
    } finally {
      setIsLoading(false);
    }
  };

  // 진행률 애니메이션
  const animateProgress = () => {
    let p = 0;
    const interval = setInterval(() => {
      p += 5;
      setProgress(p);
      if (p >= 100) clearInterval(interval);
    }, 100);
  };

  // 재시작 핸들러
  const handleRetry = () => {
    setSelectedFile(null);
    setFileName('');
    setPredictions(null);
    setGptText('');
    setProgress(0);
    setCurrentView('upload');
  };

  return (
    <div className="App">
      <Header />

      {currentView === 'upload' && (
        <UploadSection
          onFileSelect={handleFileSelect}
          onSubmit={handleSubmit}
          fileName={fileName}
          disabled={!selectedFile}
        />
      )}

      {currentView === 'loading' && (
        <LoadingBar progress={progress} />
      )}

      {currentView === 'result' && (
        <ResultSection
          predictions={predictions}
          gptText={gptText}
          onRetry={handleRetry}
        />
      )}
    </div>
  );
}

export default App;
