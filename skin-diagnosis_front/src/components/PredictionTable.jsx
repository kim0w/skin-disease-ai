import React from 'react';

function PredictionTable({ predictions }) {
  const formatConfidence = (confidence) => {
    return `${(confidence * 100).toFixed(2)}%`;
  };

  return (
    <table className="prediction-table">
      <thead>
        <tr>
          <th>순위</th>
          <th>질환명</th>
          <th>확률</th>
        </tr>
      </thead>
      <tbody>
        {predictions.map((pred, index) => (
          <tr key={index}>
            <td>{index + 1}</td>
            <td>{pred.disease}</td>
            <td>{formatConfidence(pred.confidence)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default PredictionTable;
