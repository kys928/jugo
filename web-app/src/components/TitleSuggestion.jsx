import React from "react";
import "./css/TitleSuggestion.css"; 

const TitleSuggestion = ({ uploadedImage }) => {
  return (
    <div className="title-suggestion">
      {uploadedImage ? (
        <p>Processing your uploaded image for title suggestions...</p>
      ) : (
        <p>Upload an image to get started.</p>
      )}
    </div>
  );
};

export default TitleSuggestion;
