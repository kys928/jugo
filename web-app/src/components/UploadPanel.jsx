import React, { useState, useRef } from "react";
import "./css/UploadPanel.css";

const UploadPanel = ({ onUpload }) => {
  const [preview, setPreview] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef(null);

  const handleFile = (file) => {
    if (file) {
      const url = URL.createObjectURL(file);
      setPreview(url);
      onUpload(url);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    handleFile(file);
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();

    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    const file = e.dataTransfer.files[0];
    handleFile(file);
  };

  return (
    <div className="upload-panel">
      <h3>Upload Dashboard</h3>

      <div
        className={`upload-box ${dragActive ? "drag-active" : ""}`}
        onDragEnter={handleDrag}
        onDragOver={handleDrag}
        onDragLeave={handleDrag}
        onDrop={handleDrop}
      >
        {!preview ? (
          <>
            <p>Drag & Drop PNG/JPG</p>
            <label className="upload-button">
              Choose file
              <input
                ref={inputRef}
                type="file"
                accept="image/*,.pdf"
                onChange={handleFileChange}
                hidden
              />
            </label>
          </>
        ) : (
          <img src={preview} alt="Uploaded preview" className="preview-image" />
        )}
      </div>
    </div>
  );
};

export default UploadPanel;
