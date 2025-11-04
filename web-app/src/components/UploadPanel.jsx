import React, { useState } from "react";
import "./css/UploadPanel.css";

const UploadPanel = ({ onUpload }) => {
  const [preview, setPreview] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      const url = URL.createObjectURL(file);
      setPreview(url);
      onUpload(url);
    }
  };

  return (
    <div className="upload-panel">
      <h3>Upload Dashboard</h3>
      <div className="upload-box">
        {!preview ? (
          <>
            <p>Drag & drop PNG/JPG/PDF</p>
            <label className="upload-button">
              Choose file
              <input type="file" accept="image/*,.pdf" onChange={handleFileChange} hidden />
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
