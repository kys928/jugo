import React, { useState } from "react";
import UploadPanel from "../components/UploadPanel";
import TabsSection from "../components/TabsSection";
import "./Homepage.css";
import logo from "../assets/jugo-logo.png"; 

const Homepage = () => {
  const [uploadedImage, setUploadedImage] = useState(null);

  return (
    <div className="homepage-wrapper">
      {/* === HEADER SECTION === */}
      <header className="header">
        <div className="header-top">
          <div className="header-left">
            <img src={logo} alt="Logo" className="logo" />
          </div>
          <div className="header-right">
            <h1>Compliance Dashboard</h1>
          </div>
        </div>

        <div className="rule-box">
          <p>
            <strong>IBCS Rule B — Standardized Titles</strong> ensures that every
            dashboard title clearly answers <strong>What</strong> the chart
            shows, <strong>When</strong> the data applies, and optionally{" "}
            <strong>Who/Where</strong> it refers to. Titles should be concise,
            left-aligned, and use neutral, business-oriented language.
          </p>
        </div>
      </header>

      {/* === MAIN PAGE BODY === */}
      <div className="homepage-container">
        <div className="left-section">
          <UploadPanel onUpload={setUploadedImage} />
        </div>
        <div className="right-section">
          <TabsSection uploadedImage={uploadedImage} />
        </div>
      </div>
    </div>
  );
};

export default Homepage;
