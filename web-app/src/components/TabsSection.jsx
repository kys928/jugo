import React, { useState } from "react";
import TitleSuggestion from "./TitleSuggestion";
import ChatBot from "./ChatBot";
import "./css/TabsSection.css"; 

const TabsSection = ({ uploadedImage }) => {
  const [activeTab, setActiveTab] = useState("title");

  return (
    <div className="tabs-section">
      <div className="tabs-header">
        <button
          className={activeTab === "title" ? "active" : ""}
          onClick={() => setActiveTab("title")}
        >
          Title Suggestion
        </button>
        <button
          className={activeTab === "chat" ? "active" : ""}
          onClick={() => setActiveTab("chat")}
        >
          Chat Bot
        </button>
      </div>

      <div className="tabs-content">
        {activeTab === "title" ? (
          <TitleSuggestion uploadedImage={uploadedImage} />
        ) : (
          <ChatBot />
        )}
      </div>
    </div>
  );
};

export default TabsSection;
