document.addEventListener("DOMContentLoaded", () => {
  const userInput = document.getElementById("userInput");
  const sendBtn = document.getElementById("sendBtn");
  const chatContainer = document.getElementById("chatContainer");
  const welcomeScreen = document.getElementById("welcomeScreen");
  const fileUpload = document.getElementById("fileUpload");
  const previewContainer = document.getElementById("previewContainer");
  const chipName = document.getElementById("chipName");
  const chipIcon = document.getElementById("chipIcon");
  const removeFileBtn = document.getElementById("removeFileBtn");
  const newChatBtn = document.getElementById("newChatBtn");

  let activeFile = null;

  // Handle Textarea height scaling & send activation
  userInput.addEventListener("input", () => {
    userInput.style.height = "auto";
    userInput.style.height = userInput.scrollHeight + "px";
    toggleSendButton();
  });

  function toggleSendButton() {
    if (userInput.value.trim().length > 0 || activeFile !== null) {
      sendBtn.removeAttribute("disabled");
    } else {
      sendBtn.setAttribute("disabled", "true");
    }
  }

  // Handle File Interception
  fileUpload.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;

    activeFile = file;
    chipName.textContent = file.name;

    if (file.type.startsWith("image/")) {
      chipIcon.textContent = "🖼️";
    } else if (file.type === "application/pdf") {
      chipIcon.textContent = "📕";
    } else {
      chipIcon.textContent = "📄";
    }

    previewContainer.style.display = "block";
    toggleSendButton();
  });

  // Remove file attachment
  removeFileBtn.addEventListener("click", () => {
    clearAttachment();
  });

  function clearAttachment() {
    activeFile = null;
    fileUpload.value = "";
    previewContainer.style.display = "none";
    toggleSendButton();
  }

  window.populatePrompt = function (promptText) {
    userInput.value = promptText;
    userInput.style.height = "auto";
    userInput.style.height = userInput.scrollHeight + "px";
    toggleSendButton();
    userInput.focus();
  };

  // New Chat 
  newChatBtn.addEventListener("click", () => {
    chatContainer.innerHTML = "";
    chatContainer.appendChild(welcomeScreen);
    welcomeScreen.style.display = "flex";
    clearAttachment();
    userInput.value = "";
  });

  // Message routine
  function handleSendMessage() {
    const text = userInput.value.trim();
    if (!text && !activeFile) return;

    // Hide welcome matrix if active
    if (welcomeScreen) {
      welcomeScreen.style.display = "none";
    }

    // 1. Structuralize and Append User Payload
    appendMessage("user", text, activeFile);

    // Clear input state immediately
    userInput.value = "";
    userInput.style.height = "auto";
    const transitionFileCache = activeFile;
    clearAttachment();

      // 2. test ai
      // Will be removed and edited later
    setTimeout(() => {
      appendAIResponse(text, transitionFileCache);
    }, 800);
  }

  sendBtn.addEventListener("click", handleSendMessage);
  userInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  });

  function appendMessage(sender, text, file) {
    const messageRow = document.createElement("div");
    messageRow.classList.add("message-row", sender);

    const bubble = document.createElement("div");
    bubble.classList.add("message-bubble");

    // Render file object elements if embedded
    if (file) {
      const attachmentDiv = document.createElement("div");
      attachmentDiv.classList.add("message-attachment");

      if (file.type.startsWith("image/")) {
        const img = document.createElement("img");
        img.src = URL.createObjectURL(file);
        attachmentDiv.appendChild(img);
      } else {
        attachmentDiv.innerHTML = `<span>📄</span> <strong>${file.name}</strong>`;
      }
      bubble.appendChild(attachmentDiv);
    }

    if (text) {
      const textParagraph = document.createElement("p");
      textParagraph.textContent = text;
      bubble.appendChild(textParagraph);
    }

    messageRow.appendChild(bubble);
    chatContainer.appendChild(messageRow);
    chatContainer.scrollTop = chatContainer.scrollHeight;
  }

    // Test multi-modal analysis processing
    // Mock ai
  function appendAIResponse(userText, file) {
    const messageRow = document.createElement("div");
    messageRow.classList.add("message-row", "assistant");

    const bubble = document.createElement("div");
    bubble.classList.add("message-bubble");
    messageRow.appendChild(bubble);
    chatContainer.appendChild(messageRow);

    let systemTemplateResponse =
      "Processing........✌️🙃👍";

    if (file) {
      if (file.type.startsWith("image/")) {
        systemTemplateResponse = `Visual processing module executed successfully on variant: [${file.name}]. Initial computer-aided parsing indicates structural density variations. Correlate with architectural criteria and standard HU measurements. No high-risk pulmonary mass metrics computed instantly.`;
      } else if (
        file.type === "application/pdf" ||
        file.name.endsWith(".doc") ||
        file.name.endsWith(".docx")
      ) {
        systemTemplateResponse = `Document structural parsing successfully targeted context file [${file.name}]. Extracting essential metadata: Identified structural mentions of staging markers and tissue margins. Cross-referencing against standard histological Classifications.`;
      }
    } else if (
      userText.toLowerCase().includes("nodule") ||
      userText.toLowerCase().includes("ct")
    ) {
      systemTemplateResponse =
        "Solid or ground-glass nodule configurations exceeding 6mm recommend precise volumetric profiling. Track volume doubling time metrics closely over successive cycles.";
    }

    // Stream typing generation impact
    let index = 0;
    function streamTokens() {
      if (index < systemTemplateResponse.length) {
        bubble.textContent += systemTemplateResponse.charAt(index);
        index++;
        chatContainer.scrollTop = chatContainer.scrollHeight;
        setTimeout(streamTokens, 15);
      }
    }
    streamTokens();
  }
});
