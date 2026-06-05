const textarea = document.querySelector("#job_description");
const wordCount = document.querySelector("#wordCount");
const resumeInput = document.querySelector("#resume");
const fileHint = document.querySelector("#fileHint");

if (textarea && wordCount) {
  textarea.addEventListener("input", () => {
    const words = textarea.value.trim().split(/\s+/).filter(Boolean).length;
    wordCount.textContent = `${words} ${words === 1 ? "word" : "words"}`;
  });
}

if (resumeInput && fileHint) {
  resumeInput.addEventListener("change", () => {
    const file = resumeInput.files[0];
    fileHint.textContent = file ? `${file.name} selected` : "Supported formats: PDF and DOCX.";
  });
}
