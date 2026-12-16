// Standalone frontend configuration.
// Uses local backend when opened on localhost/127.0.0.1, and the deployed Vercel backend otherwise.
// Can also be overridden at runtime with ?api=https://... or via the UI Backend URL input.
(function () {
  const isLocal =
    window.location.hostname === "127.0.0.1" ||
    window.location.hostname === "localhost" ||
    window.location.protocol === "file:";

  window.APP_CONFIG = {
    API_BASE_URL: isLocal
      ? "http://127.0.0.1:8000"
      : "https://face-eye-emotion-backend.vercel.app",
  };
})();
