// Public settings only. Never put keys here: this file is sent to every visitor.
if (!["localhost", "127.0.0.1", ""].includes(location.hostname)) {
    window.API_BASE_URL = "https://diagnostic-odyssey-api.onrender.com";
}
