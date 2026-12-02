function togglePassword(inputId, button) {
    const passwordInput = document.getElementById(inputId);

    if (!passwordInput) return;

    if (passwordInput.type === "password") {
        passwordInput.type = "text";
        button.setAttribute("aria-label", "Hide password");
        button.textContent = "👁";
    } else {
        passwordInput.type = "password";
        button.setAttribute("aria-label", "Show password");
        button.textContent = "👁";
    }
}
