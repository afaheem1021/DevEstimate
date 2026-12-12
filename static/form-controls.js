// Both the estimate and the actual-time field accept fractional minutes.
// Native min="0" rejects negatives. The app also requires a nonzero value.
for (const input of document.querySelectorAll('.unit-input input[type="number"][min="0"]')) {
  const validateMinutes = () => {
    input.setCustomValidity(input.valueAsNumber === 0 ? "Enter a time greater than zero." : "");
  };
  input.addEventListener("input", validateMinutes);
  window.addEventListener("pageshow", validateMinutes);
  validateMinutes();
}

// Task checks and optional OpenAI comparisons both wait for a server response.
// A live region next to each form announces the pending label to screen readers.
for (const form of document.querySelectorAll("form[data-pending-label]")) {
  const button = form.querySelector('button[type="submit"]');
  const label = button.querySelector("[data-submit-label]") || button;
  const idleText = label.textContent;
  const status = document.createElement("span");
  status.className = "visually-hidden";
  status.setAttribute("role", "status");
  form.after(status);

  form.addEventListener("submit", (event) => {
    if (button.disabled) {
      event.preventDefault();
      return;
    }
    if (event.defaultPrevented) return;
    // A valid submit still performs its normal POST. Disable the button while it is underway.
    button.disabled = true;
    form.setAttribute("aria-busy", "true");
    label.textContent = form.dataset.pendingLabel;
    status.textContent = form.dataset.pendingLabel;
  });

  // Back can restore a disabled button and its pending label from the browser cache.
  window.addEventListener("pageshow", () => {
    button.disabled = false;
    form.removeAttribute("aria-busy");
    label.textContent = idleText;
    status.textContent = "";
  });
}
