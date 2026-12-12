// Enhance the new-task form. The numeric field remains the source of the
// submitted estimate whether it was typed, selected or restored by the browser.
const form = document.querySelector("#new-task");
const estimate = form.elements.estimate;
const presets = form.querySelector(".presets");
const submit = form.querySelector('[type="submit"]');

// Keep the visual selection and the state announced by screen readers in sync.
function syncPresets() {
  for (const button of presets.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(estimate.valueAsNumber === Number(button.dataset.minutes)));
  }
}

// The numeric input also works without this script. Reveal its shortcuts once they can be used.
presets.hidden = false;

presets.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-minutes]");
  if (!button) return;
  estimate.value = button.dataset.minutes;
  // Assigning a value in JavaScript skips the input event. Trigger the same validation as typing.
  estimate.dispatchEvent(new Event("input", { bubbles: true }));
});
estimate.addEventListener("input", syncPresets);
// Ctrl/Command + Enter follows the same validation and pending state as a click.
// Leave Enter alone during text composition and ignore auto-repeated submissions.
form.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && !event.isComposing) {
    event.preventDefault();
    if (!event.repeat && !submit.disabled) form.requestSubmit(submit);
  }
});
window.addEventListener("pageshow", syncPresets);
