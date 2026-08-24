// static/js/theme.js
// Dark/light theme toggle. The initial theme is applied by an
// inline snippet in base.html's <head> (before first paint, to
// avoid a flash of the wrong theme); this file only wires up the
// toggle button for subsequent changes.
(function () {
    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("ids-theme", theme);
        const icon = document.getElementById("theme-toggle-icon");
        if (icon) {
            icon.className = theme === "light" ? "bi bi-moon-stars" : "bi bi-sun";
        }
    }

    document.addEventListener("DOMContentLoaded", function () {
        const btn = document.getElementById("theme-toggle-btn");
        const current = document.documentElement.getAttribute("data-theme") || "dark";
        const icon = document.getElementById("theme-toggle-icon");
        if (icon) {
            icon.className = current === "light" ? "bi bi-moon-stars" : "bi bi-sun";
        }

        if (btn) {
            btn.addEventListener("click", function () {
                const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
                applyTheme(next);
            });
        }
    });
})();
