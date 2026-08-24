// static/js/sidebar.js
// Mobile sidebar (offcanvas-style) open/close behavior.
document.addEventListener("DOMContentLoaded", function () {
    const sidebar = document.getElementById("app-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    const openBtn = document.getElementById("sidebar-toggle-btn");

    function closeSidebar() {
        sidebar && sidebar.classList.remove("open");
        backdrop && backdrop.classList.remove("show");
    }

    function openSidebar() {
        sidebar && sidebar.classList.add("open");
        backdrop && backdrop.classList.add("show");
    }

    if (openBtn) {
        openBtn.addEventListener("click", function () {
            if (sidebar && sidebar.classList.contains("open")) {
                closeSidebar();
            } else {
                openSidebar();
            }
        });
    }
    if (backdrop) {
        backdrop.addEventListener("click", closeSidebar);
    }
});
