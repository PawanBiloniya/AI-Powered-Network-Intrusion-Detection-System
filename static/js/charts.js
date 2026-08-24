// static/js/charts.js
// Shared Chart.js builders + the fixed attack-class color map,
// kept in sync with the CSS custom properties in style.css
// (--class-normal, --class-dos, ...) so a given attack class is
// always the same color everywhere in the app: cards, charts,
// badges, and table rows.

const ATTACK_CLASS_COLORS = {
    "Normal": "#34D399",
    "DoS": "#FB7185",
    "DDoS": "#F43F5E",
    "Brute Force": "#FB923C",
    "Port Scan": "#FBBF24",
    "Botnet": "#A78BFA",
    "Web Attack": "#F472B6",
    "Unauthorized Access": "#22D3EE",
};

function classColor(label) {
    return ATTACK_CLASS_COLORS[label] || "#8B96AB";
}

function isLightTheme() {
    return document.documentElement.getAttribute("data-theme") === "light";
}

function chartTextColor() {
    return isLightTheme() ? "#5B6779" : "#8B96AB";
}

function chartGridColor() {
    return isLightTheme() ? "#E1E6EF" : "#232C3F";
}

Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size = 11;

function buildPieChart(canvasId, labelToValue) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;
    const labels = Object.keys(labelToValue);
    const data = Object.values(labelToValue);
    return new Chart(ctx, {
        type: "doughnut",
        data: {
            labels,
            datasets: [{
                data,
                backgroundColor: labels.map(classColor),
                borderColor: isLightTheme() ? "#FFFFFF" : "#121826",
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "62%",
            plugins: {
                legend: { position: "right", labels: { color: chartTextColor(), boxWidth: 10, padding: 10 } },
            },
        },
    });
}

function buildBarChart(canvasId, labels, data, options) {
    options = options || {};
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;
    return new Chart(ctx, {
        type: "bar",
        data: {
            labels,
            datasets: [{
                label: options.label || "Value",
                data,
                backgroundColor: options.colors || labels.map((l) => classColor(l)),
                borderRadius: 4,
                maxBarThickness: 42,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { ticks: { color: chartTextColor() }, grid: { display: false } },
                y: { ticks: { color: chartTextColor() }, grid: { color: chartGridColor() }, beginAtZero: true },
            },
        },
    });
}

function buildGroupedBarChart(canvasId, labels, datasets) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;
    const palette = ["#22D3EE", "#A78BFA", "#FB923C", "#34D399", "#FB7185"];
    return new Chart(ctx, {
        type: "bar",
        data: {
            labels,
            datasets: datasets.map((ds, i) => ({
                label: ds.label,
                data: ds.data,
                backgroundColor: palette[i % palette.length],
                borderRadius: 4,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: chartTextColor() } } },
            scales: {
                x: { ticks: { color: chartTextColor() }, grid: { display: false } },
                y: { ticks: { color: chartTextColor() }, grid: { color: chartGridColor() }, beginAtZero: true },
            },
        },
    });
}

function buildLineChart(canvasId, labels, datasets) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;
    const palette = ["#22D3EE", "#A78BFA", "#FB923C"];
    return new Chart(ctx, {
        type: "line",
        data: {
            labels,
            datasets: datasets.map((ds, i) => ({
                label: ds.label,
                data: ds.data,
                borderColor: palette[i % palette.length],
                backgroundColor: palette[i % palette.length] + "22",
                tension: 0.35,
                fill: true,
                pointRadius: 2,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: chartTextColor() } } },
            scales: {
                x: { ticks: { color: chartTextColor() }, grid: { display: false } },
                y: { ticks: { color: chartTextColor() }, grid: { color: chartGridColor() }, min: 0, max: 1 },
            },
        },
    });
}

/**
 * Renders a confusion matrix as a color-intensity HTML grid (not a
 * canvas chart -- easier to make crisply readable at small sizes
 * and to keep accessible/selectable text).
 */
function renderConfusionMatrix(containerId, matrix, labels) {
    const container = document.getElementById(containerId);
    if (!container || !matrix) return;

    const max = Math.max(...matrix.flat());
    const n = labels.length;
    container.innerHTML = "";
    container.className = "cm-grid";
    container.style.gridTemplateColumns = `70px repeat(${n}, 1fr)`;

    container.appendChild(document.createElement("div"));
    labels.forEach((l) => {
        const cell = document.createElement("div");
        cell.className = "cm-label";
        cell.textContent = l.length > 6 ? l.slice(0, 5) + "…" : l;
        cell.title = l;
        container.appendChild(cell);
    });

    matrix.forEach((row, i) => {
        const rowLabel = document.createElement("div");
        rowLabel.className = "cm-label";
        rowLabel.style.justifyContent = "flex-end";
        rowLabel.style.paddingRight = "6px";
        rowLabel.textContent = labels[i].length > 8 ? labels[i].slice(0, 7) + "…" : labels[i];
        rowLabel.title = labels[i];
        container.appendChild(rowLabel);

        row.forEach((value) => {
            const cell = document.createElement("div");
            cell.className = "cm-cell";
            const intensity = max > 0 ? value / max : 0;
            cell.style.background = `rgba(34, 211, 238, ${0.08 + intensity * 0.85})`;
            cell.style.color = intensity > 0.55 ? "#05131A" : "var(--text)";
            cell.textContent = value;
            container.appendChild(cell);
        });
    });
}
