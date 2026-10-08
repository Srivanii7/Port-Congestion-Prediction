let forecastChart;

document.addEventListener("DOMContentLoaded", () => {

    const canvas = document.getElementById("forecastChart");

    if (!canvas) {
        console.error("Chart canvas not found");
        return;
    }

    const ctx = canvas.getContext("2d");

    // =========================
    // INIT CHART
    // =========================
    forecastChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: [],
            datasets: [{
                label: "Predicted Ships",
                data: [],
                borderColor: "#2563eb",
                backgroundColor: "rgba(37,99,235,0.15)",
                borderWidth: 3,
                tension: 0.4,
                fill: true,
                pointRadius: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true }
            },
            scales: {
                y: { title: { display: true, text: "Ships" } },
                x: { title: { display: true, text: "Time" } }
            }
        }
    });

    // =========================
    // EVENTS
    // =========================
    document.getElementById("runForecast").addEventListener("click", runForecast);
    document.getElementById("downloadCsv").addEventListener("click", downloadCSV);
    document.getElementById("downloadChart").addEventListener("click", downloadChart);
    document.getElementById("generateReport").addEventListener("click", generateReport);
});


// =========================
// RUN FORECAST
// =========================
async function runForecast() {

    const scenario = document.getElementById("scenario").value;
    const horizon = parseInt(document.getElementById("horizon").value);

    try {

        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scenario, horizon })
        });

        if (!response.ok) throw new Error("API Error");

        const data = await response.json();

        updateDashboard(data);

    } catch (error) {
        console.error(error);
        alert("Unable to connect to Flask API");
    }
}


// =========================
// UPDATE DASHBOARD
// =========================
function updateDashboard(data) {

    if (!data) return;

    // KPIs
    setText("currentCongestion", data.current_congestion + " Ships");
    setText("riskLevel", data.risk_level);
    setText("alertCount", data.alerts);
    setText("totalAlerts", data.alerts);
    setText("trendValue", data.trend);

    setText("avgPrediction", data.average_prediction);
    setText("maxPrediction", data.max_prediction);
    setText("minPrediction", data.min_prediction);
    setText("stdPrediction", data.std_prediction);

    // =========================
    // CHART UPDATE
    // =========================
    if (forecastChart) {

        forecastChart.data.labels = (data.chart_labels || []).map(l =>
            l ? l.substring(5, 16) : ""
        );

        forecastChart.data.datasets[0].data = data.chart_values || [];

        forecastChart.update();
    }

    // =========================
    // DAILY BREAKDOWN (NEW)
    // =========================
    renderDailyBreakdown(data);
}


// =========================
// DAILY BREAKDOWN RENDER
// =========================
function renderDailyBreakdown(data) {

    const container = document.getElementById("dailyBreakdown");

    if (!container || !data.daily_breakdown) return;

    let html = "";

    data.daily_breakdown.forEach(day => {

        html += `
        <div style="
            padding:12px;
            margin:10px 0;
            border-radius:10px;
            background:#f8fafc;
            border:1px solid #e5e7eb;
        ">
            <strong>${day.day}</strong><br/>
            Avg: ${day.avg} | Min: ${day.min} | Max: ${day.max}
        </div>
        `;
    });

    container.innerHTML = html;
}


// =========================
// SAFE TEXT HELPER
// =========================
function setText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
}


// =========================
// CSV EXPORT (FULL)
// =========================
function downloadCSV() {

    const scenario = document.getElementById("scenario").value;
    const horizon = document.getElementById("horizon").value;

    fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario, horizon })
    })
    .then(res => res.json())
    .then(data => {

        let csv = "PORT TRAFFIC FORECAST DATA\n\n";
        csv += `Scenario,${scenario}\n`;
        csv += `Horizon,${horizon}\n\n`;

        csv += "Timestamp,Predicted Ships,Risk Level\n";

        for (let i = 0; i < data.chart_labels.length; i++) {
            csv += `${data.chart_labels[i]},${data.chart_values[i]},${data.risk_level}\n`;
        }

        // DAILY BREAKDOWN (IMPORTANT ADDITION)
        csv += "\nDAILY BREAKDOWN\n";
        csv += "Day,Avg,Min,Max\n";

        if (data.daily_breakdown) {
            data.daily_breakdown.forEach(d => {
                csv += `${d.day},${d.avg},${d.min},${d.max}\n`;
            });
        }

        csv += "\nSUMMARY\n";
        csv += `Average,${data.average_prediction}\n`;
        csv += `Max,${data.max_prediction}\n`;
        csv += `Min,${data.min_prediction}\n`;
        csv += `Std Dev,${data.std_prediction}\n`;

        const blob = new Blob([csv], { type: "text/csv" });
        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");
        link.href = url;
        link.download = `Port_Forecast_${scenario}_${horizon}days.csv`;

        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);

        URL.revokeObjectURL(url);
    })
    .catch(err => {
        console.error(err);
        alert("CSV export failed");
    });
}


// =========================
// CHART DOWNLOAD
// =========================
function downloadChart() {

    if (!forecastChart) return;

    const img = forecastChart.toBase64Image("image/png", 1);

    const link = document.createElement("a");
    link.href = img;
    link.download = "forecast_chart.png";

    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}


// =========================
// REPORT GENERATION
// =========================
function generateReport() {

    const scenario = document.getElementById("scenario").value;
    const horizon = document.getElementById("horizon").value;

    const report = `
====================================================
        PORT TRAFFIC FORECAST REPORT
====================================================

Scenario: ${scenario}
Horizon: ${horizon} days

----------------------------------------------------
CURRENT STATUS
----------------------------------------------------
Current Congestion: ${getText("currentCongestion")}
Risk Level: ${getText("riskLevel")}
Alerts: ${getText("alertCount")}
Trend: ${getText("trendValue")}

----------------------------------------------------
STATISTICS
----------------------------------------------------
Average: ${getText("avgPrediction")}
Max: ${getText("maxPrediction")}
Min: ${getText("minPrediction")}
Std Dev: ${getText("stdPrediction")}

====================================================
Generated: ${new Date().toLocaleString()}
====================================================
`;

    const blob = new Blob([report], { type: "text/plain" });
    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");
    link.href = url;
    link.download = `Port_Report_${scenario}_${horizon}days.txt`;

    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    URL.revokeObjectURL(url);
}


// =========================
// SAFE GET TEXT
// =========================
function getText(id) {
    const el = document.getElementById(id);
    return el ? el.textContent : "";
}