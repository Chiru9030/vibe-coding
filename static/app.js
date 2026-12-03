(() => {
  const apiKeyInput = document.getElementById("apiKeyInput");
  const authBtn = document.getElementById("authBtn");
  const authStatus = document.getElementById("authStatus");
  const quoteBtn = document.getElementById("quoteBtn");
  const refreshQuotesBtn = document.getElementById("refreshQuotesBtn");
  const canvas = document.getElementById("calibrationCanvas");
  const ctx = canvas.getContext("2d");

  function setStatus(msg, cls) {
    authStatus.textContent = msg;
    authStatus.className = "status-text " + (cls || "");
  }

  async function apiFetch(url, options) {
    const res = await fetch(url, { credentials: "same-origin", ...options });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  function drawCalibrationCanvas(metrics, tiers) {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0a0f17";
    ctx.fillRect(0, 0, w, h);

    const pad = 34;
    const leftW = w * 0.54;
    const plotH = h - pad * 2;
    const pts = metrics.oof_sample || [];
    const maxVal = Math.max(1500, ...pts.map((p) => Math.max(p.actual, p.predicted)));

    ctx.strokeStyle = "#334155";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad, h - pad);
    ctx.lineTo(leftW, pad);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#38bdf8";
    pts.forEach((p) => {
      const x = pad + (p.actual / maxVal) * (leftW - pad);
      const y = h - pad - (p.predicted / maxVal) * plotH;
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = "#e6edf3";
    ctx.font = "12px sans-serif";
    ctx.fillText(`OOF Actual vs Predicted (CV RMSLE=${metrics.cv_rmsle})`, pad, 18);

    const barX = leftW + 26;
    ctx.fillText("Avg Annual Premium by Tier", barX, 18);
    (tiers || []).forEach((t, idx) => {
      const y = 60 + idx * 72;
      const bw = Math.min(1.0, t.avg_premium / 1500.0) * (w - barX - 85);
      ctx.fillStyle = "#8f9fb5";
      ctx.font = "11px sans-serif";
      ctx.fillText(`${t.policy_type} (n=${t.count})`, barX, y);
      ctx.fillStyle = "#10b981";
      ctx.fillRect(barX, y + 8, Math.max(12, bw), 18);
      ctx.fillStyle = "#e6edf3";
      ctx.fillText(`$${t.avg_premium}`, barX + Math.max(12, bw) + 8, y + 21);
    });
  }

  async function refreshDashboard() {
    try {
      const mData = await apiFetch("/api/model-metrics");
      const m = mData.metrics;
      document.getElementById("topRmsleBadge").textContent = String(m.cv_rmsle);
      document.getElementById("kpiRmsle").textContent = String(m.cv_rmsle);
      document.getElementById("kpiMae").textContent = `$${m.cv_mae}`;
      document.getElementById("kpiMean").textContent = `$${m.mean_premium}`;
      document.getElementById("kpiPolicies").textContent = String(m.total_policies);
      document.getElementById("canvasCaption").textContent =
        `Fold RMSLEs: ${m.fold_rmsles.join(", ")}`;
      drawCalibrationCanvas(m, mData.tier_benchmarks);

      const qData = await apiFetch("/api/quotes");
      document.getElementById("quotesBadge").textContent = String(qData.counts.total_quotes);
      document.getElementById("boundBadge").textContent = String(qData.counts.bound_policies);

      const tbody = document.getElementById("quotesTableBody");
      tbody.textContent = "";
      if (!qData.quotes.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 9;
        td.className = "empty-cell";
        td.textContent = "No policy quotes stored yet.";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }

      qData.quotes.forEach((q) => {
        const tr = document.createElement("tr");
        const p = q.profile || {};
        [
          q.quote_id,
          `${p.age}y / ${p.policy_type}`,
          `${p.previous_claims} claims / Smoker: ${p.smoking_status}`,
          String(p.credit_score),
          `$${q.predicted_premium}`,
          `$${q.lower_bound_ci} - $${q.upper_bound_ci}`,
          q.risk_tier,
          q.status,
        ].forEach((txt) => {
          const td = document.createElement("td");
          td.textContent = String(txt);
          tr.appendChild(td);
        });
        const actTd = document.createElement("td");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn mini safe-outline";
        btn.textContent = "Bind Policy";
        btn.addEventListener("click", async () => {
          await apiFetch(`/api/quotes/${encodeURIComponent(q.quote_id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: "BOUND" }),
          });
          await refreshDashboard();
        });
        actTd.appendChild(btn);
        tr.appendChild(actTd);
        tbody.appendChild(tr);
      });
    } catch (err) {
      setStatus(err.message, "err");
    }
  }

  authBtn.addEventListener("click", async () => {
    try {
      await apiFetch("/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: apiKeyInput.value.trim() }),
      });
      setStatus("Authenticated", "ok");
      await refreshDashboard();
    } catch (err) {
      setStatus(err.message, "err");
    }
  });

  quoteBtn.addEventListener("click", async () => {
    try {
      const payload = {
        age: Number(document.getElementById("ageInput").value),
        annual_income: Number(document.getElementById("incomeInput").value),
        credit_score: Number(document.getElementById("creditInput").value),
        previous_claims: Number(document.getElementById("claimsInput").value),
        health_score: Number(document.getElementById("healthInput").value),
        policy_type: document.getElementById("policyTypeInput").value,
        smoking_status: document.getElementById("smokingInput").value,
        property_type: document.getElementById("propertyInput").value,
      };
      const res = await apiFetch("/api/quote", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      document.getElementById("quoteResultBox").classList.remove("hidden");
      document.getElementById("quoteCiLine").textContent =
        `90% Interval: $${res.lower_bound_ci} - $${res.upper_bound_ci}`;
      const badge = document.getElementById("quoteTierBadge");
      badge.textContent = res.risk_tier;
      badge.className = "tier-pill tier-" + res.risk_tier;
      document.getElementById("quotePremText").textContent = `$${res.predicted_premium} / yr`;
      document.getElementById("quoteDriversText").textContent =
        "Key Risk Drivers (Log): " + res.top_drivers.map((d) => `${d.feature} (${d.log_impact >= 0 ? "+" : ""}${d.log_impact})`).join(", ");
      await refreshDashboard();
    } catch (err) {
      setStatus(err.message, "err");
    }
  });

  document.getElementById("presetHighRiskBtn").addEventListener("click", () => {
    document.getElementById("ageInput").value = "58";
    document.getElementById("incomeInput").value = "125000";
    document.getElementById("creditInput").value = "540";
    document.getElementById("claimsInput").value = "4";
    document.getElementById("healthInput").value = "32";
    document.getElementById("policyTypeInput").value = "Premium";
    document.getElementById("smokingInput").value = "Yes";
  });

  document.getElementById("presetPreferredBtn").addEventListener("click", () => {
    document.getElementById("ageInput").value = "31";
    document.getElementById("incomeInput").value = "62000";
    document.getElementById("creditInput").value = "790";
    document.getElementById("claimsInput").value = "0";
    document.getElementById("healthInput").value = "88";
    document.getElementById("policyTypeInput").value = "Basic";
    document.getElementById("smokingInput").value = "No";
  });

  refreshQuotesBtn.addEventListener("click", refreshDashboard);
})();
