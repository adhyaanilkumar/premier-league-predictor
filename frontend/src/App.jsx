import React, { useEffect, useState } from "react";

const API_BASE = "http://localhost:8000";

export default function App() {
  const [teams, setTeams] = useState([]);
  const [homeTeam, setHomeTeam] = useState("");
  const [awayTeam, setAwayTeam] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_BASE}/teams`)
      .then((res) => res.json())
      .then((data) => setTeams(data))
      .catch(() => setError("Failed to load teams from backend."));
  }, []);

  const onPredict = async () => {
    setError("");
    setResult(null);

    if (!homeTeam || !awayTeam) {
      setError("Please select both teams.");
      return;
    }

    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ home_team: homeTeam, away_team: awayTeam })
      });
      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.detail || "Prediction failed.");
      }
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        background: "radial-gradient(circle at top, #1e293b, #020617)",
        color: "white",
        fontFamily: "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
      }}
    >
      <div
        style={{
          width: "100%",
          maxWidth: 800,
          padding: 24,
          borderRadius: 16,
          background: "rgba(15,23,42,0.95)",
          boxShadow: "0 25px 50px -12px rgba(15,23,42,0.8)",
          border: "1px solid rgba(148,163,184,0.3)"
        }}
      >
        <h1 style={{ fontSize: 28, fontWeight: 700, marginBottom: 8 }}>
          Premier League Match Predictor
        </h1>
        <p style={{ color: "#9ca3af", marginBottom: 24 }}>
          Select two teams to estimate win/draw probabilities based on historical performance and
          form.
        </p>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 16,
            marginBottom: 16
          }}
        >
          <div>
            <label style={{ fontSize: 14, color: "#9ca3af" }}>Home team</label>
            <select
              value={homeTeam}
              onChange={(e) => setHomeTeam(e.target.value)}
              style={{
                width: "100%",
                marginTop: 4,
                padding: "8px 10px",
                borderRadius: 8,
                border: "1px solid rgba(148,163,184,0.5)",
                background: "#020617",
                color: "white"
              }}
            >
              <option value="">Select home team</option>
              {teams.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ fontSize: 14, color: "#9ca3af" }}>Away team</label>
            <select
              value={awayTeam}
              onChange={(e) => setAwayTeam(e.target.value)}
              style={{
                width: "100%",
                marginTop: 4,
                padding: "8px 10px",
                borderRadius: 8,
                border: "1px solid rgba(148,163,184,0.5)",
                background: "#020617",
                color: "white"
              }}
            >
              <option value="">Select away team</option>
              {teams.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>
        </div>

        <button
          onClick={onPredict}
          disabled={loading}
          style={{
            padding: "10px 18px",
            borderRadius: 999,
            border: "none",
            background:
              "linear-gradient(135deg, #22c55e, #16a34a, #0ea5e9)",
            color: "white",
            fontWeight: 600,
            cursor: loading ? "default" : "pointer",
            opacity: loading ? 0.7 : 1,
            marginBottom: 16
          }}
        >
          {loading ? "Predicting..." : "Predict outcome"}
        </button>

        {error && (
          <div
            style={{
              marginTop: 8,
              padding: 8,
              borderRadius: 8,
              background: "rgba(185,28,28,0.2)",
              color: "#fecaca",
              fontSize: 14
            }}
          >
            {error}
          </div>
        )}

        {result && (
          <div
            style={{
              marginTop: 16,
              padding: 16,
              borderRadius: 12,
              background: "rgba(15,23,42,0.8)",
              border: "1px solid rgba(55,65,81,0.8)"
            }}
          >
            <h2 style={{ fontSize: 18, marginBottom: 8 }}>
              {result.home_team} vs {result.away_team}
            </h2>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                gap: 12
              }}
            >
              {[
                ["Home win", result.probabilities.home_win, "#22c55e"],
                ["Draw", result.probabilities.draw, "#e5e7eb"],
                ["Away win", result.probabilities.away_win, "#0ea5e9"]
              ].map(([label, value, color]) => (
                <div
                  key={label}
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    background: "rgba(15,23,42,0.9)",
                    border: "1px solid rgba(55,65,81,0.8)"
                  }}
                >
                  <div style={{ fontSize: 14, color: "#9ca3af", marginBottom: 4 }}>
                    {label}
                  </div>
                  <div style={{ fontSize: 20, fontWeight: 700, color }}>
                    {(Number(value) * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}


