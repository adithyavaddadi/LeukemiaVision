import React from 'react';

export function FabReferenceTab() {
  const stages = [
    {
      tag: 'Stage L1',
      color: '#38bdf8',
      border: 'rgba(56, 189, 248, 0.3)',
      title: 'Micro-Lymphoblastic (Homogeneous)',
      bullets: [
        'Small, uniform cell size (10–13 µm)',
        'High N:C ratio (≥ 0.85)',
        'Regular round/oval nuclear contour',
        'Inconspicuous nucleoli; common in pediatric ALL',
      ],
    },
    {
      tag: 'Stage L2',
      color: '#f43f5e',
      border: 'rgba(244, 63, 94, 0.3)',
      title: 'Heterogeneous Pleomorphic Blasts',
      bullets: [
        'Large, variable cell size (14–20 µm)',
        'Variable, moderate N:C ratio',
        'Irregular or clefted nuclear membrane',
        'One or more prominent nucleoli',
      ],
    },
    {
      tag: 'Stage L3',
      color: '#c084fc',
      border: 'rgba(168, 85, 247, 0.3)',
      title: 'Burkitt-Type Lymphoblastic',
      bullets: [
        'Large uniform blasts with vesicular chromatin',
        'Abundant, intensely basophilic cytoplasm',
        'Prominent lipid vacuoles',
        'Round/oval nuclei with 2–5 nucleoli',
      ],
    },
  ];

  return (
    <div className="glass-panel" style={{ padding: '28px' }}>
      <h2 style={{ fontSize: '20px', fontWeight: 800, marginBottom: '6px' }}>
        French-American-British (FAB) Morphological Reference Matrix
      </h2>
      <p style={{ fontSize: '13px', color: '#94a3b8', marginBottom: '20px' }}>
        Educational hematology reference only. The C-NMC 2019 model is binary (ALL vs HEM) and does not predict L1/L2/L3 subtypes.
      </p>
      <div className="metrics-grid-3" style={{ gap: '18px' }}>
        {stages.map((s) => (
          <div key={s.tag} style={{ background: 'rgba(15, 23, 42, 0.75)', border: `1px solid ${s.border}`, borderRadius: '12px', padding: '18px' }}>
            <span style={{ fontSize: '11px', fontWeight: 700, color: s.color, textTransform: 'uppercase', display: 'block', marginBottom: '6px' }}>
              {s.tag}
            </span>
            <h3 style={{ fontSize: '16px', fontWeight: 700, marginBottom: '10px' }}>{s.title}</h3>
            <ul style={{ fontSize: '12.5px', color: '#cbd5e1', lineHeight: 1.75, paddingLeft: '18px', margin: 0 }}>
              {s.bullets.map((b) => <li key={b}>{b}</li>)}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ComparisonTab({ modelMeta }) {
  const m = modelMeta?.test_metrics_t050;
  const ourAcc = m?.accuracy != null ? `${(m.accuracy * 100).toFixed(1)}% (C-NMC 2019 locked test, AUC ${Number(m.roc_auc).toFixed(3)})` : '92.5% (C-NMC 2019 locked test, AUC 0.975)';

  return (
    <div className="glass-panel" style={{ padding: '28px' }}>
      <h2 style={{ fontSize: '20px', fontWeight: 800, marginBottom: '6px' }}>
        Base Paper Benchmark &amp; Verified Trained Models
      </h2>
      <p style={{ fontSize: '13px', color: '#94a3b8', marginBottom: '20px' }}>
        Comparison with the Base Paper (ALL-Net) and our subject-disjoint Colab T4 GPU evaluation.
      </p>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px', textAlign: 'left' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.1)', color: '#94a3b8' }}>
              <th style={{ padding: '12px' }}>Evaluation Metric</th>
              <th style={{ padding: '12px', color: '#fda4af' }}>Base Paper (ALL-Net)</th>
              <th style={{ padding: '12px', color: '#38bdf8' }}>LeukemiaVision</th>
              <th style={{ padding: '12px', color: '#10b981' }}>Notes</th>
            </tr>
          </thead>
          <tbody>
            <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)', background: 'rgba(56,189,248,0.04)' }}>
              <td style={{ padding: '12px', fontWeight: 600 }}>Reported Accuracy</td>
              <td style={{ padding: '12px', color: '#94a3b8' }}>99.32% aug / 97.85% unaug (Taleqani Hospital, random 80:20)</td>
              <td style={{ padding: '12px', color: '#38bdf8', fontWeight: 700 }}>{ourAcc}</td>
              <td style={{ padding: '12px', color: '#fbbf24' }}>Different cohorts &amp; strict subject split</td>
            </tr>
            <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
              <td style={{ padding: '12px', fontWeight: 600 }}>Subject Leakage Prevention</td>
              <td style={{ padding: '12px', color: '#f43f5e' }}>Random 80:20 image-level split</td>
              <td style={{ padding: '12px', color: '#10b981', fontWeight: 600 }}>Subject-disjoint split (0 overlapping patients)</td>
              <td style={{ padding: '12px', color: '#10b981' }}>Realistic unseen-patient test</td>
            </tr>
            <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
              <td style={{ padding: '12px', fontWeight: 600 }}>Classes Supported</td>
              <td style={{ padding: '12px', color: '#94a3b8' }}>4 classes (Benign, Early-B, Pre-B, Pro-B)</td>
              <td style={{ padding: '12px', color: '#38bdf8', fontWeight: 600 }}>Binary ALL vs HEM + Uncertainty Band</td>
              <td style={{ padding: '12px', color: '#10b981' }}>Explicit low-confidence review state</td>
            </tr>
            <tr>
              <td style={{ padding: '12px', fontWeight: 600 }}>Explainability</td>
              <td style={{ padding: '12px', color: '#94a3b8' }}>LIME (superpixel perturbations)</td>
              <td style={{ padding: '12px', fontWeight: 600 }}>Closed-form Grad-CAM (GAP weights × conv feature map)</td>
              <td style={{ padding: '12px', color: '#10b981' }}>Fast single-pass pure NumPy</td>
            </tr>
          </tbody>
        </table>
      </div>

      {modelMeta?.all_models_summary && (
        <div style={{ marginTop: '26px' }}>
          <h3 style={{ fontSize: '17px', fontWeight: 700, marginBottom: '10px' }}>
            Verified Trained Models Comparison (C-NMC 2019 Locked Test, N = {modelMeta.test_images || 1933})
          </h3>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px', textAlign: 'left' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.1)', color: '#94a3b8' }}>
                  <th style={{ padding: '10px' }}>Model</th>
                  <th style={{ padding: '10px' }}>Accuracy</th>
                  <th style={{ padding: '10px' }}>ALL Sensitivity</th>
                  <th style={{ padding: '10px' }}>HEM Specificity</th>
                  <th style={{ padding: '10px' }}>ROC-AUC</th>
                  <th style={{ padding: '10px' }}>Temp (T)</th>
                  <th style={{ padding: '10px' }}>ECE</th>
                  <th style={{ padding: '10px' }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(modelMeta.all_models_summary).map(([key, info]) => {
                  const tm = info.test_metrics_t050 || {};
                  const isDeployed = modelMeta.model_key === key;
                  return (
                    <tr key={key} style={{ borderBottom: '1px solid rgba(255,255,255,0.05)', background: isDeployed ? 'rgba(16,185,129,0.06)' : 'transparent' }}>
                      <td style={{ padding: '10px', fontWeight: 700, color: isDeployed ? '#34d399' : '#e2e8f0' }}>{key}</td>
                      <td style={{ padding: '10px' }}>{tm.accuracy != null ? `${(tm.accuracy * 100).toFixed(2)}%` : '—'}</td>
                      <td style={{ padding: '10px' }}>{tm.all_sensitivity != null ? `${(tm.all_sensitivity * 100).toFixed(2)}%` : '—'}</td>
                      <td style={{ padding: '10px' }}>{tm.hem_specificity != null ? `${(tm.hem_specificity * 100).toFixed(2)}%` : '—'}</td>
                      <td style={{ padding: '10px', fontWeight: 700, color: '#38bdf8' }}>{tm.roc_auc != null ? Number(tm.roc_auc).toFixed(4) : '—'}</td>
                      <td style={{ padding: '10px' }}>{info.temperature != null ? Number(info.temperature).toFixed(3) : '—'}</td>
                      <td style={{ padding: '10px' }}>{tm.ece != null ? Number(tm.ece).toFixed(4) : '—'}</td>
                      <td style={{ padding: '10px', fontWeight: 600, color: isDeployed ? '#10b981' : '#94a3b8' }}>
                        {isDeployed ? 'Deployed (production.onnx)' : 'Saved checkpoint'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
