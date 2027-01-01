import React from 'react';
import { Sliders, Microscope } from 'lucide-react';

export default function CellInspector({
  cell,
  previewUrl,
  isBatch,
  saliencyViewMode,
  setSaliencyViewMode,
  overlayOpacity,
  setOverlayOpacity,
  inspectorRef,
}) {
  if (!cell) {
    return (
      <div className="glass-panel" style={{ padding: '70px 30px', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', minHeight: '460px' }}>
        <div style={{ width: '68px', height: '68px', borderRadius: '50%', background: 'rgba(56, 189, 248, 0.1)', display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: '18px' }}>
          <Microscope size={34} color="#38bdf8" />
        </div>
        <h3 style={{ fontSize: '19px', fontWeight: 700, marginBottom: '6px' }}>Awaiting Microscopic Smear Input</h3>
        <p style={{ fontSize: '13px', color: '#94a3b8', maxWidth: '460px', lineHeight: 1.6, margin: 0 }}>
          Drag and drop cell images on the left, or click a quick demo cell. The model runs CPU ONNX inference with temperature calibration and closed-form Grad-CAM heatmaps.
        </p>
      </div>
    );
  }

  const badgeClass =
    cell.alert_type === 'danger' ? 'badge-all' : cell.alert_type === 'warning' ? 'badge-warning' : 'badge-hem';
  const titleColor =
    cell.alert_type === 'danger' ? '#f43f5e' : cell.alert_type === 'warning' ? '#fbbf24' : '#10b981';

  return (
    <div ref={inspectorRef} style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      {/* Assessment Card */}
      <div className="glass-panel-glow" style={{ padding: '22px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px', marginBottom: '10px' }}>
          <div>
            <span style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.05em', color: '#94a3b8', fontWeight: 600 }}>
              {isBatch ? `Inspecting: ${cell.filename}` : 'Single-Cell Screening Result'}
            </span>
            <h3 style={{ fontSize: '21px', fontWeight: 800, margin: '4px 0 0 0', color: titleColor }}>
              {cell.review_state}
            </h3>
          </div>
          <span className={badgeClass} style={{ padding: '5px 12px', borderRadius: '20px', fontSize: '12px', fontWeight: 700 }} title={`Temperature scaling T=${cell.temperature_applied}`}>
            {cell.confidence_level} Confidence • {(cell.confidence * 100).toFixed(1)}%
          </span>
        </div>

        <p style={{ fontSize: '13px', color: '#cbd5e1', marginBottom: '14px', lineHeight: 1.5 }}>
          <strong>{cell.predicted_class}</strong> —{' '}
          <span style={{ color: '#38bdf8', fontWeight: 600 }}>{cell.fab_staging?.risk_tier}</span>
        </p>

        {/* Probability Bar (4-class subtypes or 2-class binary) */}
        {cell.subtype_probabilities ? (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '8px', marginBottom: '14px' }}>
            {Object.entries(cell.subtype_probabilities).map(([lbl, prob]) => (
              <div key={lbl} style={{ background: 'rgba(15, 23, 42, 0.7)', padding: '8px 10px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', fontWeight: 700, marginBottom: '4px' }}>
                  <span style={{ color: lbl === 'Benign' ? '#6ee7b7' : '#fda4af' }}>{lbl}</span>
                  <span>{(prob * 100).toFixed(1)}%</span>
                </div>
                <div style={{ height: '6px', background: 'rgba(255,255,255,0.08)', borderRadius: '3px', overflow: 'hidden' }}>
                  <div style={{ width: `${prob * 100}%`, height: '100%', background: lbl === 'Benign' ? '#10b981' : '#f43f5e' }} />
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div style={{ marginBottom: '14px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', fontWeight: 700, marginBottom: '6px' }}>
              <span style={{ color: '#fda4af' }}>ALL Pattern: {(cell.probabilities.ALL_malignant * 100).toFixed(1)}%</span>
              <span style={{ color: '#6ee7b7' }}>HEM Normal: {(cell.probabilities.HEM_benign * 100).toFixed(1)}%</span>
            </div>
            <div style={{ height: '10px', background: 'rgba(255,255,255,0.1)', borderRadius: '5px', overflow: 'hidden', display: 'flex' }}>
              <div style={{ width: `${cell.probabilities.ALL_malignant * 100}%`, background: 'linear-gradient(90deg, #f43f5e, #fb7185)', transition: 'width 0.4s ease' }} />
              <div style={{ width: `${cell.probabilities.HEM_benign * 100}%`, background: 'linear-gradient(90deg, #34d399, #10b981)', transition: 'width 0.4s ease' }} />
            </div>
          </div>
        )}

        {/* 3 Heuristic Morphology Descriptors */}
        <div className="metrics-grid-3" style={{ background: 'rgba(15, 23, 42, 0.6)', padding: '12px', borderRadius: '10px', fontSize: '11px' }}>
          <div>
            <span style={{ color: '#94a3b8', display: 'block' }}>N:C Ratio (heuristic)</span>
            <strong style={{ color: '#38bdf8', fontSize: '13px' }}>{cell.morphology_metrics?.nc_ratio}</strong>
          </div>
          <div>
            <span style={{ color: '#94a3b8', display: 'block' }}>Chromatin Density</span>
            <strong style={{ color: '#a78bfa', fontSize: '13px' }}>{cell.morphology_metrics?.chromatin_density}</strong>
          </div>
          <div>
            <span style={{ color: '#94a3b8', display: 'block' }}>Cell Diameter (est.)</span>
            <strong style={{ color: '#fbbf24', fontSize: '13px' }}>{cell.morphology_metrics?.cell_diameter_um} µm</strong>
          </div>
        </div>
      </div>

      {/* 3-Way Grad-CAM Studio */}
      {cell.explainability && (
        <div className="glass-panel" style={{ padding: '22px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', flexWrap: 'wrap', gap: '10px' }}>
            <div>
              <h4 style={{ fontSize: '15px', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px', margin: 0 }}>
                <Sliders size={16} color="#38bdf8" /> Closed-Form Neural Grad-CAM
              </h4>
              <span style={{ fontSize: '11px', color: '#94a3b8' }}>{cell.explainability.layer}</span>
            </div>

            <div style={{ display: 'flex', gap: '4px', background: 'rgba(0,0,0,0.4)', padding: '3px', borderRadius: '8px' }}>
              {[
                { id: '3way', label: '3-Way View' },
                { id: 'overlay', label: 'Blended Overlay' },
                { id: 'heatmap', label: 'Pure Saliency' },
              ].map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSaliencyViewMode(m.id)}
                  style={{
                    background: saliencyViewMode === m.id ? '#0284c7' : 'transparent',
                    color: '#fff',
                    border: 'none',
                    padding: '4px 10px',
                    borderRadius: '6px',
                    fontSize: '11px',
                    cursor: 'pointer',
                  }}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {saliencyViewMode === '3way' && (
            <div className="saliency-grid">
              <div style={{ textAlign: 'center', background: 'rgba(0,0,0,0.5)', padding: '10px', borderRadius: '10px', border: '1px solid rgba(255,255,255,0.06)' }}>
                <span style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', display: 'block', marginBottom: '6px' }}>1. Original Cell</span>
                <img src={previewUrl} alt="Original" style={{ width: '100%', height: '160px', objectFit: 'contain', borderRadius: '6px', background: '#000' }} />
              </div>
              <div style={{ textAlign: 'center', background: 'rgba(0,0,0,0.5)', padding: '10px', borderRadius: '10px', border: '1px solid rgba(56, 189, 248, 0.25)' }}>
                <span style={{ fontSize: '11px', fontWeight: 600, color: '#38bdf8', display: 'block', marginBottom: '6px' }}>2. Grad-CAM Heatmap</span>
                <img src={cell.explainability.heatmap_b64} alt="Heatmap" style={{ width: '100%', height: '160px', objectFit: 'contain', borderRadius: '6px', background: '#050a12' }} />
              </div>
              <div style={{ textAlign: 'center', background: 'rgba(0,0,0,0.5)', padding: '10px', borderRadius: '10px', border: '1px solid rgba(16, 185, 129, 0.25)' }}>
                <span style={{ fontSize: '11px', fontWeight: 600, color: '#34d399', display: 'block', marginBottom: '6px' }}>3. Overlay</span>
                <img src={cell.explainability.overlay_b64} alt="Overlay" style={{ width: '100%', height: '160px', objectFit: 'contain', borderRadius: '6px', background: '#000' }} />
              </div>
            </div>
          )}

          {saliencyViewMode === 'overlay' && (
            <div style={{ textAlign: 'center', marginBottom: '14px' }}>
              <div style={{ position: 'relative', width: '100%', height: '260px', borderRadius: '10px', overflow: 'hidden', background: '#000', border: '1px solid rgba(255,255,255,0.1)' }}>
                <img src={previewUrl} alt="Base" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }} />
                <img src={cell.explainability.heatmap_b64} alt="Overlay" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', opacity: overlayOpacity }} />
              </div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '12px', marginTop: '10px' }}>
                <span style={{ fontSize: '12px', color: '#94a3b8' }}>Opacity:</span>
                <input type="range" min="0.1" max="1.0" step="0.05" value={overlayOpacity} onChange={(e) => setOverlayOpacity(parseFloat(e.target.value))} style={{ accentColor: '#38bdf8', width: '150px' }} />
                <span style={{ fontSize: '12px', fontWeight: 700, width: '36px' }}>{Math.round(overlayOpacity * 100)}%</span>
              </div>
            </div>
          )}

          {saliencyViewMode === 'heatmap' && (
            <div style={{ textAlign: 'center', marginBottom: '14px' }}>
              <img src={cell.explainability.heatmap_b64} alt="Saliency" style={{ width: '100%', height: '260px', objectFit: 'contain', borderRadius: '10px', background: '#050a12', border: '1px solid rgba(56, 189, 248, 0.3)' }} />
            </div>
          )}

          <div style={{ background: 'rgba(56, 189, 248, 0.08)', border: '1px solid rgba(56, 189, 248, 0.25)', borderRadius: '10px', padding: '12px 14px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '4px', flexWrap: 'wrap', gap: '8px' }}>
              <span style={{ fontSize: '12px', fontWeight: 700, color: '#38bdf8' }}>Explainability Note:</span>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '10px', color: '#94a3b8' }}>
                <span>Low</span>
                <div style={{ width: '80px', height: '8px', borderRadius: '4px', background: 'linear-gradient(90deg, #1e3a8a, #06b6d4, #eab308, #dc2626)' }} />
                <span style={{ color: '#f87171', fontWeight: 700 }}>High</span>
              </div>
            </div>
            <p style={{ fontSize: '12px', color: '#cbd5e1', lineHeight: 1.5, margin: 0 }}>{cell.explainability.focus_summary}</p>
          </div>
        </div>
      )}
    </div>
  );
}
