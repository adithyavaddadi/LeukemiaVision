import React from 'react';
import { Grid, ArrowUpDown, Layers } from 'lucide-react';

export default function BatchSummary({
  batchResult,
  activeBatchCell,
  onSelectCell,
  cellFilter,
  setCellFilter,
  cellSort,
  setCellSort,
  lowBand,
  highBand,
}) {
  if (!batchResult) return null;

  const getFilteredAndSortedCells = () => {
    let list = [...(batchResult.cells || [])];
    if (cellFilter === 'blasts') {
      list = list.filter((c) => c.probabilities.ALL_malignant >= highBand);
    } else if (cellFilter === 'borderline') {
      list = list.filter((c) => c.probabilities.ALL_malignant > lowBand && c.probabilities.ALL_malignant < highBand);
    } else if (cellFilter === 'normal') {
      list = list.filter((c) => c.probabilities.ALL_malignant <= lowBand);
    }

    if (cellSort === 'malignancy_desc') {
      list.sort((a, b) => b.probabilities.ALL_malignant - a.probabilities.ALL_malignant);
    } else if (cellSort === 'nc_desc') {
      list.sort((a, b) => (b.morphology_metrics?.nc_ratio || 0) - (a.morphology_metrics?.nc_ratio || 0));
    }
    return list;
  };

  const meta = batchResult.batch_metadata;
  const alertColor =
    batchResult.slide_alert === 'danger' ? '#f43f5e' : batchResult.slide_alert === 'warning' ? '#fbbf24' : '#10b981';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px', marginBottom: '22px' }}>
      {/* Executive Slide Verdict */}
      <div
        className="glass-panel"
        style={{
          padding: '22px',
          background:
            batchResult.slide_alert === 'danger'
              ? 'linear-gradient(135deg, rgba(244, 63, 94, 0.20), rgba(15, 23, 42, 0.95))'
              : batchResult.slide_alert === 'warning'
                ? 'linear-gradient(135deg, rgba(251, 191, 36, 0.20), rgba(15, 23, 42, 0.95))'
                : 'linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(15, 23, 42, 0.95))',
          borderColor: batchResult.slide_alert === 'danger' ? 'rgba(244, 63, 94, 0.4)' : 'rgba(16, 185, 129, 0.4)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '16px', flexWrap: 'wrap', marginBottom: '14px' }}>
          <div>
            <span style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.05em', color: '#94a3b8', fontWeight: 600 }}>
              Peripheral Blood Smear Slide Assessment
            </span>
            <h3 style={{ fontSize: '21px', fontWeight: 800, margin: '4px 0', color: alertColor }}>
              {batchResult.slide_verdict}
            </h3>
            <p style={{ fontSize: '13px', color: '#cbd5e1', margin: 0 }}>{batchResult.clinical_recommendation}</p>
          </div>
          <div style={{ textAlign: 'right', background: 'rgba(0,0,0,0.4)', padding: '10px 16px', borderRadius: '10px', border: '1px solid rgba(255,255,255,0.08)' }}>
            <span style={{ fontSize: '10px', color: '#94a3b8', textTransform: 'uppercase', display: 'block' }}>ALL-Like Fraction</span>
            <strong style={{ fontSize: '24px', color: alertColor }}>{meta.blast_index_pct}%</strong>
          </div>
        </div>

        {/* 5 Counters */}
        <div className="metrics-grid-5">
          <div style={{ background: 'rgba(0,0,0,0.3)', padding: '10px', borderRadius: '8px', textAlign: 'center' }}>
            <span style={{ fontSize: '11px', color: '#94a3b8', display: 'block' }}>Evaluated</span>
            <strong style={{ fontSize: '15px' }}>{meta.total_cells_analyzed} Cells</strong>
          </div>
          <div style={{ background: 'rgba(244, 63, 94, 0.12)', padding: '10px', borderRadius: '8px', textAlign: 'center', border: '1px solid rgba(244, 63, 94, 0.25)' }}>
            <span style={{ fontSize: '11px', color: '#fda4af', display: 'block' }}>ALL-Like</span>
            <strong style={{ fontSize: '15px', color: '#f43f5e' }}>{meta.blasts_detected}</strong>
          </div>
          <div style={{ background: 'rgba(16, 185, 129, 0.12)', padding: '10px', borderRadius: '8px', textAlign: 'center', border: '1px solid rgba(16, 185, 129, 0.25)' }}>
            <span style={{ fontSize: '11px', color: '#6ee7b7', display: 'block' }}>Normal (HEM)</span>
            <strong style={{ fontSize: '15px', color: '#10b981' }}>{meta.normal_cells_detected}</strong>
          </div>
          <div style={{ background: 'rgba(251, 191, 36, 0.12)', padding: '10px', borderRadius: '8px', textAlign: 'center', border: '1px solid rgba(251, 191, 36, 0.25)' }}>
            <span style={{ fontSize: '11px', color: '#fcd34d', display: 'block' }}>Review Band</span>
            <strong style={{ fontSize: '15px', color: '#fbbf24' }}>{meta.indeterminate_cells}</strong>
          </div>
          <div style={{ background: 'rgba(0,0,0,0.3)', padding: '10px', borderRadius: '8px', textAlign: 'center' }}>
            <span style={{ fontSize: '11px', color: '#94a3b8', display: 'block' }}>Total Latency</span>
            <strong style={{ fontSize: '15px', color: '#38bdf8' }}>{batchResult.total_inference_latency_ms} ms</strong>
          </div>
        </div>
      </div>

      {/* Annotated Wide-Field Smear */}
      {batchResult.annotated_smear_b64 && (
        <div className="glass-panel" style={{ padding: '18px', borderColor: 'rgba(56, 189, 248, 0.3)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', flexWrap: 'wrap', gap: '8px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Layers size={16} color="#38bdf8" />
              <h4 style={{ fontSize: '14px', fontWeight: 700, margin: 0 }}>Wide-Field Smear Detection Map (Exploratory)</h4>
            </div>
            <span style={{ fontSize: '11px', color: '#94a3b8' }}>{batchResult.cells.length} regions segmented</span>
          </div>
          <div style={{ borderRadius: '10px', overflow: 'hidden', background: '#050914', display: 'flex', justifyContent: 'center' }}>
            <img src={batchResult.annotated_smear_b64} alt="Annotated Smear" style={{ maxWidth: '100%', maxHeight: '400px', objectFit: 'contain' }} />
          </div>
        </div>
      )}

      {/* Interactive Cell Gallery */}
      <div className="glass-panel" style={{ padding: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px', flexWrap: 'wrap', gap: '10px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Grid size={16} color="#38bdf8" />
            <h4 style={{ fontSize: '14px', fontWeight: 700, margin: 0 }}>Cell Gallery ({batchResult.cells.length})</h4>
            <span style={{ fontSize: '11px', color: '#94a3b8' }}>• Click any cell to inspect</span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', gap: '4px', background: 'rgba(0,0,0,0.4)', padding: '3px', borderRadius: '8px' }}>
              {[
                { id: 'all', label: `All (${batchResult.cells.length})`, bg: '#0284c7' },
                { id: 'blasts', label: `ALL-like (${meta.blasts_detected})`, bg: '#f43f5e' },
                { id: 'borderline', label: `Review (${meta.indeterminate_cells})`, bg: '#f59e0b' },
                { id: 'normal', label: `Normal (${meta.normal_cells_detected})`, bg: '#10b981' },
              ].map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setCellFilter(f.id)}
                  style={{
                    background: cellFilter === f.id ? f.bg : 'transparent',
                    color: '#fff',
                    border: 'none',
                    padding: '4px 10px',
                    borderRadius: '6px',
                    fontSize: '11px',
                    cursor: 'pointer',
                  }}
                >
                  {f.label}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '4px', background: 'rgba(0,0,0,0.4)', padding: '4px 8px', borderRadius: '8px', fontSize: '11px', color: '#94a3b8' }}>
              <ArrowUpDown size={12} />
              <select
                value={cellSort}
                onChange={(e) => setCellSort(e.target.value)}
                style={{ background: 'transparent', color: '#fff', border: 'none', fontSize: '11px', outline: 'none', cursor: 'pointer' }}
              >
                <option value="default" style={{ background: '#0f172a' }}>Sequence</option>
                <option value="malignancy_desc" style={{ background: '#0f172a' }}>ALL Risk</option>
                <option value="nc_desc" style={{ background: '#0f172a' }}>N:C Ratio</option>
              </select>
            </div>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(105px, 1fr))', gap: '10px', maxHeight: '280px', overflowY: 'auto', padding: '4px' }}>
          {getFilteredAndSortedCells().map((cell, idx) => {
            const isMalignant = cell.probabilities.ALL_malignant >= highBand;
            const isBorderline = cell.probabilities.ALL_malignant > lowBand && cell.probabilities.ALL_malignant < highBand;
            const isSelected = activeBatchCell?.filename === cell.filename;

            return (
              <div
                key={`${cell.filename}-${idx}`}
                onClick={() => onSelectCell(cell)}
                style={{
                  background: isSelected ? 'rgba(56, 189, 248, 0.18)' : 'rgba(15, 23, 42, 0.8)',
                  border: isSelected
                    ? '2px solid #38bdf8'
                    : isMalignant
                      ? '1px solid rgba(244, 63, 94, 0.4)'
                      : isBorderline
                        ? '1px solid rgba(251, 191, 36, 0.4)'
                        : '1px solid rgba(16, 185, 129, 0.3)',
                  borderRadius: '8px',
                  padding: '6px',
                  cursor: 'pointer',
                  textAlign: 'center',
                }}
              >
                <img src={cell.thumbnail_b64} alt={cell.filename} style={{ width: '100%', height: '60px', objectFit: 'contain', borderRadius: '4px', background: '#000', marginBottom: '4px' }} />
                <span
                  style={{
                    fontSize: '10px',
                    fontWeight: 700,
                    padding: '1px 4px',
                    borderRadius: '4px',
                    background: isMalignant ? 'rgba(244, 63, 94, 0.2)' : isBorderline ? 'rgba(251, 191, 36, 0.2)' : 'rgba(16, 185, 129, 0.2)',
                    color: isMalignant ? '#f43f5e' : isBorderline ? '#fbbf24' : '#10b981',
                    display: 'block',
                    marginBottom: '2px',
                  }}
                >
                  {isMalignant
                    ? `ALL-like • ${(cell.probabilities.ALL_malignant * 100).toFixed(1)}%`
                    : isBorderline
                      ? `Review • ${(cell.probabilities.ALL_malignant * 100).toFixed(1)}%`
                      : `Normal • ${(cell.probabilities.HEM_benign * 100).toFixed(1)}%`}
                </span>
                <span style={{ fontSize: '9px', color: '#94a3b8', display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {cell.filename.replace('.bmp', '')}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
