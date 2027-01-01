import React, { useRef, useState } from 'react';
import { Upload, Layers, Zap, RefreshCw, Printer, ShieldCheck, Sparkles } from 'lucide-react';

export default function UploadStation({
  selectedFiles,
  previewUrls,
  isAnalyzing,
  batchProgress,
  inputMode,
  setInputMode,
  taskMode,
  setTaskMode,
  subtypesAvailable,
  onFilesSelected,
  onClear,
  onAnalyze,
  hasResults,
  batchMetadata,
  sampleCells,
  onPickSample,
}) {
  const fileInputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  return (
    <aside className="glass-panel no-print" style={{ padding: '22px' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px' }}>
        <h2 style={{ fontSize: '16px', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px', margin: 0 }}>
          <Upload size={18} color="#38bdf8" /> Smear Ingestion
        </h2>
        <span style={{ fontSize: '11px', color: '#38bdf8', fontWeight: 600 }}>C-NMC 2019</span>
      </div>

      {/* Classifier Task Switcher */}
      <div style={{ display: 'flex', gap: '4px', background: 'rgba(0,0,0,0.35)', padding: '4px', borderRadius: '8px', marginBottom: '8px' }}>
        <button
          type="button"
          onClick={() => setTaskMode('binary')}
          style={{
            flex: 1,
            padding: '6px 8px',
            fontSize: '11px',
            fontWeight: 600,
            borderRadius: '6px',
            border: 'none',
            cursor: 'pointer',
            background: taskMode === 'binary' ? '#0f766e' : 'transparent',
            color: taskMode === 'binary' ? '#ffffff' : '#94a3b8',
          }}
        >
          ALL vs HEM (2-Class)
        </button>
        <button
          type="button"
          disabled={!subtypesAvailable}
          title={subtypesAvailable ? '4-Class B-ALL Subtypes' : 'Run scripts/train_colab_subtypes.py in Colab to enable'}
          onClick={() => subtypesAvailable && setTaskMode('subtypes')}
          style={{
            flex: 1,
            padding: '6px 8px',
            fontSize: '11px',
            fontWeight: 600,
            borderRadius: '6px',
            border: 'none',
            cursor: subtypesAvailable ? 'pointer' : 'not-allowed',
            opacity: subtypesAvailable ? 1 : 0.45,
            background: taskMode === 'subtypes' ? '#0f766e' : 'transparent',
            color: taskMode === 'subtypes' ? '#ffffff' : '#94a3b8',
          }}
        >
          Subtypes {subtypesAvailable ? '(4-Class)' : '(Colab)'}
        </button>
      </div>

      {/* Input Mode Selector */}
      <div style={{ display: 'flex', gap: '4px', background: 'rgba(0,0,0,0.35)', padding: '4px', borderRadius: '8px', marginBottom: '12px' }}>
        {[
          { id: 'auto', label: 'Auto' },
          { id: 'single_cell', label: 'Single Cell' },
          { id: 'widefield', label: 'Wide-Field' },
        ].map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => setInputMode(m.id)}
            style={{
              flex: 1,
              padding: '6px 8px',
              fontSize: '11px',
              fontWeight: 600,
              borderRadius: '6px',
              border: 'none',
              cursor: 'pointer',
              background: inputMode === m.id ? '#0284c7' : 'transparent',
              color: inputMode === m.id ? '#ffffff' : '#94a3b8',
            }}
          >
            {m.label}
          </button>
        ))}
      </div>

      {/* Drag & Drop Zone */}
      <div
        className={`dropzone ${isDragging ? 'active' : ''}`}
        onClick={() => fileInputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (e.dataTransfer?.files?.length) {
            onFilesSelected(e.dataTransfer.files);
          }
        }}
        style={{ marginBottom: '14px' }}
      >
        <input
          type="file"
          ref={fileInputRef}
          multiple
          style={{ display: 'none' }}
          accept="image/bmp,image/png,image/jpeg,image/webp"
          onChange={(e) => onFilesSelected(e.target.files)}
        />
        <div style={{ width: '48px', height: '48px', borderRadius: '50%', background: 'rgba(56, 189, 248, 0.1)', display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 10px auto' }}>
          <Layers size={24} color="#38bdf8" />
        </div>
        <p style={{ fontSize: '14px', fontWeight: 700, margin: '0 0 5px 0' }}>
          Drop Single Cell or Multi-Cell Batch
        </p>
        <p style={{ fontSize: '12px', color: '#94a3b8', margin: '0 0 6px 0' }}>
          Supports 1 cell or 100+ cells (auto-chunked in batches of 16)
        </p>
        <span style={{ fontSize: '11px', color: '#64748b' }}>BMP, PNG, JPEG, WEBP</span>
      </div>

      {/* 1-Click Sample Cells from Backend */}
      {sampleCells && sampleCells.length > 0 && (
        <div style={{ marginBottom: '14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontWeight: 700, color: '#94a3b8', marginBottom: '6px' }}>
            <Sparkles size={12} color="#38bdf8" /> Quick Demo Cells (C-NMC 2019)
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '6px' }}>
            {sampleCells.slice(0, 8).map((s) => (
              <button
                key={s.id}
                type="button"
                title={`${s.type} • ${s.subject}`}
                onClick={() => onPickSample(s)}
                style={{
                  background: 'rgba(15, 23, 42, 0.85)',
                  border: `1px solid ${s.type === 'ALL' ? 'rgba(244, 63, 94, 0.35)' : 'rgba(16, 185, 129, 0.35)'}`,
                  borderRadius: '8px',
                  padding: '4px',
                  cursor: 'pointer',
                  textAlign: 'center',
                }}
              >
                <img src={s.preview} alt={s.id} style={{ width: '100%', height: '38px', objectFit: 'contain', borderRadius: '4px', background: '#000' }} />
                <span style={{ fontSize: '9px', fontWeight: 700, color: s.type === 'ALL' ? '#fda4af' : '#6ee7b7', display: 'block', marginTop: '2px' }}>
                  {s.type}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Loaded Selection Strip */}
      {selectedFiles.length > 0 && (
        <div style={{ background: 'rgba(0, 0, 0, 0.45)', border: '1px solid rgba(255, 255, 255, 0.1)', borderRadius: '10px', padding: '10px 12px', marginBottom: '14px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <span style={{ fontSize: '12px', fontWeight: 700, color: '#38bdf8' }}>
              {selectedFiles.length === 1 ? '1 Cell Loaded' : `${selectedFiles.length} Cells Selected`}
            </span>
            <button
              type="button"
              onClick={onClear}
              style={{ background: 'none', border: 'none', color: '#f87171', fontSize: '11px', fontWeight: 600, cursor: 'pointer' }}
            >
              Clear
            </button>
          </div>
          <div style={{ display: 'flex', gap: '6px', overflowX: 'auto', paddingBottom: '4px' }}>
            {previewUrls.slice(0, 30).map((url, idx) => (
              <img
                key={idx}
                src={url}
                alt={`Cell ${idx + 1}`}
                style={{ width: '42px', height: '42px', objectFit: 'contain', borderRadius: '6px', background: '#000', border: '1px solid rgba(255,255,255,0.1)', flexShrink: 0 }}
              />
            ))}
            {previewUrls.length > 30 && (
              <div style={{ width: '42px', height: '42px', borderRadius: '6px', background: 'rgba(56,189,248,0.12)', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '10px', color: '#38bdf8', fontWeight: 700, flexShrink: 0 }}>
                +{previewUrls.length - 30}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Primary Action */}
      <button
        type="button"
        className="btn-primary"
        onClick={onAnalyze}
        disabled={selectedFiles.length === 0 || isAnalyzing}
        style={{ width: '100%', padding: '13px', fontSize: '13.5px', marginBottom: '12px' }}
      >
        {isAnalyzing ? (
          <>
            <RefreshCw size={16} className="animate-spin" />
            {batchProgress.total > 1
              ? `Analyzing ${batchProgress.done} / ${batchProgress.total} Cells...`
              : 'Running Neural Inference...'}
          </>
        ) : (
          <>
            <Zap size={16} />
            {selectedFiles.length <= 1
              ? 'Analyze Single Cell & Grad-CAM'
              : `Run Slide Screening (${selectedFiles.length} Cells)`}
          </>
        )}
      </button>

      {/* Progress Bar */}
      {isAnalyzing && batchProgress.total > 1 && (
        <div style={{ marginBottom: '12px' }}>
          <div style={{ height: '6px', background: 'rgba(255,255,255,0.08)', borderRadius: '4px', overflow: 'hidden' }}>
            <div
              style={{
                width: `${Math.round((batchProgress.done / batchProgress.total) * 100)}%`,
                height: '100%',
                background: 'linear-gradient(90deg, #38bdf8, #6366f1)',
                transition: 'width 0.25s ease',
              }}
            />
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: '#94a3b8', marginTop: '4px' }}>
            <span>Processed {batchProgress.done} of {batchProgress.total} files</span>
            <span>{Math.round((batchProgress.done / batchProgress.total) * 100)}%</span>
          </div>
        </div>
      )}

      {/* Skipped / Truncated Notice */}
      {batchMetadata && ((batchMetadata.skipped_files?.length || 0) > 0 || (batchMetadata.truncated_count || 0) > 0) && (
        <div style={{ background: 'rgba(251, 191, 36, 0.12)', border: '1px solid rgba(251, 191, 36, 0.35)', borderRadius: '8px', padding: '8px 10px', fontSize: '11px', color: '#fde68a', marginBottom: '12px' }}>
          {(batchMetadata.skipped_files?.length || 0) > 0 && (
            <div>Skipped {batchMetadata.skipped_files.length} invalid/unreadable file(s).</div>
          )}
          {(batchMetadata.truncated_count || 0) > 0 && (
            <div>Capped {batchMetadata.truncated_count} extra item(s) due to safety limit.</div>
          )}
        </div>
      )}

      {hasResults && (
        <button
          type="button"
          className="btn-secondary"
          onClick={() => window.print()}
          style={{ width: '100%', justifyContent: 'center', fontSize: '12px', marginBottom: '14px', color: '#34d399', borderColor: 'rgba(16,185,129,0.35)' }}
        >
          <Printer size={15} /> Print / Export Diagnostic Report
        </button>
      )}

      {/* Specs Card */}
      <div style={{ background: 'rgba(15, 23, 42, 0.6)', border: '1px solid rgba(255,255,255,0.06)', borderRadius: '10px', padding: '12px', fontSize: '11px', color: '#94a3b8', lineHeight: 1.6 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#38bdf8', fontWeight: 700, marginBottom: '4px' }}>
          <ShieldCheck size={14} /> Validation Standard
        </div>
        <div>• <strong>Model:</strong> Hybrid CNN–Transformer (ONNX)</div>
        <div>• <strong>Cohort:</strong> 10,311 Valid Images • 73 Subjects</div>
        <div>• <strong>Zero Subject Leakage:</strong> Subject-disjoint split</div>
      </div>
    </aside>
  );
}
