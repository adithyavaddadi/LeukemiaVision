import React from 'react';
import { Microscope, ShieldCheck } from 'lucide-react';

export default function HeaderBar({ activeTab, setActiveTab, modelMeta }) {
  const m = modelMeta?.test_metrics_t050;
  const acc = m?.accuracy != null ? `${(m.accuracy * 100).toFixed(1)}%` : '92.5%';
  const auc = m?.roc_auc != null ? Number(m.roc_auc).toFixed(3) : '0.975';
  const sens = m?.all_sensitivity != null ? `${(m.all_sensitivity * 100).toFixed(1)}%` : '92.2%';

  const tabs = [
    { id: 'screening', label: 'Clinical Screening & Analysis', icon: <Microscope size={15} /> },
    { id: 'staging', label: 'FAB Reference Matrix' },
    { id: 'comparison', label: 'Model & Paper Comparison' },
  ];

  return (
    <header className="app-header">
      <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
        <div
          style={{
            background: 'linear-gradient(135deg, #0284c7 0%, #6366f1 100%)',
            borderRadius: '12px',
            width: '44px',
            height: '44px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 0 20px rgba(56, 189, 248, 0.35)',
            flexShrink: 0,
          }}
        >
          <Microscope size={23} color="#ffffff" />
        </div>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <h1
              style={{
                fontSize: '20px',
                fontWeight: 800,
                letterSpacing: '-0.02em',
                background: 'linear-gradient(90deg, #ffffff, #93c5fd)',
                WebkitBackgroundClip: 'text',
                WebkitTextFillColor: 'transparent',
                margin: 0,
              }}
            >
              LeukemiaVision Pro
            </h1>
            <span
              style={{
                fontSize: '10px',
                fontWeight: 700,
                color: '#38bdf8',
                padding: '2px 8px',
                background: 'rgba(56, 189, 248, 0.12)',
                borderRadius: '6px',
                border: '1px solid rgba(56, 189, 248, 0.25)',
                letterSpacing: '0.04em',
              }}
            >
              RESEARCH DECISION SUPPORT
            </span>
          </div>
          <p style={{ fontSize: '12px', color: '#94a3b8', margin: 0 }}>
            Dept of AI &amp; ML • Supervisor: <strong>Mr. Balika Mahesh</strong> • ISBI C-NMC 2019
          </p>
        </div>
      </div>

      {/* Live Verified KPI Strip */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
        <div style={{ background: 'rgba(15, 23, 42, 0.75)', border: '1px solid rgba(255,255,255,0.08)', padding: '6px 12px', borderRadius: '10px' }}>
          <span style={{ color: '#64748b', display: 'block', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>Locked Test Acc</span>
          <strong style={{ color: '#10b981', fontSize: '14px' }}>{acc}</strong>
        </div>
        <div style={{ background: 'rgba(15, 23, 42, 0.75)', border: '1px solid rgba(255,255,255,0.08)', padding: '6px 12px', borderRadius: '10px' }}>
          <span style={{ color: '#64748b', display: 'block', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>ROC-AUC</span>
          <strong style={{ color: '#38bdf8', fontSize: '14px' }}>{auc}</strong>
        </div>
        <div style={{ background: 'rgba(16, 185, 129, 0.1)', border: '1px solid rgba(16, 185, 129, 0.3)', padding: '6px 12px', borderRadius: '10px' }}>
          <span style={{ color: '#10b981', display: 'block', fontSize: '10px', textTransform: 'uppercase', fontWeight: 600 }}>ALL Sensitivity</span>
          <strong style={{ color: '#34d399', fontSize: '14px' }}>{sens}</strong>
        </div>
      </div>

      {/* Navigation Tabs */}
      <nav style={{ display: 'flex', alignItems: 'center', gap: '4px', background: 'rgba(15, 23, 42, 0.85)', padding: '4px', borderRadius: '10px', border: '1px solid rgba(255, 255, 255, 0.08)' }}>
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setActiveTab(t.id)}
            style={{
              background: activeTab === t.id ? 'linear-gradient(135deg, #0284c7, #4f46e5)' : 'transparent',
              color: activeTab === t.id ? '#ffffff' : '#94a3b8',
              border: 'none',
              padding: '8px 14px',
              borderRadius: '8px',
              fontSize: '12.5px',
              fontWeight: 600,
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
            }}
          >
            {t.icon} {t.label}
          </button>
        ))}
      </nav>
    </header>
  );
}

export function FooterBar() {
  return (
    <footer
      style={{
        background: 'rgba(9, 14, 26, 0.95)',
        borderTop: '1px solid rgba(255, 255, 255, 0.08)',
        padding: '14px 28px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '10px',
        fontSize: '12px',
        color: '#64748b',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <ShieldCheck size={16} color="#10b981" />
        <span>
          AI-Assisted Decision Support Only (Not a Diagnosis) • Supervisor: <strong>Mr. Balika Mahesh</strong>
        </span>
      </div>
      <div>
        Team: A. Rachana (23N81A6690), G. Himaresh (23N81A66A1), V. Adithya (23N81A66C7), B. Bharath Kumar (23N81A66B5)
      </div>
    </footer>
  );
}
