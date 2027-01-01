import React, { useState, useEffect, useRef } from 'react';
import { AlertTriangle } from 'lucide-react';
import HeaderBar, { FooterBar } from './components/HeaderBar';
import UploadStation from './components/UploadStation';
import BatchSummary from './components/BatchSummary';
import CellInspector from './components/CellInspector';
import { FabReferenceTab, ComparisonTab } from './components/ReferenceTabs';

const API_BASE = '/api';

const VERIFIED_TEST_METRICS = {
  accuracy: 0.9250,
  all_sensitivity: 0.9219,
  hem_specificity: 0.9302,
  roc_auc: 0.9749,
};

const downscaleImageIfNeeded = (file, maxDim = 1024, quality = 0.9) =>
  new Promise((resolve) => {
    if (!file.type || !file.type.startsWith('image/')) {
      resolve(file);
      return;
    }
    const img = new Image();
    const reader = new FileReader();
    reader.onload = (e) => {
      img.onload = () => {
        let { width, height } = img;
        if (width <= maxDim && height <= maxDim && file.size < 1024 * 1024) {
          resolve(file);
          return;
        }
        if (width > height && width > maxDim) {
          height = Math.round((height * maxDim) / width);
          width = maxDim;
        } else if (height > maxDim) {
          width = Math.round((width * maxDim) / height);
          height = maxDim;
        }
        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        canvas.getContext('2d').drawImage(img, 0, 0, width, height);
        canvas.toBlob(
          (blob) => {
            if (blob) {
              resolve(
                new File([blob], file.name.replace(/\.[^/.]+$/, '') + '.jpg', {
                  type: 'image/jpeg',
                  lastModified: Date.now(),
                })
              );
            } else {
              resolve(file);
            }
          },
          'image/jpeg',
          quality
        );
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  });

export default function App() {
  const [activeTab, setActiveTab] = useState('screening');
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [previewUrls, setPreviewUrls] = useState([]);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [batchProgress, setBatchProgress] = useState({ done: 0, total: 0 });
  const [inputMode, setInputMode] = useState('auto');
  const [taskMode, setTaskMode] = useState('binary');
  const [error, setError] = useState(null);

  const [singleResult, setSingleResult] = useState(null);
  const [batchResult, setBatchResult] = useState(null);
  const [activeBatchCell, setActiveBatchCell] = useState(null);

  const [cellFilter, setCellFilter] = useState('all');
  const [cellSort, setCellSort] = useState('default');
  const [overlayOpacity, setOverlayOpacity] = useState(0.55);
  const [saliencyViewMode, setSaliencyViewMode] = useState('3way');

  const [modelMeta, setModelMeta] = useState(null);
  const [sampleCells, setSampleCells] = useState([]);
  const inspectorRef = useRef(null);

  useEffect(() => {
    let mounted = true;
    fetch(`${API_BASE}/model-info`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!mounted) return;
        if (data?.test_metrics_t050) {
          setModelMeta(data);
        } else {
          setModelMeta({
            model_name: 'Hybrid CNN-Transformer (cnn_transformer)',
            dataset: 'C-NMC 2019',
            test_images: 1933,
            test_metrics_t050: VERIFIED_TEST_METRICS,
          });
        }
      })
      .catch(() => {
        if (mounted) {
          setModelMeta({
            model_name: 'Hybrid CNN-Transformer (cnn_transformer)',
            dataset: 'C-NMC 2019',
            test_images: 1933,
            test_metrics_t050: VERIFIED_TEST_METRICS,
          });
        }
      });

    fetch(`${API_BASE}/samples`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (mounted && Array.isArray(d?.samples)) {
          setSampleCells(d.samples);
        }
      })
      .catch(() => {});

    return () => {
      mounted = false;
    };
  }, []);

  const [lowBand, highBand] =
    Array.isArray(modelMeta?.uncertainty_band) && modelMeta.uncertainty_band.length === 2
      ? [Number(modelMeta.uncertainty_band[0]), Number(modelMeta.uncertainty_band[1])]
      : [0.35, 0.65];

  const handleFilesSelected = (fileList) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    setSingleResult(null);
    setBatchResult(null);
    setActiveBatchCell(null);

    const filesArray = Array.from(fileList);
    setSelectedFiles(filesArray);

    const urls = [];
    let loaded = 0;
    filesArray.forEach((file, idx) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        urls[idx] = e.target.result;
        loaded += 1;
        if (loaded === filesArray.length) {
          setPreviewUrls([...urls]);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const handlePickSample = async (sample) => {
    try {
      const res = await fetch(sample.preview);
      const blob = await res.blob();
      const file = new File([blob], sample.id.replace(/\.bmp$/i, '.jpg'), { type: 'image/jpeg' });
      setError(null);
      setSingleResult(null);
      setBatchResult(null);
      setActiveBatchCell(null);
      setSelectedFiles([file]);
      setPreviewUrls([sample.preview]);
    } catch {
      setError('Could not load sample cell.');
    }
  };

  const handleClear = () => {
    setSelectedFiles([]);
    setPreviewUrls([]);
    setSingleResult(null);
    setBatchResult(null);
    setActiveBatchCell(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (selectedFiles.length === 0) return;
    setIsAnalyzing(true);
    setError(null);
    setBatchProgress({ done: 0, total: selectedFiles.length });

    try {
      if (selectedFiles.length === 1) {
        const [processed] = await Promise.all(selectedFiles.map((f) => downscaleImageIfNeeded(f)));
        const formData = new FormData();
        formData.append('file', processed);

        const res = await fetch(`${API_BASE}/predict?mode=${encodeURIComponent(inputMode)}&task=${encodeURIComponent(taskMode)}`, {
          method: 'POST',
          body: formData,
        });
        if (!res.ok) throw new Error(`Server returned error ${res.status}`);
        const data = await res.json();
        setBatchProgress({ done: 1, total: 1 });

        if (data.is_widefield_smear) {
          setBatchResult(data);
          setSingleResult(null);
          setActiveBatchCell(data.cells?.[0] || null);
        } else {
          setSingleResult(data);
          setBatchResult(null);
          setActiveBatchCell(null);
        }
      } else {
        const CHUNK_SIZE = 16;
        const allCells = [];
        const allSkipped = [];
        let blasts = 0;
        let normals = 0;
        let indets = 0;
        let truncated = 0;
        let totalLatency = 0;
        let lastResp = null;

        for (let i = 0; i < selectedFiles.length; i += CHUNK_SIZE) {
          const slice = selectedFiles.slice(i, i + CHUNK_SIZE);
          const processedChunk = await Promise.all(slice.map((f) => downscaleImageIfNeeded(f)));
          const formData = new FormData();
          processedChunk.forEach((file) => formData.append('files', file));

          const res = await fetch(`${API_BASE}/predict-batch?mode=${encodeURIComponent(inputMode)}&task=${encodeURIComponent(taskMode)}`, {
            method: 'POST',
            body: formData,
          });
          if (!res.ok) throw new Error(`Server returned error ${res.status}`);
          const data = await res.json();
          lastResp = data;
          allCells.push(...(data.cells || []));
          allSkipped.push(...(data.batch_metadata?.skipped_files || []));
          blasts += data.batch_metadata?.blasts_detected || 0;
          normals += data.batch_metadata?.normal_cells_detected || 0;
          indets += data.batch_metadata?.indeterminate_cells || 0;
          truncated += data.batch_metadata?.truncated_count || 0;
          totalLatency += data.total_inference_latency_ms || 0;
          setBatchProgress({ done: Math.min(i + slice.length, selectedFiles.length), total: selectedFiles.length });
        }

        const totalAnalyzed = allCells.length;
        const blastPct = totalAnalyzed > 0 ? Number(((blasts / totalAnalyzed) * 100).toFixed(1)) : 0;
        let slideVerdict = 'Predominantly HEM/normal-pattern cells (< 10%)';
        let slideAlert = 'success';
        let rec = 'Low fraction of ALL-pattern cells. Results must still be interpreted by a qualified professional.';
        if (blastPct >= 20) {
          slideVerdict = 'Elevated ALL-like cell fraction (>= 20%)';
          slideAlert = 'danger';
          rec = 'Exploratory screening flag: elevated fraction of ALL-pattern cells. Requires professional review.';
        } else if (blastPct >= 10) {
          slideVerdict = 'Borderline fraction (10–19%) — manual review recommended';
          slideAlert = 'warning';
          rec = 'Borderline cell fraction detected. Repeat peripheral smear and professional review advised.';
        }

        setBatchResult({
          ...(lastResp || {}),
          batch_metadata: {
            batch_date: lastResp?.batch_metadata?.batch_date || new Date().toISOString().slice(0, 10),
            patient_id: lastResp?.batch_metadata?.patient_id || 'Batch-01',
            total_uploaded: selectedFiles.length,
            total_cells_analyzed: totalAnalyzed,
            blasts_detected: blasts,
            normal_cells_detected: normals,
            indeterminate_cells: indets,
            blast_index_pct: blastPct,
            uncertainty_band: [lowBand, highBand],
            truncated_count: truncated,
            skipped_files: allSkipped,
          },
          slide_verdict: slideVerdict,
          slide_alert: slideAlert,
          clinical_recommendation: rec,
          total_inference_latency_ms: Number(totalLatency.toFixed(1)),
          cells: allCells,
        });
        setSingleResult(null);
        setActiveBatchCell(allCells[0] || null);
      }
    } catch (err) {
      console.warn('Analysis request failed:', err);
      setError('Analysis failed. Please verify that the backend server is running and try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const currentCellDetails = singleResult || activeBatchCell;
  const currentPreviewUrl = singleResult ? previewUrls[0] : activeBatchCell?.thumbnail_b64 || previewUrls[0];

  return (
    <div className="app-shell">
      <HeaderBar activeTab={activeTab} setActiveTab={setActiveTab} modelMeta={modelMeta} />

      <main className="app-main">
        {error && (
          <div style={{ background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.4)', borderRadius: '10px', padding: '12px 18px', marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '10px', color: '#fca5a5' }}>
            <AlertTriangle size={18} />
            <span style={{ fontSize: '13px' }}>{error}</span>
          </div>
        )}

        {activeTab === 'screening' && (
          <div className="screening-grid">
            <UploadStation
              selectedFiles={selectedFiles}
              previewUrls={previewUrls}
              isAnalyzing={isAnalyzing}
              batchProgress={batchProgress}
              inputMode={inputMode}
              setInputMode={setInputMode}
              taskMode={taskMode}
              setTaskMode={setTaskMode}
              subtypesAvailable={Boolean(modelMeta?.subtypes_available)}
              onFilesSelected={handleFilesSelected}
              onClear={handleClear}
              onAnalyze={handleAnalyze}
              hasResults={Boolean(singleResult || batchResult)}
              batchMetadata={batchResult?.batch_metadata}
              sampleCells={sampleCells}
              onPickSample={handlePickSample}
            />

            <div>
              <BatchSummary
                batchResult={batchResult}
                activeBatchCell={activeBatchCell}
                onSelectCell={(cell) => {
                  setActiveBatchCell(cell);
                  inspectorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }}
                cellFilter={cellFilter}
                setCellFilter={setCellFilter}
                cellSort={cellSort}
                setCellSort={setCellSort}
                lowBand={lowBand}
                highBand={highBand}
              />

              <CellInspector
                cell={currentCellDetails}
                previewUrl={currentPreviewUrl}
                isBatch={Boolean(batchResult)}
                saliencyViewMode={saliencyViewMode}
                setSaliencyViewMode={setSaliencyViewMode}
                overlayOpacity={overlayOpacity}
                setOverlayOpacity={setOverlayOpacity}
                inspectorRef={inspectorRef}
              />
            </div>
          </div>
        )}

        {activeTab === 'staging' && <FabReferenceTab />}
        {activeTab === 'comparison' && <ComparisonTab modelMeta={modelMeta} />}
      </main>

      <FooterBar />
    </div>
  );
}
