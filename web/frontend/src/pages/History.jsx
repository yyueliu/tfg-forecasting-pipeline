import { useEffect, useState } from 'react'
import { Link, useNavigate, useLocation } from 'react-router-dom'

const MODEL_NAMES = {
  naive_zero: 'Naive Zero',
  linear_regression:  'Linear Regression',
  xgboost: 'XGBoost',
  lstm: 'LSTM',
  gru: 'GRU',
}

function modelLabel(name) {
  return MODEL_NAMES[name] ?? name.replace(/_/g, ' ')
}

function formatDate(iso) {
  if (!iso) return '—'
  try {
    return new Date(iso).toLocaleString(undefined, {
      year: 'numeric', month: 'short', day: 'numeric',
      hour: '2-digit', minute: '2-digit',
    })
  } catch { return iso }
}

// Per-card component

function RunCard({ run, isLatest, onDeleted, selectMode, isSelected, onToggleSelect, fading }) {
  const [confirming, setConfirming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState(null)
  const [selfFading, setSelfFading] = useState(false)
  const navigate = useNavigate()
  const location = useLocation()

  const isCurrentDashboardRun = location.pathname === `/dashboard/${run.run_id}`
  const effectiveFading = fading || selfFading

  const handleSingleDelete = async () => {
    setDeleting(true)
    setDeleteError(null)
    try {
      const res = await fetch(`/api/runs/${run.run_id}`, { method: 'DELETE' })
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        setDeleteError(d.error ?? 'Deletion failed. Check that the server has write access to outputs/.')
        setDeleting(false)
        return
      }
      setSelfFading(true)
      setTimeout(() => {
        onDeleted(run.run_id)
        if (isCurrentDashboardRun) navigate('/')
      }, 200)
    } catch {
      setDeleteError('Deletion failed. Check that the server has write access to outputs/.')
      setDeleting(false)
    }
  }

  const cardStyle = effectiveFading ? { opacity: 0, transition: 'opacity 150ms' } : {}

  // Selection mode

  if (selectMode) {
    return (
      <div
        className={`run-card${isSelected ? ' run-card-selected' : ''}`}
        style={{ ...cardStyle, cursor: 'pointer' }}
        onClick={() => onToggleSelect(run.run_id)}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
          <div className={`bulk-cb${isSelected ? ' checked' : ''}`} aria-hidden>
            {isSelected && '✓'}
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="run-card-header" style={{ marginBottom: 16 }}>
              <span className="run-card-date">{formatDate(run.created_at)}</span>
              {isLatest && <span className="badge-latest">Latest</span>}
            </div>
            <div className="run-card-meta">
              <div>
                <span className="meta-label">Tickers</span>
                <div className="pill-row">{run.tickers.map(t => <span key={t} className="pill">{t}</span>)}</div>
              </div>
              <div>
                <span className="meta-label">Models</span>
                <div className="pill-row">{run.models.map(m => <span key={m} className="pill">{modelLabel(m)}</span>)}</div>
              </div>
              <div>
                <span className="meta-label">Date range</span>
                <span>{(run.start && run.end) ? `${run.start} → ${run.end}` : '—'}</span>
              </div>
              <div>
                <span className="meta-label">Seed</span>
                <span>{run.seed != null ? run.seed : '—'}</span>
              </div>
              <div>
                <span className="meta-label">Window</span>
                <span>{run.window_size != null ? run.window_size : '—'}</span>
              </div>
              <div>
                <span className="meta-label">Split</span>
                <span>{run.split_ratios && Object.keys(run.split_ratios).length > 0
                  ? `${run.split_ratios.train}/${run.split_ratios.val}/${run.split_ratios.test}`
                  : '—'}</span>
              </div>
            </div>
            <div className="run-card-flags">
              <span className={run.has_timing ? 'flag-yes' : 'flag-no'}>{run.has_timing ? '✓' : '—'} Timing</span>
              <span className={run.has_multiseed ? 'flag-yes' : 'flag-no'}>{run.has_multiseed ? '✓' : '—'} Multi-seed</span>
            </div>
          </div>
        </div>
      </div>
    )
  }

  //  Confirmation overlay

  if (confirming) {
    return (
      <div className="run-card" style={cardStyle}>
        <p className="confirm-title">Delete this run?</p>
        <p className="confirm-desc">
          This will permanently remove all output files for run{' '}
          <code>{run.run_id}</code>. This cannot be undone.
        </p>
        {deleteError && <p className="confirm-error">{deleteError}</p>}
        <div className="confirm-buttons">
          <button className="btn btn-secondary" onClick={() => { setConfirming(false); setDeleteError(null) }} disabled={deleting}>
            Cancel
          </button>
          <button className="btn btn-danger" onClick={handleSingleDelete} disabled={deleting}>
            {deleting ? 'Deleting…' : 'Delete permanently'}
          </button>
        </div>
      </div>
    )
  }

  // Normal card 

  return (
    <div className="run-card" style={cardStyle}>
      <div className="run-card-header">
        <span className="run-card-date">{formatDate(run.created_at)}</span>
        {isLatest && <span className="badge-latest">Latest</span>}
        <button className="btn-delete" onClick={() => setConfirming(true)} aria-label={`Delete run ${run.run_id}`}>
          🗑 Delete
        </button>
      </div>
      <div className="run-card-meta">
        <div>
          <span className="meta-label">Tickers</span>
          <div className="pill-row">{run.tickers.map(t => <span key={t} className="pill">{t}</span>)}</div>
        </div>
        <div>
          <span className="meta-label">Models</span>
          <div className="pill-row">{run.models.map(m => <span key={m} className="pill">{modelLabel(m)}</span>)}</div>
        </div>
        <div>
          <span className="meta-label">Date range</span>
          <span>{(run.start && run.end) ? `${run.start} → ${run.end}` : '—'}</span>
        </div>
        <div>
          <span className="meta-label">Seed</span>
          <span>{run.seed != null ? run.seed : '—'}</span>
        </div>
        <div>
          <span className="meta-label">Window</span>
          <span>{run.window_size != null ? run.window_size : '—'}</span>
        </div>
        <div>
          <span className="meta-label">Split</span>
          <span>{run.split_ratios && Object.keys(run.split_ratios).length > 0
            ? `${run.split_ratios.train}/${run.split_ratios.val}/${run.split_ratios.test}`
            : '—'}</span>
        </div>
      </div>
      <div className="run-card-flags">
        <span className={run.has_timing ? 'flag-yes' : 'flag-no'}>{run.has_timing ? '✓' : '—'} Timing</span>
        <span className={run.has_multiseed ? 'flag-yes' : 'flag-no'}>{run.has_multiseed ? '✓' : '—'} Multi-seed</span>
      </div>
      <button className="btn btn-primary run-card-btn" onClick={() => navigate(`/dashboard/${run.run_id}`)}>
        View results
      </button>
    </div>
  )
}

// History page 

export default function History() {
  const [runs, setRuns]           = useState([])
  const [loading, setLoading]     = useState(true)
  const [error, setError]         = useState(null)
  const [selectMode, setSelectMode] = useState(false)
  const [selected, setSelected]   = useState(new Set())
  const [fadingIds, setFadingIds] = useState(new Set())
  const [bulkConfirming, setBulkConfirming] = useState(false)
  const [bulkDeleting, setBulkDeleting]     = useState(false)
  const [bulkError, setBulkError]           = useState(null)
  const navigate = useNavigate()
  const location = useLocation()

  useEffect(() => {
    fetch('/api/runs')
      .then(r => r.json())
      .then(data => {
        if (data.error) throw new Error(data.error)
        setRuns(data)
      })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const handleDeleted = id => setRuns(prev => prev.filter(r => r.run_id !== id))

  const enterSelectMode = () => {
    setSelectMode(true)
    setSelected(new Set())
    setBulkConfirming(false)
    setBulkError(null)
  }

  const exitSelectMode = () => {
    setSelectMode(false)
    setSelected(new Set())
    setBulkConfirming(false)
    setBulkError(null)
  }

  const toggleSelect = id =>
    setSelected(prev => {
      const next = new Set(prev)
      next.has(id) ? next.delete(id) : next.add(id)
      return next
    })

  const allSelected = runs.length > 0 && runs.every(r => selected.has(r.run_id))

  const handleBulkDelete = async () => {
    setBulkDeleting(true)
    setBulkError(null)
    const run_ids = [...selected]
    try {
      const res  = await fetch('/api/runs', {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_ids }),
      })
      const data = await res.json()
      const deletedSet = new Set(data.deleted ?? [])

      // Fade out successfully deleted cards
      if (deletedSet.size > 0) {
        setFadingIds(deletedSet)
        setTimeout(() => {
          setRuns(prev => prev.filter(r => !deletedSet.has(r.run_id)))
          setFadingIds(new Set())
          setSelected(prev => {
            const next = new Set(prev)
            deletedSet.forEach(id => next.delete(id))
            return next
          })
          // Redirect if the currently-viewed dashboard run was deleted
          const m = location.pathname.match(/^\/dashboard\/(\d{8}_\d{6})$/)
          if (m && deletedSet.has(m[1])) navigate('/')
        }, 150)
      }

      if ((data.failed ?? []).length > 0) {
        const dc = data.deleted?.length ?? 0
        const fc = data.failed.length
        setBulkError(
          `${dc} run${dc !== 1 ? 's' : ''} deleted. ` +
          `${fc} could not be deleted — check server write access to outputs/.`
        )
        setBulkDeleting(false)
        setBulkConfirming(false)
      } else {
        setBulkDeleting(false)
        exitSelectMode()
      }
    } catch {
      setBulkError('Deletion failed. Check that the server has write access to outputs/.')
      setBulkDeleting(false)
    }
  }

  const showToolbar = selectMode && (selected.size > 0 || bulkError)

  if (loading) return <p className="loading">Loading history…</p>

  if (error) {
    return (
      <div className="empty-state">
        <p>{error}</p>
        <Link to="/run" className="btn btn-primary" style={{ display: 'inline-flex', marginTop: 16 }}>
          Run the pipeline
        </Link>
      </div>
    )
  }

  if (!runs.length) {
    return (
      <div className="empty-state">
        <p>No runs found yet.</p>
        <Link to="/run" className="btn btn-primary" style={{ display: 'inline-flex', marginTop: 12 }}>
          Run the pipeline
        </Link>
      </div>
    )
  }

  return (
    <div style={{ paddingBottom: showToolbar ? 72 : 0 }}>

      {/* Page header */}
      <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginBottom: 8 }}>
        <h2 style={{ marginBottom: 0 }}>Run History</h2>
        <button className="btn-text-action" onClick={selectMode ? exitSelectMode : enterSelectMode}>
          {selectMode ? 'Cancel' : 'Select'}
        </button>
      </div>
      <p style={{ marginBottom: 24, color: 'var(--text-muted)', fontSize: 14 }}>
        {runs.length} run{runs.length !== 1 ? 's' : ''} found.
      </p>

      {/* Cards */}
      <div className="run-cards">
        {runs.map((r, i) => (
          <RunCard
            key={r.run_id}
            run={r}
            isLatest={i === 0}
            onDeleted={handleDeleted}
            selectMode={selectMode}
            isSelected={selected.has(r.run_id)}
            onToggleSelect={toggleSelect}
            fading={fadingIds.has(r.run_id)}
          />
        ))}
      </div>

      {/* Fixed selection toolbar */}
      {showToolbar && (
        <div className="bulk-toolbar">
          <div className="bulk-toolbar-inner">

            {bulkError ? (
              /* Error state */
              <>
                <span style={{ flex: 1, fontSize: 14, color: '#FF3B30' }}>{bulkError}</span>
                <button className="btn btn-secondary" onClick={() => setBulkError(null)}>
                  Dismiss
                </button>
              </>
            ) : bulkConfirming ? (
              /* Inline confirmation */
              <>
                <span style={{ flex: 1, fontSize: 14, color: 'var(--text)' }}>
                  Delete {selected.size} run{selected.size !== 1 ? 's' : ''} and all their output files?
                  {' '}This cannot be undone.
                </span>
                <div style={{ display: 'flex', gap: 8, flexShrink: 0 }}>
                  <button className="btn btn-secondary" onClick={() => setBulkConfirming(false)} disabled={bulkDeleting}>
                    Cancel
                  </button>
                  <button className="btn btn-danger" onClick={handleBulkDelete} disabled={bulkDeleting}>
                    {bulkDeleting ? 'Deleting…' : 'Delete permanently'}
                  </button>
                </div>
              </>
            ) : (
              /* Normal selection state */
              <>
                <span style={{ fontSize: 14, fontWeight: 500, color: '#1D1D1F' }}>
                  {selected.size} run{selected.size !== 1 ? 's' : ''} selected
                </span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 20, flexShrink: 0 }}>
                  <button
                    className="btn-text-action"
                    style={{ color: '#0071E3' }}
                    onClick={allSelected ? () => setSelected(new Set()) : () => setSelected(new Set(runs.map(r => r.run_id)))}
                  >
                    {allSelected ? 'Deselect All' : 'Select All'}
                  </button>
                  <button
                    className="btn-delete-bulk"
                    onClick={() => setBulkConfirming(true)}
                    disabled={selected.size === 0}
                  >
                    Delete selected
                  </button>
                </div>
              </>
            )}

          </div>
        </div>
      )}
    </div>
  )
}
