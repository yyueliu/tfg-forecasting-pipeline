import { useEffect, useRef, useState } from 'react'
import StatusPanel from '../components/StatusPanel'

const MODEL_NOTES = {
  lstm: '~2–5 min / ticker',
  gru: '~2–5 min / ticker',
}

// Tag input for free-form ticker symbols

function TickerInput({ tickers, onChange }) {
  const [inputVal, setInputVal] = useState('')
  const inputRef = useRef(null)

  const add = raw => {
    const sym = raw.trim().toUpperCase()
    if (sym && !tickers.includes(sym)) onChange([...tickers, sym])
    setInputVal('')
  }

  const remove = sym => onChange(tickers.filter(t => t !== sym))

  const handleKeyDown = e => {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault()
      add(inputVal)
    } else if (e.key === 'Backspace' && inputVal === '' && tickers.length > 0) {
      onChange(tickers.slice(0, -1))
    }
  }

  const handleChange = e => {
    const v = e.target.value
    if (v.endsWith(',')) { add(v.slice(0, -1)) } else { setInputVal(v) }
  }

  return (
    <>
      <div
        className="tag-input-wrapper"
        onClick={() => inputRef.current?.focus()}
      >
        {tickers.map(t => (
          <span key={t} className="tag">
            {t}
            <button
              type="button"
              className="tag-remove"
              onClick={e => { e.stopPropagation(); remove(t) }}
              aria-label={`Remove ${t}`}
            >×</button>
          </span>
        ))}
        <input
          ref={inputRef}
          type="text"
          className="tag-text-input"
          value={inputVal}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          placeholder={tickers.length === 0 ? 'e.g. AAPL, MSFT, ^GSPC' : ''}
          spellCheck={false}
          autoCapitalize="characters"
        />
      </div>
      <p className="tag-hint">Type a symbol and press Enter or comma to add. Backspace removes the last tag.</p>
    </>
  )
}

// Split ratio live validation

function splitSumOk(tr, vr, tsr) {
  return Math.abs(tr + vr + tsr - 1.0) < 0.001
}

// Main component

export default function RunPipeline() {
  const [defaults, setDefaults] = useState(null)

  // Editable state
  const [tickers, setTickers]         = useState([])
  const [start, setStart]             = useState('')
  const [end, setEnd]                 = useState('')
  const [models, setModels]           = useState([])
  const [runTiming, setRunTiming]     = useState(false)
  const [runMultiseed, setRunMultiseed] = useState(false)
  const [seed, setSeed]               = useState(42)
  const [windowSize, setWindowSize]   = useState(30)
  const [trainRatio, setTrainRatio]   = useState(0.70)
  const [valRatio, setValRatio]       = useState(0.15)
  const [testRatio, setTestRatio]     = useState(0.15)

  // UI state
  const [submitting, setSubmitting] = useState(false)
  const [formError, setFormError]   = useState(null)
  const [jobId, setJobId]           = useState(null)

  // On mount: check whether a job is already running or recently completed.
  // If one is found, skip the form and show the status panel for that job.
  useEffect(() => {
    fetch('/api/status/active')
      .then(r => { if (!r.ok) return null; return r.json() })
      .then(d => { if (d?.job_id) setJobId(d.job_id) })
      .catch(() => {})
  }, [])

  useEffect(() => {
    fetch('/api/config/defaults')
      .then(r => r.json())
      .then(d => {
        setDefaults(d)
        setTickers(d.tickers)
        setStart(d.start)
        setEnd(d.end)
        setModels(d.all_models)
        setSeed(d.seed)
        setWindowSize(d.window_size)
        setTrainRatio(d.train_ratio)
        setValRatio(d.val_ratio)
        setTestRatio(d.test_ratio)
      })
  }, [])

  const toggleModel = m =>
    setModels(prev => prev.includes(m) ? prev.filter(x => x !== m) : [...prev, m])

  const handleSubmit = async e => {
    e.preventDefault()
    setFormError(null)

    if (!tickers.length) { setFormError('Add at least one ticker symbol.'); return }
    if (!models.length) { setFormError('Select at least one model.'); return }
    if (start >= end) { setFormError('Start date must be before end date.'); return }
    if (!Number.isInteger(windowSize) || windowSize < 5) {
      setFormError('Window size must be an integer of at least 5.'); return
    }
    if (!splitSumOk(trainRatio, valRatio, testRatio)) {
      setFormError(`Split ratios must sum to 1.00 (currently ${(trainRatio + valRatio + testRatio).toFixed(3)}).`)
      return
    }

    setSubmitting(true)
    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          tickers,
          start,
          end,
          models,
          run_timing: runTiming,
          run_multiseed: runMultiseed,
          seed: seed,
          window_size: windowSize,
          train_ratio: trainRatio,
          val_ratio: valRatio,
          test_ratio: testRatio,
        }),
      })
      const data = await res.json()
      if (!res.ok) { setFormError(data.error); return }
      setJobId(data.job_id)
    } catch {
      setFormError('Could not reach the server. Is the backend running?')
    } finally {
      setSubmitting(false)
    }
  }

  // Show the status panel as soon as a job ID is known — before defaults load.
  if (jobId) {
    return (
      <div>
        <h2>Run Pipeline</h2>
        <StatusPanel jobId={jobId} onReset={() => setJobId(null)} />
      </div>
    )
  }

  if (!defaults) return <p className="loading">Loading configuration…</p>

  const sumOk = splitSumOk(trainRatio, valRatio, testRatio)
  const splitSum = (trainRatio + valRatio + testRatio).toFixed(3)

  return (
    <div>
      <h2>Run Pipeline</h2>
      <p style={{ marginBottom: 28, color: 'var(--text-muted)' }}>
        Configure a new run. LSTM and GRU training can take several minutes per ticker.
      </p>

      <form className="pipeline-form" onSubmit={handleSubmit}>

        {/*  Tickers  */}
        <fieldset>
          <legend>Tickers</legend>
          <TickerInput tickers={tickers} onChange={setTickers} />
        </fieldset>

        {/*  Date range  */}
        <fieldset>
          <legend>Date Range</legend>
          <div className="date-row">
            <div className="date-field">
              <label htmlFor="start-date">Start</label>
              <input
                id="start-date"
                type="date"
                value={start}
                onChange={e => setStart(e.target.value)}
                required
              />
            </div>
            <div className="date-field">
              <label htmlFor="end-date">End</label>
              <input
                id="end-date"
                type="date"
                value={end}
                onChange={e => setEnd(e.target.value)}
                required
              />
            </div>
          </div>
        </fieldset>

        {/* Models */}
        <fieldset>
          <legend>Models</legend>
          <div className="checkbox-grid">
            {defaults.all_models.map(m => (
              <label key={m} className="checkbox-item">
                <input
                  type="checkbox"
                  checked={models.includes(m)}
                  onChange={() => toggleModel(m)}
                />
                {m}
                {MODEL_NOTES[m] && (
                  <span className="model-note">({MODEL_NOTES[m]})</span>
                )}
              </label>
            ))}
          </div>
        </fieldset>

        {/* Optional post-training studies */}
        <fieldset>
          <legend>Optional Studies</legend>
          <div className="checkbox-grid" style={{ marginTop: 12 }}>
            <label className="checkbox-item">
              <input
                type="checkbox"
                checked={runTiming}
                onChange={e => setRunTiming(e.target.checked)}
              />
              Run timing benchmark
              <span className="model-note">(adds ~2 min)</span>
            </label>
            <label className="checkbox-item">
              <input
                type="checkbox"
                checked={runMultiseed}
                onChange={e => setRunMultiseed(e.target.checked)}
              />
              Run multi-seed stability study
              <span className="model-note">(adds ~10–20 min; XGBoost, LSTM, GRU × 5 seeds)</span>
            </label>
          </div>
        </fieldset>

        {/* Window size */}
        <fieldset>
          <legend>Window Size</legend>
          <div className="date-row">
            <div className="date-field">
              <label htmlFor="window-size">Lookback window (trading days)</label>
              <input
                id="window-size"
                type="number"
                min="5"
                step="1"
                value={windowSize}
                onChange={e => setWindowSize(Math.floor(Number(e.target.value)))}
                style={{ width: 120 }}
              />
            </div>
          </div>
        </fieldset>

        {/* Split ratios */}
        <fieldset>
          <legend>Train / Val / Test Split</legend>
          <div className="split-row">
            <div className="split-field">
              <label htmlFor="train-ratio">Train</label>
              <input
                id="train-ratio"
                type="number"
                min="0.01" max="0.98" step="0.01"
                value={trainRatio}
                onChange={e => setTrainRatio(parseFloat(e.target.value) || 0)}
              />
            </div>
            <div className="split-field">
              <label htmlFor="val-ratio">Validation</label>
              <input
                id="val-ratio"
                type="number"
                min="0.01" max="0.98" step="0.01"
                value={valRatio}
                onChange={e => setValRatio(parseFloat(e.target.value) || 0)}
              />
            </div>
            <div className="split-field">
              <label htmlFor="test-ratio">Test</label>
              <input
                id="test-ratio"
                type="number"
                min="0.01" max="0.98" step="0.01"
                value={testRatio}
                onChange={e => setTestRatio(parseFloat(e.target.value) || 0)}
              />
            </div>
          </div>
          {sumOk
            ? <p className="split-sum-ok">✓ Sum = 1.00</p>
            : <p className="split-sum-err">Sum = {splitSum} — must equal 1.00</p>
          }
        </fieldset>

        {/* Random seed */}
        <fieldset>
          <legend>Random Seed</legend>
          <div className="date-row">
            <div className="date-field">
              <label htmlFor="seed">Seed (integer)</label>
              <input
                id="seed"
                type="number"
                step="1"
                value={seed}
                onChange={e => setSeed(Math.trunc(Number(e.target.value)))}
                style={{ width: 120 }}
              />
            </div>
          </div>
          <p className="tag-hint" style={{ marginTop: 6 }}>
            Change this to verify result stability across seeds.
          </p>
        </fieldset>

        {/* Fixed parameters */}
        <details className="fixed-params-details">
          <summary>▸ Fixed parameters (read-only)</summary>
          <div className="fixed-params-grid">
            <div>
              <p className="fixed-param-label">Forecast horizon</p>
              <p className="fixed-param-value">{defaults.horizon}</p>
            </div>
            <div>
              <p className="fixed-param-label">Execution device</p>
              <p className="fixed-param-value">{defaults.device}</p>
            </div>
            <div>
              <p className="fixed-param-label">Price field</p>
              <p className="fixed-param-value">{defaults.price_field}</p>
            </div>
            <div>
              <p className="fixed-param-label">Python version</p>
              <p className="fixed-param-value">{defaults.python_version}</p>
            </div>
          </div>
        </details>

        {formError && <div className="form-error">{formError}</div>}

        <button
          type="submit"
          className="btn btn-primary"
          disabled={submitting || !sumOk}
        >
          {submitting ? 'Starting…' : 'Run Pipeline'}
        </button>

      </form>
    </div>
  )
}
