import { useEffect, useState } from 'react'

const METRIC_DISPLAY = {
  rmse: 'RMSE',
  mae: 'MAE',
  mape: 'MAPE',
  directional_accuracy: 'DA (%)',
}

const MODEL_NAMES = {
  naive_zero: 'Naive Zero',
  linear_regression: 'Linear Regression',
  xgboost: 'XGBoost',
  lstm: 'LSTM',
  gru: 'GRU',
}

function modelLabel(name) {
  return MODEL_NAMES[name] ?? name.replace(/_/g, ' ')
}

function fmtVal(metricKey, val) {
  if (val === null || val === undefined || (typeof val === 'number' && isNaN(val))) return '—'
  if (metricKey === 'directional_accuracy') return val.toFixed(1)
  return val.toFixed(4)
}

/**
 * Fetches /api/metrics-table/<runId> and renders an HTML table with an optional ticker filter.
 *
 * "All tickers" (default): grouped display with a subheader row per ticker.
 * Single ticker selected: flat list of model rows for that ticker only, without the redundant subheader.
 */
export default function MetricsTable({ runId }) {
  const [data, setData]               = useState(null)
  const [loading, setLoading]         = useState(true)
  const [error, setError]             = useState(null)
  const [selectedTicker, setSelected] = useState('all')

  useEffect(() => {
    if (!runId) return
    setLoading(true)
    setError(null)
    setData(null)
    setSelected('all')

    fetch(`/api/metrics-table/${runId}`)
      .then(r => r.json())
      .then(d => {
        if (d.error) throw new Error(d.error)
        setData(d)
      })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [runId])

  if (loading) return <p style={{ color: 'var(--text-muted)', fontSize: 14 }}>Loading table…</p>
  if (error) return <p style={{ color: 'var(--error)', fontSize: 14 }}>{error}</p>
  if (!data) return null

  const { rows, metrics } = data

  // Derive sorted ticker list from the data
  const sortedTickers = [...new Set(rows.map(r => r.ticker))].sort()

  // Rows to display and whether to show the subheader grouping
  const showAll = selectedTicker === 'all'
  const visibleRows = showAll ? rows : rows.filter(r => r.ticker === selectedTicker)

  // When showing all tickers, group them for the subheader display
  const grouped = {}
  if (showAll) {
    visibleRows.forEach(r => {
      if (!grouped[r.ticker]) grouped[r.ticker] = []
      grouped[r.ticker].push(r)
    })
  }

  return (
    <div>
      {/* Ticker selector, same .ticker-select styling as Per-ticker Charts */}
      <div className="ticker-select" style={{ marginBottom: 16 }}>
        <label htmlFor="metrics-ticker-sel">Ticker</label>
        <select
          id="metrics-ticker-sel"
          value={selectedTicker}
          onChange={e => setSelected(e.target.value)}
        >
          <option value="all">All tickers</option>
          {sortedTickers.map(t => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table className="metrics-summary-table">
          <thead>
            <tr>
              <th>Model</th>
              {metrics.map(m => (
                <th key={m} className="num-col">{METRIC_DISPLAY[m] ?? m}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {showAll
              ? sortedTickers.map(ticker => {
                  const tickerRows = [...(grouped[ticker] ?? [])].sort((a, b) =>
                    a.model.localeCompare(b.model)
                  )
                  return (
                    <>
                      <tr key={`hdr-${ticker}`} className="ticker-group-row">
                        <td colSpan={1 + metrics.length}>{ticker}</td>
                      </tr>
                      {tickerRows.map((r, i) => (
                        <tr
                          key={`${r.ticker}-${r.model}`}
                          className={i % 2 === 0 ? 'mst-even' : 'mst-odd'}
                        >
                          <td>{modelLabel(r.model)}</td>
                          {metrics.map(m => (
                            <td key={m} className="num-col num-val">{fmtVal(m, r[m])}</td>
                          ))}
                        </tr>
                      ))}
                    </>
                  )
                })
              : [...visibleRows]
                  .sort((a, b) => a.model.localeCompare(b.model))
                  .map((r, i) => (
                    <tr
                      key={`${r.ticker}-${r.model}`}
                      className={i % 2 === 0 ? 'mst-even' : 'mst-odd'}
                    >
                      <td>{modelLabel(r.model)}</td>
                      {metrics.map(m => (
                        <td key={m} className="num-col num-val">{fmtVal(m, r[m])}</td>
                      ))}
                    </tr>
                  ))
            }
          </tbody>
        </table>
      </div>
    </div>
  )
}
