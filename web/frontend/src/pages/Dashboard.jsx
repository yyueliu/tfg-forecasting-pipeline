import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import PlotViewer from '../components/PlotViewer'
import PlotFrame from '../components/PlotFrame'
import MetricsTable from '../components/MetricsTable'

const METRIC_FILE_LABEL = {
  rmse: 'RMSE',
  mae: 'MAE',
  mape: 'MAPE',
  directional_accuracy: 'Directional_Accuracy',
}

const METRIC_DISPLAY = {
  rmse: 'RMSE',
  mae: 'MAE',
  mape: 'MAPE',
  directional_accuracy: 'Directional Accuracy',
}

const TICKER_PATH = t => t.replace('^', '')

const TABS = [
  { id: 'metrics', label: 'Cross-ticker Metrics' },
  { id: 'table', label: 'Metrics Table' },
  { id: 'per-ticker', label: 'Per-ticker Charts' },
  { id: 'timing', label: 'Timing Benchmark' },
  { id: 'multiseed', label: 'Multi-seed Study' },
]

const NOT_RUN_MSG =
  'This analysis was not run for this execution. ' +
  'To generate it, start a new run with the corresponding option enabled.'

function formatDate(iso) {
  if (!iso) return ''
  try {
    return new Date(iso).toLocaleString(undefined, {
      year: 'numeric', month: 'short', day: 'numeric',
      hour: '2-digit', minute: '2-digit',
    })
  } catch { return iso }
}

export default function Dashboard() {
  const { runId } = useParams()
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [selectedTicker, setSelectedTicker] = useState(null)
  const [activeTab, setActiveTab] = useState('metrics')

  useEffect(() => {
    setLoading(true)
    setError(null)
    setResults(null)
    setActiveTab('metrics')

    const url = runId ? `/api/results/${runId}` : '/api/results/latest'
    fetch(url)
      .then(r => r.json())
      .then(data => {
        if (data.error) throw new Error(data.error)
        setResults(data)
        setSelectedTicker(data.tickers[0])
      })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [runId])

  if (loading) return <p className="loading">Loading results…</p>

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

  const { viz_suffix, is_latest } = results
  const metrics = Object.keys(results.metric_figs)

  return (
    <div>
      {/* Run context banner */}
      <div className={`run-context ${is_latest ? 'run-context-latest' : 'run-context-historical'}`}>
        {is_latest ? (
          <>Latest &nbsp;·&nbsp; <code>{results.run_id}</code>
            {results.created_at && <>&nbsp;·&nbsp; {formatDate(results.created_at)}</>}
          </>
        ) : (
          <>
            Historical &nbsp;·&nbsp; <code>{results.run_id}</code>
            {results.created_at && <>&nbsp;·&nbsp; {formatDate(results.created_at)}</>}
            <Link to="/" className="btn btn-secondary run-context-link">
              View latest →
            </Link>
          </>
        )}
      </div>

      {/* Tab bar */}
      <div className="tab-bar" role="tablist">
        {TABS.map(tab => (
          <button
            key={tab.id}
            role="tab"
            aria-selected={activeTab === tab.id}
            className={`tab-pill${activeTab === tab.id ? ' active' : ''}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Cross-ticker Metrics */}
      {activeTab === 'metrics' && (
        <section className="section">
          <div className="metric-grid">
            {metrics.map(m => (
              <div key={m}>
                <h4>{METRIC_DISPLAY[m] ?? m}</h4>
                <PlotViewer fig={results.metric_figs[m]} height={420} />
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Metrics Table */}
      {activeTab === 'table' && (
        <section className="section">
          <MetricsTable runId={results.run_id} />
        </section>
      )}

      {/* Per-ticker Charts */}
      {activeTab === 'per-ticker' && (
        <section className="section">
          <div className="section-header" style={{ marginBottom: 20 }}>
            <div className="ticker-select" style={{ marginBottom: 0 }}>
              <label htmlFor="ticker-sel">Ticker</label>
              <select
                id="ticker-sel"
                value={selectedTicker ?? ''}
                onChange={e => setSelectedTicker(e.target.value)}
              >
                {results.tickers.map(t => (
                  <option key={t} value={t}>{t}</option>
                ))}
              </select>
            </div>
          </div>
          {selectedTicker && (
            <div className="ticker-charts">
              <h4>Predicted vs Actual Price (Test Set)</h4>
              <PlotFrame
                key={`${selectedTicker}-pred-${viz_suffix}`}
                src={`/api/viz/${TICKER_PATH(selectedTicker)}/predictions_${viz_suffix}.html`}
                height={440}
              />
              <h4>Residuals</h4>
              <PlotFrame
                key={`${selectedTicker}-res-${viz_suffix}`}
                src={`/api/viz/${TICKER_PATH(selectedTicker)}/residuals_${viz_suffix}.html`}
                height={600}
              />
              <h4>Train / Val / Test Split</h4>
              <PlotFrame
                key={`${selectedTicker}-split-${viz_suffix}`}
                src={`/api/viz/${TICKER_PATH(selectedTicker)}/split_${viz_suffix}.html`}
                height={380}
              />
            </div>
          )}
        </section>
      )}

      {/* Timing Benchmark */}
      {activeTab === 'timing' && (
        <section className="section">
          {results.has_timing ? (
            <PlotFrame
              src={`/api/viz/timing_benchmark_${results.timing_chart ?? 'latest'}.html`}
              height={400}
            />
          ) : (
            <p className="not-run-message">{NOT_RUN_MSG}</p>
          )}
        </section>
      )}

      {/* Multi-seed Study */}
      {activeTab === 'multiseed' && (
        <section className="section">
          {results.has_multiseed ? (
            <div className="ticker-charts">
              <h4>RMSE / Naive RMSE ratio</h4>
              <PlotFrame
                src={`/api/viz/multiseed/multiseed_rmse_ratio_${results.multiseed_chart_suffix ?? 'latest'}.html`}
                height={400}
              />
              <h4>Per-seed RMSE ratio strip plot</h4>
              <PlotFrame
                src={`/api/viz/multiseed/multiseed_seed_strip_${results.multiseed_chart_suffix ?? 'latest'}.html`}
                height={700}
              />
              <h4>Per-metric mean ± 1 std</h4>
              {metrics.map(m => (
                <PlotFrame
                  key={m}
                  src={`/api/viz/multiseed/multiseed_metrics_${METRIC_FILE_LABEL[m]}_${results.multiseed_chart_suffix ?? 'latest'}.html`}
                  height={380}
                />
              ))}
            </div>
          ) : (
            <p className="not-run-message">{NOT_RUN_MSG}</p>
          )}
        </section>
      )}
    </div>
  )
}
